"""Entrenamiento reproducible de DistilBERT para detectar estrés en Dreaddit."""

from __future__ import annotations  # permite tipos modernos en anotaciones

import random  # semilla aleatoria de Python
from pathlib import Path  # manejo de rutas
from typing import Dict, Iterable, Tuple  # tipos de datos

import numpy as np  # arreglos y semilla NumPy
import pandas as pd  # DataFrames de entrada
import torch  # PyTorch para entrenar en GPU/CPU
from datasets import Dataset  # formato de dataset de Hugging Face
from transformers import (  # clases principales de Hugging Face Transformers
    AutoModelForSequenceClassification,  # DistilBERT + cabeza de clasificacion binaria
    AutoTokenizer,  # tokenizador WordPiece de DistilBERT
    DataCollatorWithPadding,  # relleno dinamico por lote
    PreTrainedModel,  # tipo base para modelos
    PreTrainedTokenizerBase,  # tipo base para tokenizadores
    Trainer,  # ciclo de entrenamiento y evaluacion de HF
    TrainingArguments,  # configuracion de hiperparametros
)

from src.data import load_dreaddit  # carga reproducible de Dreaddit
from src.evaluate import METRICS_DIR, compute_metrics, format_metrics, hf_compute_metrics  # metricas compartidas
from src.evaluate import save_metrics as save_metrics_file  # guarda results/metrics/transformer.json

SEED: int = 42  # semilla fija global
MODEL_NAME: str = "distilbert-base-uncased"  # modelo base preentrenado en ingles
MAX_LENGTH: int = 256  # maximo de tokens (cubre 99.44% del corpus)
MODEL_DIR: Path = Path(__file__).resolve().parents[1] / "models" / "distilbert-dreaddit"  # carpeta donde se exporta el modelo
TRAINING_OUTPUT_DIR: Path = (  # carpeta temporal de checkpoints durante entrenamiento
    Path(__file__).resolve().parents[1] / "checkpoints" / "distilbert-dreaddit"
)


def set_seed(seed: int = SEED) -> None:  # fija semillas para reproducibilidad
    """Fija las semillas de Python, NumPy y PyTorch."""
    random.seed(seed)  # semilla de Python
    np.random.seed(seed)  # semilla de NumPy
    torch.manual_seed(seed)  # semilla de PyTorch CPU
    if torch.cuda.is_available():  # si hay GPU NVIDIA
        torch.cuda.manual_seed_all(seed)  # semilla en todas las GPUs


def create_tokenizer(model_name: str = MODEL_NAME) -> PreTrainedTokenizerBase:  # carga tokenizador
    """Carga el tokenizador preentrenado de Hugging Face."""
    return AutoTokenizer.from_pretrained(model_name)  # descarga/carga WordPiece de DistilBERT


def _tokenize_split(  # convierte un DataFrame en Dataset tokenizado
    split_df: pd.DataFrame,  # split con columnas text y label
    tokenizer: PreTrainedTokenizerBase,  # tokenizador WordPiece
    max_length: int = MAX_LENGTH,  # limite de 256 tokens
) -> Dataset:
    """Convierte un split del contrato compartido a un Dataset tokenizado."""
    required_columns = {"text", "label"}  # columnas requeridas
    missing_columns = required_columns - set(split_df.columns)  # verifica si falta alguna
    if missing_columns:  # si falta text o label
        raise ValueError(f"Faltan columnas requeridas: {sorted(missing_columns)}")  # lanza error

    dataset = Dataset.from_dict(  # crea Dataset de Hugging Face
        {
            "text": split_df["text"].astype(str).tolist(),  # lista de textos
            "labels": split_df["label"].astype(int).tolist(),  # lista de etiquetas (HF espera 'labels')
        }
    )
    return dataset.map(  # tokeniza todo en lotes
        lambda batch: tokenizer(  # aplica WordPiece a cada lote
            batch["text"],  # textos del lote
            max_length=max_length,  # corta en 256 tokens
            truncation=True,  # activa truncamiento
            padding=True,  # rellena al tamano del lote
        ),
        batched=True,  # procesa por lotes (mas rapido)
        remove_columns=["text"],  # quita texto crudo, deja input_ids y attention_mask
    )


def prepare_datasets(  # tokeniza train, val y test igual
    train_df: pd.DataFrame,  # split train
    val_df: pd.DataFrame,  # split val
    test_df: pd.DataFrame,  # split test
    tokenizer: PreTrainedTokenizerBase,  # tokenizador WordPiece
    max_length: int = MAX_LENGTH,  # 256 tokens
) -> Tuple[Dataset, Dataset, Dataset]:
    """Tokeniza train, validación y prueba con la misma configuración."""
    return (  # devuelve los 3 datasets tokenizados
        _tokenize_split(train_df, tokenizer, max_length=max_length),  # train tokenizado
        _tokenize_split(val_df, tokenizer, max_length=max_length),  # val tokenizado
        _tokenize_split(test_df, tokenizer, max_length=max_length),  # test tokenizado
    )


def _validate_epochs(num_train_epochs: int) -> None:  # valida que epocas sea 3 o 4
    if num_train_epochs not in (3, 4):  # rango acordado en el plan
        raise ValueError("num_train_epochs debe ser 3 o 4.")  # error si esta fuera


def build_training_arguments(  # define todos los hiperparametros de fine-tuning
    output_dir: Path = TRAINING_OUTPUT_DIR,  # carpeta de checkpoints
    num_train_epochs: int = 3,  # 3 epocas por defecto
    seed: int = SEED,  # semilla 42
) -> TrainingArguments:
    """Construye la configuración de entrenamiento y selección por F1."""
    _validate_epochs(num_train_epochs)  # revisa numero de epocas
    return TrainingArguments(  # hiperparametros oficiales del proyecto
        output_dir=str(output_dir),  # donde guardar checkpoints
        learning_rate=2e-5,  # tasa de aprendizaje baja para no provocar olvido catastrofico
        num_train_epochs=num_train_epochs,  # 3 pasadas completas sobre train
        per_device_train_batch_size=16,  # lote de 16 en entrenamiento (cabe en T4)
        per_device_eval_batch_size=16,  # lote de 16 en evaluacion
        eval_strategy="epoch",  # evalua en val al final de cada epoca
        save_strategy="epoch",  # guarda checkpoint al final de cada epoca
        load_best_model_at_end=True,  # al terminar carga automaticamente la mejor epoca
        metric_for_best_model="f1",  # elige mejor epoca segun F1-score en val
        greater_is_better=True,  # mayor F1 es mejor
        seed=seed,  # semilla del modelo
        data_seed=seed,  # semilla del orden de lotes
        logging_strategy="epoch",  # imprime metricas por epoca
        save_total_limit=1,  # guarda solo el mejor checkpoint para ahorrar disco
        report_to="none",  # no envia logs a servicios externos (wandb, etc.)
    )


def train_model(  # ejecuta fine-tuning de DistilBERT
    train_dataset: Dataset,  # train tokenizado
    val_dataset: Dataset,  # val tokenizado
    tokenizer: PreTrainedTokenizerBase,  # tokenizador
    num_train_epochs: int = 3,  # 3 epocas
    seed: int = SEED,  # semilla 42
    model_name: str = MODEL_NAME,  # distilbert-base-uncased
    output_dir: Path = TRAINING_OUTPUT_DIR,  # carpeta checkpoints
) -> Trainer:
    """Ajusta DistilBERT y devuelve el Trainer con el mejor modelo cargado."""
    set_seed(seed)  # fija todas las semillas
    model = AutoModelForSequenceClassification.from_pretrained(  # carga DistilBERT preentrenado
        model_name,  # distilbert-base-uncased
        num_labels=2,  # cabeza lineal de 2 clases (0=no estres, 1=estres)
    )
    trainer = Trainer(  # arma el entrenador de Hugging Face
        model=model,  # modelo a ajustar
        args=build_training_arguments(  # hiperparametros
            output_dir=output_dir,  # carpeta temporal
            num_train_epochs=num_train_epochs,  # epocas
            seed=seed,  # semilla
        ),
        train_dataset=train_dataset,  # datos de entrenamiento
        eval_dataset=val_dataset,  # datos de validacion
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),  # padding dinamico
        compute_metrics=hf_compute_metrics,  # funcion oficial compartida de metricas
    )
    trainer.train()  # corre los 453 pasos de entrenamiento
    return trainer  # regresa trainer con el mejor modelo (epoca 3) cargado


def evaluate_model(  # evalua una sola vez en test
    trainer: Trainer,  # trainer con mejor modelo
    test_dataset: Dataset,  # test tokenizado (715 ejemplos)
    y_true: Iterable[int],  # etiquetas reales de test
) -> Dict[str, float]:
    """Evalúa una sola vez en test usando las métricas oficiales del proyecto."""
    predictions = trainer.predict(test_dataset).predictions  # obtiene logits de test
    y_pred = np.argmax(predictions, axis=-1)  # convierte logits a clase 0 o 1
    return compute_metrics(y_true, y_pred)  # calcula accuracy, precision, recall y F1


def save_model(  # exporta pesos y tokenizador
    model: PreTrainedModel,  # modelo entrenado
    tokenizer: PreTrainedTokenizerBase,  # tokenizador
    output_dir: Path = MODEL_DIR,  # models/distilbert-dreaddit
) -> Path:
    """Exporta los pesos y el tokenizador en formato Hugging Face."""
    output_dir.mkdir(parents=True, exist_ok=True)  # crea carpeta si no existe
    model.save_pretrained(output_dir)  # guarda pesos (~268 MB) y config.json
    tokenizer.save_pretrained(output_dir)  # guarda vocabulario y config del tokenizador
    return output_dir  # regresa ruta donde se guardo


def run_transformer(  # flujo completo de extremo a extremo
    num_train_epochs: int = 3,  # 3 epocas
    seed: int = SEED,  # semilla 42
    save: bool = True,  # si guarda modelo y transformer.json
) -> Dict[str, object]:
    """Ejecuta carga, tokenización, fine-tuning, evaluación y exportación."""
    _validate_epochs(num_train_epochs)  # valida epocas
    set_seed(seed)  # fija semillas
    train_df, val_df, test_df = load_dreaddit(seed=seed)  # carga Dreaddit con contrato
    tokenizer = create_tokenizer()  # carga tokenizador WordPiece
    train_dataset, val_dataset, test_dataset = prepare_datasets(  # tokeniza los 3 splits
        train_df,  # train
        val_df,  # val
        test_df,  # test
        tokenizer,  # tokenizador
    )
    trainer = train_model(  # entrena DistilBERT y carga mejor epoca
        train_dataset,  # train tokenizado
        val_dataset,  # val tokenizado
        tokenizer,  # tokenizador
        num_train_epochs=num_train_epochs,  # 3 epocas
        seed=seed,  # semilla 42
    )
    test_metrics = evaluate_model(trainer, test_dataset, test_df["label"])  # evalua en test

    if save:  # guarda modelo y metricas oficiales
        save_model(trainer.model, tokenizer)  # exporta a models/distilbert-dreaddit/
        save_metrics_file(test_metrics, METRICS_DIR / "transformer.json")  # guarda JSON

    return {  # regresa objetos y metricas
        "trainer": trainer,  # entrenador con modelo final
        "tokenizer": tokenizer,  # tokenizador
        "test_metrics": test_metrics,  # metricas en test
        "model_dir": MODEL_DIR,  # ruta exportada
    }


if __name__ == "__main__":  # corre si ejecutas: python -m src.train_transformer
    results = run_transformer()  # ejecuta todo el fine-tuning
    print(f"Test -> {format_metrics(results['test_metrics'])}")  # imprime metricas finales
    print(f"Modelo exportado en: {results['model_dir']}")  # imprime carpeta del modelo
