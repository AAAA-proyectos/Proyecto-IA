"""Entrenamiento reproducible de DistilBERT para detectar estrés en Dreaddit."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
)

from src.data import load_dreaddit
from src.evaluate import METRICS_DIR, compute_metrics, format_metrics, hf_compute_metrics
from src.evaluate import save_metrics as save_metrics_file

SEED: int = 42
MODEL_NAME: str = "distilbert-base-uncased"
MAX_LENGTH: int = 256
MODEL_DIR: Path = Path(__file__).resolve().parents[1] / "models" / "distilbert-dreaddit"
TRAINING_OUTPUT_DIR: Path = (
    Path(__file__).resolve().parents[1] / "checkpoints" / "distilbert-dreaddit"
)


def set_seed(seed: int = SEED) -> None:
    """Fija las semillas de Python, NumPy y PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_tokenizer(model_name: str = MODEL_NAME) -> PreTrainedTokenizerBase:
    """Carga el tokenizador preentrenado de Hugging Face."""
    return AutoTokenizer.from_pretrained(model_name)


def _tokenize_split(
    split_df: pd.DataFrame,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = MAX_LENGTH,
) -> Dataset:
    """Convierte un split del contrato compartido a un Dataset tokenizado."""
    required_columns = {"text", "label"}
    missing_columns = required_columns - set(split_df.columns)
    if missing_columns:
        raise ValueError(f"Faltan columnas requeridas: {sorted(missing_columns)}")

    dataset = Dataset.from_dict(
        {
            "text": split_df["text"].astype(str).tolist(),
            "labels": split_df["label"].astype(int).tolist(),
        }
    )
    return dataset.map(
        lambda batch: tokenizer(
            batch["text"],
            max_length=max_length,
            truncation=True,
            padding=True,
        ),
        batched=True,
        remove_columns=["text"],
    )


def prepare_datasets(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = MAX_LENGTH,
) -> Tuple[Dataset, Dataset, Dataset]:
    """Tokeniza train, validación y prueba con la misma configuración."""
    return (
        _tokenize_split(train_df, tokenizer, max_length=max_length),
        _tokenize_split(val_df, tokenizer, max_length=max_length),
        _tokenize_split(test_df, tokenizer, max_length=max_length),
    )


def _validate_epochs(num_train_epochs: int) -> None:
    if num_train_epochs not in (3, 4):
        raise ValueError("num_train_epochs debe ser 3 o 4.")


def build_training_arguments(
    output_dir: Path = TRAINING_OUTPUT_DIR,
    num_train_epochs: int = 3,
    seed: int = SEED,
) -> TrainingArguments:
    """Construye la configuración de entrenamiento y selección por F1."""
    _validate_epochs(num_train_epochs)
    return TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=2e-5,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        seed=seed,
        data_seed=seed,
        logging_strategy="epoch",
        save_total_limit=1,
        report_to="none",
    )


def train_model(
    train_dataset: Dataset,
    val_dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    num_train_epochs: int = 3,
    seed: int = SEED,
    model_name: str = MODEL_NAME,
    output_dir: Path = TRAINING_OUTPUT_DIR,
) -> Trainer:
    """Ajusta DistilBERT y devuelve el Trainer con el mejor modelo cargado."""
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
    )
    trainer = Trainer(
        model=model,
        args=build_training_arguments(
            output_dir=output_dir,
            num_train_epochs=num_train_epochs,
            seed=seed,
        ),
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=hf_compute_metrics,
    )
    trainer.train()
    return trainer


def evaluate_model(
    trainer: Trainer,
    test_dataset: Dataset,
    y_true: Iterable[int],
) -> Dict[str, float]:
    """Evalúa una sola vez en test usando las métricas oficiales del proyecto."""
    predictions = trainer.predict(test_dataset).predictions
    y_pred = np.argmax(predictions, axis=-1)
    return compute_metrics(y_true, y_pred)


def save_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    output_dir: Path = MODEL_DIR,
) -> Path:
    """Exporta los pesos y el tokenizador en formato Hugging Face."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    return output_dir


def run_transformer(
    num_train_epochs: int = 3,
    seed: int = SEED,
    save: bool = True,
) -> Dict[str, object]:
    """Ejecuta carga, tokenización, fine-tuning, evaluación y exportación."""
    _validate_epochs(num_train_epochs)
    set_seed(seed)
    train_df, val_df, test_df = load_dreaddit(seed=seed)
    tokenizer = create_tokenizer()
    train_dataset, val_dataset, test_dataset = prepare_datasets(
        train_df,
        val_df,
        test_df,
        tokenizer,
    )
    trainer = train_model(
        train_dataset,
        val_dataset,
        tokenizer,
        num_train_epochs=num_train_epochs,
        seed=seed,
    )
    test_metrics = evaluate_model(trainer, test_dataset, test_df["label"])

    if save:
        save_model(trainer.model, tokenizer)
        save_metrics_file(test_metrics, METRICS_DIR / "transformer.json")

    return {
        "trainer": trainer,
        "tokenizer": tokenizer,
        "test_metrics": test_metrics,
        "model_dir": MODEL_DIR,
    }


if __name__ == "__main__":
    results = run_transformer()
    print(f"Test -> {format_metrics(results['test_metrics'])}")
    print(f"Modelo exportado en: {results['model_dir']}")
