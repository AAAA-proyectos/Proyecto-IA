"""Interfaz web interactiva con Gradio para deteccion de estres."""

from __future__ import annotations  # permite tipos modernos en anotaciones

import os  # leer variable de entorno GRADIO_SHARE
from pathlib import Path  # manejo de rutas
from typing import Dict, Tuple  # tipos de datos

import torch  # PyTorch para inferencia en GPU o CPU
import torch.nn.functional as F  # funcion softmax para convertir logits a %
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase  # carga de DistilBERT

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]  # carpeta raiz del repo
DEFAULT_MODEL_DIR: Path = PROJECT_ROOT / "models" / "distilbert-dreaddit"  # ruta donde van los pesos entrenados
FALLBACK_MODEL_NAME: str = "distilbert-base-uncased"  # modelo base de respaldo si faltan pesos locales
MAX_LENGTH: int = 256  # limite de 256 tokens igual que en entrenamiento
LABELS: tuple[str, str] = ("No estres", "Estres")  # nombres visibles para clases 0 y 1

SAMPLE_POSTS: list[list[str]] = [  # 3 ejemplos precargados en la demo
    [  # ejemplo 1: estres claro
        "I feel completely overwhelmed by everything right now. My heart is racing, I can't sleep, "
        "and every small task feels like an impossible mountain. I just want the anxiety to stop."
    ],
    [  # ejemplo 2: texto neutral sin estres
        "Spent the afternoon reorganizing my bookshelf by color and genre. "
        "It took a few hours, but having everything sorted feels great and now I am making tea."
    ],
    [  # ejemplo 3: contraste con 'but' (resolucion positiva)
        "Work was pretty hectic earlier this week with tight deadlines, but after submitting the report "
        "today I went for a relaxing run and finally got some decent rest."
    ],
]


class StressPredictor:  # clase que carga el modelo y predice probabilidades
    """Encapsula la carga de modelo y la inferencia de probabilidades."""

    def __init__(self, model_source: Path | str | None = None) -> None:  # constructor
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # usa GPU si hay, si no CPU
        self.model, self.tokenizer = self._load_artifacts(model_source)  # carga modelo y tokenizador
        self.model.eval()  # pone el modelo en modo evaluacion (apaga dropout)

    def _load_artifacts(  # carga pesos locales o respaldo
        self,
        source: Path | str | None,  # ruta opcional al modelo
    ) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
        target = Path(source) if source else DEFAULT_MODEL_DIR  # usa ruta pasada o models/distilbert-dreaddit
        if target.is_dir() and (target / "config.json").is_file():  # si existen pesos entrenados locales
            print(f"[INFO] Cargando modelo local desde: {target}")  # avisa carga local
            tokenizer = AutoTokenizer.from_pretrained(str(target))  # carga tokenizador guardado
            model = AutoModelForSequenceClassification.from_pretrained(str(target))  # carga DistilBERT afinado
        else:  # si no se descargaron los pesos de Drive
            print(f"[WARN] No se encontro modelo en {target}. Usando base: {FALLBACK_MODEL_NAME}")  # avisa respaldo
            tokenizer = AutoTokenizer.from_pretrained(FALLBACK_MODEL_NAME)  # carga tokenizador base
            model = AutoModelForSequenceClassification.from_pretrained(  # carga modelo base sin fine-tuning
                FALLBACK_MODEL_NAME,  # distilbert-base-uncased
                num_labels=2,  # 2 clases
            )
        model.to(self.device)  # mueve modelo a GPU o CPU
        return model, tokenizer  # regresa ambos objetos

    def predict(self, text: str) -> Dict[str, float]:  # recibe texto y devuelve % por clase
        """Calcula probabilidades normalizadas para las clases de estres."""
        if not text or not text.strip():  # si el cuadro esta vacio
            return {LABELS[0]: 0.5, LABELS[1]: 0.5}  # regresa 50/50 neutro

        inputs = self.tokenizer(  # tokeniza el texto escrito por el usuario
            text.strip(),  # quita espacios sobrantes
            max_length=MAX_LENGTH,  # maximo 256 tokens
            truncation=True,  # corta si pasa de 256
            padding=True,  # rellena si hace falta
            return_tensors="pt",  # devuelve tensores de PyTorch
        ).to(self.device)  # mueve tensores a GPU/CPU

        with torch.no_grad():  # desactiva gradientes (mas rapido y menos RAM)
            outputs = self.model(**inputs)  # pasa tokens por DistilBERT
            probabilities = F.softmax(outputs.logits, dim=-1).squeeze(0)  # convierte logits a probabilidades (suman 1)

        return {  # regresa diccionario para el componente gr.Label
            LABELS[0]: float(probabilities[0].item()),  # probabilidad de No estres
            LABELS[1]: float(probabilities[1].item()),  # probabilidad de Estres
        }


def create_ui(predictor: StressPredictor):  # construye la pagina web de Gradio
    """Construye la aplicacion web con Gradio."""
    import gradio as gr  # importa Gradio al momento de lanzar UI

    title = "Deteccion de senales de estres en redes sociales"  # titulo principal
    description = (  # descripcion + aviso etico obligatorio
        "Clasificador basado en DistilBERT fine-tuneado sobre el corpus Dreaddit (Reddit). "
        "Nota: Esta herramienta solo detecta patrones linguisticos de estres y NO constituye "
        "un instrumento de diagnostico clinico o psicologico."
    )

    with gr.Blocks(title="Detector de Estres - DistilBERT") as demo:  # contenedor principal de la app
        gr.Markdown(f"# {title}\n\n{description}")  # muestra titulo y aviso etico
        with gr.Row():  # fila con 2 columnas (entrada izquierda, salida derecha)
            with gr.Column(scale=2):  # columna izquierda mas ancha
                text_input = gr.Textbox(  # caja de texto para pegar el post
                    lines=6,  # altura de 6 lineas
                    placeholder="Pega aqui el texto de la publicacion de Reddit en ingles...",  # texto guia
                    label="Publicacion a evaluar",  # etiqueta del campo
                )
                submit_btn = gr.Button("Analizar texto", variant="primary")  # boton azul principal
                clear_btn = gr.ClearButton()  # boton para limpiar campos
            with gr.Column(scale=1):  # columna derecha para resultados
                label_output = gr.Label(num_top_classes=2, label="Prediccion y confianza")  # barras de %

        gr.Examples(  # botones rapidos con los 3 ejemplos de prueba
            examples=SAMPLE_POSTS,  # lista de 3 textos
            inputs=[text_input],  # al dar clic llena text_input
            label="Ejemplos de prueba (Dreaddit)",  # titulo de ejemplos
        )

        submit_btn.click(  # conecta clic del boton con predictor.predict
            fn=predictor.predict,  # funcion que se ejecuta
            inputs=[text_input],  # entrada: texto del usuario
            outputs=[label_output],  # salida: barras de probabilidad
        )
        clear_btn.add([text_input, label_output])  # limpia entrada y salida

    return demo  # regresa app lista para lanzar


def main() -> None:  # punto de entrada de la demo
    """Punto de entrada de la aplicacion Gradio."""
    predictor = StressPredictor()  # inicializa modelo y tokenizador
    demo = create_ui(predictor)  # construye interfaz Gradio
    share = os.getenv("GRADIO_SHARE", "False").lower() in ("true", "1")  # link publico opcional (util en Colab)
    demo.launch(server_name="0.0.0.0", server_port=7860, share=share)  # levanta servidor en puerto 7860


if __name__ == "__main__":  # corre si ejecutas: python -m src.app
    main()  # arranca la aplicacion web
