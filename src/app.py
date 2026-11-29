"""Interfaz web interactiva con Gradio para deteccion de estres."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR: Path = PROJECT_ROOT / "models" / "distilbert-dreaddit"
FALLBACK_MODEL_NAME: str = "distilbert-base-uncased"
MAX_LENGTH: int = 256
LABELS: tuple[str, str] = ("No estres", "Estres")

SAMPLE_POSTS: list[list[str]] = [
    [
        "I feel completely overwhelmed by everything right now. My heart is racing, I can't sleep, "
        "and every small task feels like an impossible mountain. I just want the anxiety to stop."
    ],
    [
        "Spent the afternoon reorganizing my bookshelf by color and genre. "
        "It took a few hours, but having everything sorted feels great and now I am making tea."
    ],
    [
        "Work was pretty hectic earlier this week with tight deadlines, but after submitting the report "
        "today I went for a relaxing run and finally got some decent rest."
    ],
]


class StressPredictor:
    """Encapsula la carga de modelo y la inferencia de probabilidades."""

    def __init__(self, model_source: Path | str | None = None) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.tokenizer = self._load_artifacts(model_source)
        self.model.eval()

    def _load_artifacts(
        self,
        source: Path | str | None,
    ) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
        target = Path(source) if source else DEFAULT_MODEL_DIR
        if target.is_dir() and (target / "config.json").is_file():
            print(f"[INFO] Cargando modelo local desde: {target}")
            tokenizer = AutoTokenizer.from_pretrained(str(target))
            model = AutoModelForSequenceClassification.from_pretrained(str(target))
        else:
            print(f"[WARN] No se encontro modelo en {target}. Usando base: {FALLBACK_MODEL_NAME}")
            tokenizer = AutoTokenizer.from_pretrained(FALLBACK_MODEL_NAME)
            model = AutoModelForSequenceClassification.from_pretrained(
                FALLBACK_MODEL_NAME,
                num_labels=2,
            )
        model.to(self.device)
        return model, tokenizer

    def predict(self, text: str) -> Dict[str, float]:
        """Calcula probabilidades normalizadas para las clases de estres."""
        if not text or not text.strip():
            return {LABELS[0]: 0.5, LABELS[1]: 0.5}

        inputs = self.tokenizer(
            text.strip(),
            max_length=MAX_LENGTH,
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probabilities = F.softmax(outputs.logits, dim=-1).squeeze(0)

        return {
            LABELS[0]: float(probabilities[0].item()),
            LABELS[1]: float(probabilities[1].item()),
        }


def create_ui(predictor: StressPredictor):
    """Construye la aplicacion web con Gradio."""
    import gradio as gr

    title = "Deteccion de senales de estres en redes sociales"
    description = (
        "Clasificador basado en DistilBERT fine-tuneado sobre el corpus Dreaddit (Reddit). "
        "Nota: Esta herramienta solo detecta patrones linguisticos de estres y NO constituye "
        "un instrumento de diagnostico clinico o psicologico."
    )

    with gr.Blocks(title="Detector de Estres - DistilBERT") as demo:
        gr.Markdown(f"# {title}\n\n{description}")
        with gr.Row():
            with gr.Column(scale=2):
                text_input = gr.Textbox(
                    lines=6,
                    placeholder="Pega aqui el texto de la publicacion de Reddit en ingles...",
                    label="Publicacion a evaluar",
                )
                submit_btn = gr.Button("Analizar texto", variant="primary")
                clear_btn = gr.ClearButton()
            with gr.Column(scale=1):
                label_output = gr.Label(num_top_classes=2, label="Prediccion y confianza")

        gr.Examples(
            examples=SAMPLE_POSTS,
            inputs=[text_input],
            label="Ejemplos de prueba (Dreaddit)",
        )

        submit_btn.click(
            fn=predictor.predict,
            inputs=[text_input],
            outputs=[label_output],
        )
        clear_btn.add([text_input, label_output])

    return demo


def main() -> None:
    """Punto de entrada de la aplicacion Gradio."""
    predictor = StressPredictor()
    demo = create_ui(predictor)
    share = os.getenv("GRADIO_SHARE", "False").lower() in ("true", "1")
    demo.launch(server_name="0.0.0.0", server_port=7860, share=share)


if __name__ == "__main__":
    main()
