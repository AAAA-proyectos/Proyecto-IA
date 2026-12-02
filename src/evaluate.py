"""Métricas de evaluación compartidas del proyecto (Persona 3).

Implementa el contrato común para que el baseline (TF-IDF + Regresión
Logística) y el Transformer (DistilBERT) se evalúen exactamente igual:

    compute_metrics(y_true, y_pred) -> {"accuracy", "precision", "recall", "f1"}

Convenciones:
    - Clase positiva: `1` = estrés, `0` = no estrés.
    - `precision`, `recall` y `f1` se calculan para la clase positiva
      (`average="binary"`, `pos_label=1`), que es la que interesa detectar.
    - Los resultados se guardan como JSON en `results/metrics/` con esas
      mismas cuatro llaves (por ejemplo `baseline.json`, `transformer.json`).

Uso típico (Persona 4, con el `Trainer` de Hugging Face):

    from src.evaluate import compute_metrics, save_metrics
    metrics = compute_metrics(test_labels, test_preds)
    save_metrics(metrics, "results/metrics/transformer.json")
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

# Carpetas del proyecto: se calculan desde este archivo para que funcionen
# en cualquier computadora.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
METRICS_DIR: Path = PROJECT_ROOT / "results" / "metrics"
FIGURES_DIR: Path = PROJECT_ROOT / "results" / "figures"

# Nombres de las métricas (contrato del equipo) y de las clases.
# La posición coincide con la etiqueta: 0 = No estrés, 1 = Estrés.
METRIC_KEYS: tuple[str, ...] = ("accuracy", "precision", "recall", "f1")
CLASS_NAMES: tuple[str, str] = ("No estrés", "Estrés")

# Una ruta puede llegar como texto o como objeto Path.
PathLike = Union[str, Path]


def compute_metrics(y_true: Iterable[int], y_pred: Iterable[int]) -> Dict[str, float]:
    """Calcula accuracy, precisión, recall y F1 de la clase "estrés" (1).

    Args:
        y_true: Etiquetas reales (0 = no estrés, 1 = estrés).
        y_pred: Etiquetas predichas por el modelo (0 o 1).

    Returns:
        Diccionario `{"accuracy", "precision", "recall", "f1"}` con valores
        `float` entre 0 y 1.

    Raises:
        ValueError: Si las longitudes no coinciden o hay etiquetas fuera de {0, 1}.
    """
    # 1) Convierte las listas en arreglos de números enteros.
    y_true_arr = np.asarray(list(y_true)).astype(int)
    y_pred_arr = np.asarray(list(y_pred)).astype(int)

    # 2) Debe haber una predicción por cada etiqueta real.
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(
            f"y_true y y_pred tienen tamaños distintos: {y_true_arr.shape} vs {y_pred_arr.shape}"
        )
    # 3) Solo se aceptan 0 y 1; cualquier otro valor es un error.
    invalid = (set(np.unique(y_true_arr)) | set(np.unique(y_pred_arr))) - {0, 1}
    if invalid:
        raise ValueError(f"Se encontraron etiquetas fuera de {{0, 1}}: {invalid}")

    # 4) Calcula las métricas de la clase 1 (estrés):
    #    precisión = VP / (VP + FP)
    #    recall    = VP / (VP + FN)
    #    F1        = 2 * precisión * recall / (precisión + recall)
    # zero_division=0 regresa 0 si la división no se puede hacer.
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        average="binary",
        pos_label=1,
        zero_division=0,
    )
    # 5) Regresa el diccionario acordado.
    #    accuracy = (VP + VN) / total
    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def hf_compute_metrics(eval_pred) -> Dict[str, float]:
    """Adaptador para `transformers.Trainer(compute_metrics=...)`.

    Recibe la tupla `(logits, labels)` que entrega el `Trainer`, toma el
    `argmax` de los logits y llama a `compute_metrics`.
    """
    # Los logits son las puntuaciones que da DistilBERT a cada clase.
    logits, labels = eval_pred
    # argmax elige la clase con la puntuación más alta (0 o 1).
    preds = np.argmax(logits, axis=-1)
    return compute_metrics(labels, preds)


def get_confusion_matrix(y_true: Iterable[int], y_pred: Iterable[int]) -> np.ndarray:
    """Regresa la matriz de confusión 2x2 con orden de clases `[0, 1]`.

    Filas = clase real, columnas = clase predicha:
        [[VN, FP],
         [FN, VP]]
    """
    # labels=[0, 1] fija el orden: primero no estrés y luego estrés.
    return confusion_matrix(list(y_true), list(y_pred), labels=[0, 1])


def plot_confusion_matrix(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    title: str = "Matriz de confusión",
    save_path: Optional[PathLike] = None,
    normalize: bool = False,
    ax: Optional[plt.Axes] = None,
    cmap: str = "Blues",
) -> plt.Axes:
    """Dibuja (y opcionalmente guarda) la matriz de confusión.

    Args:
        y_true: Etiquetas reales.
        y_pred: Etiquetas predichas.
        title: Título de la gráfica.
        save_path: Si se indica, guarda la figura en esa ruta (PNG, 200 dpi).
        normalize: Si es `True`, muestra proporciones por fila (recall por clase).
        ax: Ejes de matplotlib donde dibujar; si es `None` se crea una figura.
        cmap: Mapa de color de matplotlib.

    Returns:
        Los ejes con la matriz dibujada.
    """
    cm = get_confusion_matrix(y_true, y_pred)
    # Divide cada fila entre su total para mostrar proporciones en vez de conteos.
    if normalize:
        cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    # Si no recibe dónde dibujar, crea una figura nueva.
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4.5))

    # Dibuja la matriz y pone títulos a los ejes.
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(CLASS_NAMES))
    disp.plot(ax=ax, cmap=cmap, values_format=".2f" if normalize else "d", colorbar=False)
    ax.set_title(title)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Clase real")
    ax.grid(False)

    # Guarda la imagen solo si se indicó una ruta (crea la carpeta si falta).
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        ax.figure.tight_layout()
        ax.figure.savefig(save_path, dpi=200, bbox_inches="tight")

    return ax


def save_metrics(metrics: Dict[str, float], path: PathLike) -> Path:
    """Guarda las métricas como JSON con exactamente las llaves del contrato.

    Args:
        metrics: Diccionario que contiene al menos `accuracy`, `precision`,
            `recall` y `f1`.
        path: Ruta destino (por ejemplo `results/metrics/baseline.json`).

    Returns:
        La ruta donde se guardó el archivo.
    """
    # Antes de guardar, revisa que estén las cuatro métricas.
    missing = [k for k in METRIC_KEYS if k not in metrics]
    if missing:
        raise ValueError(f"Faltan llaves en las métricas: {missing}")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Redondea a 4 decimales y escribe el archivo JSON.
    payload = {k: round(float(metrics[k]), 4) for k in METRIC_KEYS}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load_metrics(path: PathLike) -> Dict[str, float]:
    """Lee un JSON de métricas de `results/metrics/` y valida sus llaves."""
    # Lee el JSON y revisa que tenga las cuatro métricas.
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [k for k in METRIC_KEYS if k not in data]
    if missing:
        raise ValueError(f"El archivo {path} no tiene las llaves: {missing}")
    return {k: float(data[k]) for k in METRIC_KEYS}


def format_metrics(metrics: Dict[str, float], keys: Sequence[str] = METRIC_KEYS) -> str:
    """Texto corto para imprimir métricas: `accuracy=0.7650 | precision=...`."""
    # .4f muestra cada número con 4 decimales.
    return " | ".join(f"{k}={metrics[k]:.4f}" for k in keys)


if __name__ == "__main__":
    # Prueba rápida con datos de juguete (no requiere descargar Dreaddit).
    y_true = [1, 1, 1, 0, 0, 0, 1, 0]
    y_pred = [1, 0, 1, 0, 1, 0, 1, 0]
    m = compute_metrics(y_true, y_pred)
    # assert detiene el programa si el resultado no es el esperado.
    assert set(m) == set(METRIC_KEYS)
    assert abs(m["accuracy"] - 0.75) < 1e-9
    assert abs(m["precision"] - 0.75) < 1e-9
    assert abs(m["recall"] - 0.75) < 1e-9
    print("compute_metrics OK:", format_metrics(m))
    print("Matriz de confusión:\n", get_confusion_matrix(y_true, y_pred))
