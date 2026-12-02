"""Métricas de evaluación compartidas del proyecto (Persona 3).

Implementa el contrato común para que el baseline (TF-IDF + Regresión
Logística) y el Transformer (DistilBERT) se evalúen exactamente igual:

    compute_metrics(y_true, y_pred) -> {"accuracy", "precision", "recall", "f1"}
"""

from __future__ import annotations  # permite tipos modernos en anotaciones

import json  # leer y guardar archivos .json
from pathlib import Path  # manejo de rutas multiplataforma
from typing import Dict, Iterable, Optional, Sequence, Union  # tipos de datos

import matplotlib.pyplot as plt  # graficar matrices de confusion
import numpy as np  # arreglos numericos
from sklearn.metrics import (  # funciones oficiales de metricas
    ConfusionMatrixDisplay,  # dibuja matriz de confusion
    accuracy_score,  # calcula accuracy
    confusion_matrix,  # calcula matriz 2x2
    precision_recall_fscore_support,  # calcula precision, recall y F1
)

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]  # carpeta raiz del repo
METRICS_DIR: Path = PROJECT_ROOT / "results" / "metrics"  # carpeta donde van los .json
FIGURES_DIR: Path = PROJECT_ROOT / "results" / "figures"  # carpeta donde van las .png

METRIC_KEYS: tuple[str, ...] = ("accuracy", "precision", "recall", "f1")  # llaves oficiales del contrato
CLASS_NAMES: tuple[str, str] = ("No estrés", "Estrés")  # etiquetas legibles para graficas

PathLike = Union[str, Path]  # acepta ruta como str o Path


def compute_metrics(y_true: Iterable[int], y_pred: Iterable[int]) -> Dict[str, float]:  # funcion compartida de metricas
    """Calcula accuracy, precisión, recall y F1 de la clase "estrés" (1)."""
    y_true_arr = np.asarray(list(y_true)).astype(int)  # convierte etiquetas reales a array int
    y_pred_arr = np.asarray(list(y_pred)).astype(int)  # convierte predicciones a array int

    if y_true_arr.shape != y_pred_arr.shape:  # valida que tengan el mismo tamano
        raise ValueError(  # error si no coinciden longitudes
            f"y_true y y_pred tienen tamaños distintos: {y_true_arr.shape} vs {y_pred_arr.shape}"
        )
    invalid = (set(np.unique(y_true_arr)) | set(np.unique(y_pred_arr))) - {0, 1}  # revisa valores validos
    if invalid:  # si hay algo distinto a 0 o 1
        raise ValueError(f"Se encontraron etiquetas fuera de {{0, 1}}: {invalid}")  # lanza error

    precision, recall, f1, _ = precision_recall_fscore_support(  # calcula metricas binarias
        y_true_arr,  # etiquetas reales
        y_pred_arr,  # predicciones del modelo
        average="binary",  # evaluacion binaria
        pos_label=1,  # clase positiva = 1 (estres)
        zero_division=0,  # evita error si denominador es 0
    )
    return {  # regresa diccionario del contrato
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),  # aciertos totales / total
        "precision": float(precision),  # VP / (VP + FP)
        "recall": float(recall),  # VP / (VP + FN)
        "f1": float(f1),  # media armonica de precision y recall
    }


def hf_compute_metrics(eval_pred) -> Dict[str, float]:  # adaptador para Hugging Face Trainer
    """Recibe `(logits, labels)` del Trainer, toma `argmax` y llama a `compute_metrics`."""
    logits, labels = eval_pred  # separa puntuaciones crudas y etiquetas reales
    preds = np.argmax(logits, axis=-1)  # elige clase con mayor puntaje (0 o 1)
    return compute_metrics(labels, preds)  # evalua con la misma funcion compartida


def get_confusion_matrix(y_true: Iterable[int], y_pred: Iterable[int]) -> np.ndarray:  # matriz 2x2 [[VN,FP],[FN,VP]]
    """Regresa la matriz de confusión 2x2 con orden de clases `[0, 1]`."""
    return confusion_matrix(list(y_true), list(y_pred), labels=[0, 1])  # calcula conteos por clase


def plot_confusion_matrix(  # dibuja y guarda la matriz de confusion
    y_true: Iterable[int],  # etiquetas reales
    y_pred: Iterable[int],  # etiquetas predichas
    title: str = "Matriz de confusión",  # titulo de la grafica
    save_path: Optional[PathLike] = None,  # ruta para guardar .png (opcional)
    normalize: bool = False,  # True muestra porcentajes por fila
    ax: Optional[plt.Axes] = None,  # eje existente de matplotlib (opcional)
    cmap: str = "Blues",  # paleta de color azul
) -> plt.Axes:
    """Dibuja (y opcionalmente guarda) la matriz de confusión."""
    cm = get_confusion_matrix(y_true, y_pred)  # obtiene matriz 2x2
    if normalize:  # si se pidio normalizada
        cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)  # divide cada fila entre su suma

    if ax is None:  # si no pasaron eje
        _, ax = plt.subplots(figsize=(5, 4.5))  # crea figura nueva

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(CLASS_NAMES))  # prepara display
    disp.plot(ax=ax, cmap=cmap, values_format=".2f" if normalize else "d", colorbar=False)  # dibuja celdas
    ax.set_title(title)  # pone titulo
    ax.set_xlabel("Predicción")  # etiqueta eje X
    ax.set_ylabel("Clase real")  # etiqueta eje Y
    ax.grid(False)  # quita cuadricula encima

    if save_path is not None:  # si se indico ruta de guardado
        save_path = Path(save_path)  # convierte a Path
        save_path.parent.mkdir(parents=True, exist_ok=True)  # crea carpetas si no existen
        ax.figure.tight_layout()  # ajusta margenes
        ax.figure.savefig(save_path, dpi=200, bbox_inches="tight")  # guarda PNG en alta calidad

    return ax  # regresa el eje dibujado


def save_metrics(metrics: Dict[str, float], path: PathLike) -> Path:  # guarda metricas en JSON
    """Guarda las métricas como JSON con exactamente las llaves del contrato."""
    missing = [k for k in METRIC_KEYS if k not in metrics]  # revisa llaves faltantes
    if missing:  # si falta alguna metrica
        raise ValueError(f"Faltan llaves en las métricas: {missing}")  # detiene con error

    path = Path(path)  # convierte a Path
    path.parent.mkdir(parents=True, exist_ok=True)  # asegura que exista la carpeta
    payload = {k: round(float(metrics[k]), 4) for k in METRIC_KEYS}  # redondea a 4 decimales
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")  # escribe JSON
    return path  # regresa ruta guardada


def load_metrics(path: PathLike) -> Dict[str, float]:  # lee un JSON de metricas guardado
    """Lee un JSON de métricas de `results/metrics/` y valida sus llaves."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))  # carga diccionario desde archivo
    missing = [k for k in METRIC_KEYS if k not in data]  # revisa que esten las 4 llaves
    if missing:  # si falta alguna
        raise ValueError(f"El archivo {path} no tiene las llaves: {missing}")  # lanza error
    return {k: float(data[k]) for k in METRIC_KEYS}  # regresa diccionario validado


def format_metrics(metrics: Dict[str, float], keys: Sequence[str] = METRIC_KEYS) -> str:  # formatea para imprimir
    """Texto corto para imprimir métricas: `accuracy=0.7650 | precision=...`."""
    return " | ".join(f"{k}={metrics[k]:.4f}" for k in keys)  # une metricas en una linea


if __name__ == "__main__":  # prueba rapida: python -m src.evaluate
    y_true = [1, 1, 1, 0, 0, 0, 1, 0]  # datos de juguete reales
    y_pred = [1, 0, 1, 0, 1, 0, 1, 0]  # predicciones de prueba
    m = compute_metrics(y_true, y_pred)  # calcula metricas
    assert set(m) == set(METRIC_KEYS)  # valida llaves
    assert abs(m["accuracy"] - 0.75) < 1e-9  # valida accuracy esperado (6/8)
    assert abs(m["precision"] - 0.75) < 1e-9  # valida precision esperada (3/4)
    assert abs(m["recall"] - 0.75) < 1e-9  # valida recall esperado (3/4)
    print("compute_metrics OK:", format_metrics(m))  # imprime resultado
    print("Matriz de confusión:\n", get_confusion_matrix(y_true, y_pred))  # imprime matriz 2x2
