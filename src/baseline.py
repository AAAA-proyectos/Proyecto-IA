"""Modelo baseline clásico: TF-IDF + Regresión Logística (Persona 3).

Sirve como punto de comparación para el Transformer (DistilBERT). Usa
exactamente los mismos splits que el resto del equipo (`src/data.py`) y las
mismas métricas (`src/evaluate.py`).

Metodología:
    1. Representación TF-IDF de unigramas y bigramas (bolsa de palabras
       ponderada; no considera el orden ni el contexto de las palabras).
    2. Regresión Logística con regularización L2.
    3. El hiperparámetro `C` se elige con el conjunto de validación (`val`),
       maximizando el F1 de la clase "estrés". El conjunto de prueba (`test`)
       no interviene en el entrenamiento ni en la elección de `C`.

Salidas (al ejecutar `python -m src.baseline` desde la raíz del repo):
    - results/metrics/baseline.json          (accuracy, precision, recall, f1 en test)
    - results/metrics/baseline_detalles.json (C elegido, búsqueda en val, matriz de confusión)
    - results/figures/04_matriz_confusion_baseline.png
    - results/figures/05_baseline_palabras_clave.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data import SEED, load_dreaddit
from src.evaluate import (
    FIGURES_DIR,
    METRICS_DIR,
    compute_metrics,
    format_metrics,
    get_confusion_matrix,
    plot_confusion_matrix,
    save_metrics,
)

# Valores de C (inverso de la regularización) que se prueban en validación.
C_GRID: Tuple[float, ...] = (0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0)

# Configuración fija del vectorizador TF-IDF.
TFIDF_PARAMS: Dict[str, object] = {
    "lowercase": True,
    "strip_accents": "unicode",
    "ngram_range": (1, 2),  # unigramas + bigramas ("not happy", "panic attack")
    "min_df": 2,  # ignora términos que aparecen en un solo post (ruido)
    "max_df": 0.95,  # ignora términos casi universales
    "sublinear_tf": True,  # usa 1 + log(tf) para suavizar repeticiones
}


# ---------- 1. Construcción del modelo ----------
def build_pipeline(C: float = 1.0, seed: int = SEED) -> Pipeline:
    """Crea el pipeline TF-IDF + Regresión Logística sin entrenar."""
    # Pipeline encadena dos pasos: texto -> TF-IDF (números) -> Regresión Logística.
    # TF-IDF aprende su vocabulario solo con los textos que recibe fit().
    return Pipeline(
        steps=[
            # Paso 1: cada término pesa más si sale en el post y es raro en los demás.
            ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
            (
                # Paso 2: aprende un peso por término y calcula P(estrés).
                "clf",
                LogisticRegression(
                    C=C,  # regularización L2 (valor por defecto de sklearn)
                    # Algoritmo que busca los pesos; max_iter limita sus repeticiones.
                    solver="liblinear",
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )


# ---------- 2. Selección de C ----------
def select_C(
    train: pd.DataFrame,
    val: pd.DataFrame,
    c_grid: Iterable[float] = C_GRID,
    seed: int = SEED,
) -> Tuple[float, pd.DataFrame]:
    """Elige `C` entrenando en `train` y midiendo F1 en `val`.

    Returns:
        `(mejor_C, tabla)` donde `tabla` tiene una fila por valor de C con
        sus métricas en validación. En empate de F1 gana el C más pequeño
        (modelo más regularizado).
    """
    rows = []
    # Por cada C: entrena con train y mide con val. Test no participa.
    for C in c_grid:
        model = build_pipeline(C=C, seed=seed).fit(train["text"], train["label"])
        metrics = compute_metrics(val["label"], model.predict(val["text"]))
        rows.append({"C": C, **metrics})

    table = pd.DataFrame(rows)
    # Ordena por F1 de mayor a menor; si empatan, primero el C más pequeño.
    # iloc[0] toma la primera fila, es decir, la ganadora.
    best_C = float(table.sort_values(["f1", "C"], ascending=[False, True]).iloc[0]["C"])
    return best_C, table


# ---------- 3. Entrenamiento final ----------
def train_baseline(
    train: pd.DataFrame,
    val: pd.DataFrame,
    c_grid: Iterable[float] = C_GRID,
    seed: int = SEED,
) -> Tuple[Pipeline, float, pd.DataFrame]:
    """Selecciona `C` en validación y entrena el modelo final en `train`."""
    best_C, search_table = select_C(train, val, c_grid=c_grid, seed=seed)
    # Con el mejor C, entrena el modelo final otra vez solo con train.
    model = build_pipeline(C=best_C, seed=seed).fit(train["text"], train["label"])
    return model, best_C, search_table


# ---------- 4. Interpretación: qué palabras pesan más ----------
def top_features(model: Pipeline, n: int = 15) -> pd.DataFrame:
    """Términos con mayor peso hacia "estrés" (+) y hacia "no estrés" (−).

    Como la Regresión Logística es lineal, cada coeficiente indica cuánto
    empuja ese término la predicción hacia una clase.
    """
    # Términos del vocabulario y su peso; ambos están en el mismo orden.
    vocab = np.asarray(model.named_steps["tfidf"].get_feature_names_out())
    coefs = model.named_steps["clf"].coef_.ravel()
    # argsort ordena de menor a mayor: al inicio quedan los términos de
    # "no estrés" (negativos) y al final los de "estrés" (positivos).
    order = np.argsort(coefs)
    # [::-1] invierte el orden para tomar primero los pesos más altos.
    stress = pd.DataFrame({"termino": vocab[order[::-1][:n]], "peso": coefs[order[::-1][:n]]})
    stress["clase"] = "Estrés"
    # Los primeros n son los pesos más negativos.
    no_stress = pd.DataFrame({"termino": vocab[order[:n]], "peso": coefs[order[:n]]})
    no_stress["clase"] = "No estrés"
    return pd.concat([stress, no_stress], ignore_index=True)


def plot_top_features(
    model: Pipeline,
    n: int = 15,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Gráfica de barras con los términos más indicativos de cada clase."""
    feats = top_features(model, n=n)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    # Dibuja una gráfica por clase, cada una con su color.
    for ax, clase, color in zip(axes, ("Estrés", "No estrés"), ("#E4572E", "#2E86AB")):
        # Invierte las filas para que el término más fuerte quede arriba.
        sub = feats[feats["clase"] == clase].iloc[::-1]
        # abs() quita el signo para comparar solo la fuerza del término.
        ax.barh(sub["termino"], sub["peso"].abs(), color=color)
        ax.set_title(f"Términos que indican «{clase}»")
        ax.set_xlabel("|coeficiente| de la Regresión Logística")
    fig.suptitle("Baseline TF-IDF + Regresión Logística: palabras clave", fontsize=14)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


# ---------- 5. Flujo completo ----------
def run_baseline(save: bool = True, seed: int = SEED) -> Dict[str, object]:
    """Ejecuta todo el flujo del baseline y (opcionalmente) guarda resultados.

    Returns:
        Diccionario con el modelo, el C elegido, la tabla de búsqueda y las
        métricas en validación y prueba.
    """
    # Carga los datos, elige C y entrena el modelo.
    train, val, test = load_dreaddit(seed=seed)
    model, best_C, search_table = train_baseline(train, val, seed=seed)

    # Evalúa en val y después en test, con las métricas compartidas.
    val_metrics = compute_metrics(val["label"], model.predict(val["text"]))
    test_pred = model.predict(test["text"])
    test_metrics = compute_metrics(test["label"], test_pred)
    cm = get_confusion_matrix(test["label"], test_pred)

    # Guarda los resultados para el reporte y la comparación.
    if save:
        save_metrics(test_metrics, METRICS_DIR / "baseline.json")
        # Detalles extra: configuración, búsqueda de C y matriz de confusión.
        details = {
            "modelo": "TF-IDF + Regresión Logística",
            "seed": seed,
            "tamanos": {"train": len(train), "val": len(val), "test": len(test)},
            "tfidf": {k: list(v) if isinstance(v, tuple) else v for k, v in TFIDF_PARAMS.items()},
            "vocabulario": int(len(model.named_steps["tfidf"].vocabulary_)),
            "regresion_logistica": {"C": best_C, "penalty": "l2", "solver": "liblinear"},
            "busqueda_C_en_val": search_table.round(4).to_dict(orient="records"),
            "metricas_val": {k: round(v, 4) for k, v in val_metrics.items()},
            "metricas_test": {k: round(v, 4) for k, v in test_metrics.items()},
            "matriz_confusion_test": {
                "orden": "[[VN, FP], [FN, VP]] (filas = real, columnas = predicción)",
                "valores": cm.tolist(),
            },
        }
        (METRICS_DIR / "baseline_detalles.json").write_text(
            json.dumps(details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        # Genera las dos figuras y las cierra para liberar memoria.
        ax = plot_confusion_matrix(
            test["label"],
            test_pred,
            title="Baseline TF-IDF + RL (test)",
            save_path=FIGURES_DIR / "04_matriz_confusion_baseline.png",
        )
        plt.close(ax.figure)
        plt.close(plot_top_features(model, save_path=FIGURES_DIR / "05_baseline_palabras_clave.png"))

    # Regresa todo para poder usarlo desde el notebook.
    return {
        "model": model,
        "best_C": best_C,
        "search_table": search_table,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "confusion_matrix": cm,
    }


if __name__ == "__main__":
    # Esta parte solo corre con: python -m src.baseline
    out = run_baseline(save=True)
    print(f"C elegido en validación: {out['best_C']}")
    print("Búsqueda de C (val):")
    print(out["search_table"].round(4).to_string(index=False))
    print(f"Validación -> {format_metrics(out['val_metrics'])}")
    print(f"Prueba     -> {format_metrics(out['test_metrics'])}")
    print("Matriz de confusión (test) [[VN, FP], [FN, VP]]:")
    print(out["confusion_matrix"])
    print(f"Guardado en {METRICS_DIR / 'baseline.json'}")
