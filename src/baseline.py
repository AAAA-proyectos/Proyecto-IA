"""Modelo baseline clásico: TF-IDF + Regresión Logística (Persona 3).

Sirve como punto de comparación para el Transformer (DistilBERT). Usa
exactamente los mismos splits que el resto del equipo (`src/data.py`) y las
mismas métricas (`src/evaluate.py`).
"""

from __future__ import annotations  # permite tipos modernos en anotaciones

import json  # guardar detalles del baseline en JSON
from pathlib import Path  # manejo de rutas
from typing import Dict, Iterable, Optional, Tuple  # tipos de datos

import matplotlib.pyplot as plt  # graficar palabras clave
import numpy as np  # arreglos y ordenamiento
import pandas as pd  # DataFrames de resultados
from sklearn.feature_extraction.text import TfidfVectorizer  # convierte texto a vectores TF-IDF
from sklearn.linear_model import LogisticRegression  # clasificador lineal binario
from sklearn.pipeline import Pipeline  # encadena TF-IDF + Regresion Logistica

from src.data import SEED, load_dreaddit  # carga de datos compartida y semilla 42
from src.evaluate import (  # utilidades compartidas de evaluacion
    FIGURES_DIR,  # carpeta results/figures
    METRICS_DIR,  # carpeta results/metrics
    compute_metrics,  # funcion oficial de metricas
    format_metrics,  # imprime metricas en consola
    get_confusion_matrix,  # matriz de confusion 2x2
    plot_confusion_matrix,  # grafica matriz de confusion
    save_metrics,  # guarda JSON oficial
)

C_GRID: Tuple[float, ...] = (0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0)  # valores de C a probar en val

TFIDF_PARAMS: Dict[str, object] = {  # configuracion del vectorizador TF-IDF
    "lowercase": True,  # pasa todo a minusculas
    "strip_accents": "unicode",  # quita acentos
    "ngram_range": (1, 2),  # unigramas y bigramas ("not happy", "panic attack")
    "min_df": 2,  # ignora palabras que salen solo en 1 post (ruido)
    "max_df": 0.95,  # ignora palabras que salen en casi todos los posts
    "sublinear_tf": True,  # usa 1 + log(tf) para suavizar repeticiones
}


def build_pipeline(C: float = 1.0, seed: int = SEED) -> Pipeline:  # crea pipeline sin entrenar
    """Crea el pipeline TF-IDF + Regresión Logística sin entrenar."""
    return Pipeline(  # encadena vectorizacion + clasificador
        steps=[
            ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),  # paso 1: texto a vector TF-IDF
            (
                "clf",  # paso 2: clasificador lineal
                LogisticRegression(
                    C=C,  # inverso de regularizacion L2
                    solver="liblinear",  # optimizador rapido para texto disperso
                    max_iter=1000,  # maximo de iteraciones para converger
                    random_state=seed,  # semilla fija 42
                ),
            ),
        ]
    )


def select_C(  # busca el mejor C usando solo val
    train: pd.DataFrame,  # datos de entrenamiento
    val: pd.DataFrame,  # datos de validacion
    c_grid: Iterable[float] = C_GRID,  # rejilla de valores C
    seed: int = SEED,  # semilla fija
) -> Tuple[float, pd.DataFrame]:
    """Elige `C` entrenando en `train` y midiendo F1 en `val`."""
    rows = []  # lista para guardar metricas de cada C
    for C in c_grid:  # prueba cada valor de C
        model = build_pipeline(C=C, seed=seed).fit(train["text"], train["label"])  # entrena en train
        metrics = compute_metrics(val["label"], model.predict(val["text"]))  # evalua en val
        rows.append({"C": C, **metrics})  # guarda fila de resultados

    table = pd.DataFrame(rows)  # convierte a tabla
    best_C = float(table.sort_values(["f1", "C"], ascending=[False, True]).iloc[0]["C"])  # mayor F1 (empate: menor C)
    return best_C, table  # regresa mejor C (0.5) y tabla completa


def train_baseline(  # selecciona C y entrena modelo final
    train: pd.DataFrame,  # datos de entrenamiento
    val: pd.DataFrame,  # datos de validacion
    c_grid: Iterable[float] = C_GRID,  # rejilla de C
    seed: int = SEED,  # semilla fija
) -> Tuple[Pipeline, float, pd.DataFrame]:
    """Selecciona `C` en validación y entrena el modelo final en `train`."""
    best_C, search_table = select_C(train, val, c_grid=c_grid, seed=seed)  # encuentra mejor C
    model = build_pipeline(C=best_C, seed=seed).fit(train["text"], train["label"])  # entrena con mejor C
    return model, best_C, search_table  # regresa modelo entrenado, C y tabla


def top_features(model: Pipeline, n: int = 15) -> pd.DataFrame:  # extrae palabras con mayor peso
    """Términos con mayor peso hacia "estrés" (+) y hacia "no estrés" (−)."""
    vocab = np.asarray(model.named_steps["tfidf"].get_feature_names_out())  # lista de 26,476 terminos
    coefs = model.named_steps["clf"].coef_.ravel()  # peso de cada termino en la regresion
    order = np.argsort(coefs)  # indices ordenados de menor a mayor peso
    stress = pd.DataFrame({"termino": vocab[order[::-1][:n]], "peso": coefs[order[::-1][:n]]})  # top + estres
    stress["clase"] = "Estrés"  # etiqueta clase estres
    no_stress = pd.DataFrame({"termino": vocab[order[:n]], "peso": coefs[order[:n]]})  # top - no estres
    no_stress["clase"] = "No estrés"  # etiqueta clase no estres
    return pd.concat([stress, no_stress], ignore_index=True)  # une ambas tablas


def plot_top_features(  # grafica barras de palabras clave
    model: Pipeline,  # modelo entrenado
    n: int = 15,  # cuantas palabras por clase
    save_path: Optional[Path] = None,  # ruta para guardar PNG
) -> plt.Figure:
    """Gráfica de barras con los términos más indicativos de cada clase."""
    feats = top_features(model, n=n)  # obtiene top terminos
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))  # crea 2 graficas lado a lado
    for ax, clase, color in zip(axes, ("Estrés", "No estrés"), ("#E4572E", "#2E86AB")):  # recorre cada clase
        sub = feats[feats["clase"] == clase].iloc[::-1]  # ordena para barra horizontal
        ax.barh(sub["termino"], sub["peso"].abs(), color=color)  # dibuja barras horizontales
        ax.set_title(f"Términos que indican «{clase}»")  # titulo del panel
        ax.set_xlabel("|coeficiente| de la Regresión Logística")  # etiqueta eje X
    fig.suptitle("Baseline TF-IDF + Regresión Logística: palabras clave", fontsize=14)  # titulo general
    fig.tight_layout()  # ajusta espacios
    if save_path is not None:  # si se indico ruta
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)  # crea carpeta si falta
        fig.savefig(save_path, dpi=200, bbox_inches="tight")  # guarda PNG
    return fig  # regresa figura


def run_baseline(save: bool = True, seed: int = SEED) -> Dict[str, object]:  # ejecuta todo el flujo del baseline
    """Ejecuta todo el flujo del baseline y (opcionalmente) guarda resultados."""
    train, val, test = load_dreaddit(seed=seed)  # carga los 3 splits oficiales
    model, best_C, search_table = train_baseline(train, val, seed=seed)  # busca C y entrena

    val_metrics = compute_metrics(val["label"], model.predict(val["text"]))  # metricas en val
    test_pred = model.predict(test["text"])  # predicciones en test (una sola vez)
    test_metrics = compute_metrics(test["label"], test_pred)  # metricas oficiales en test
    cm = get_confusion_matrix(test["label"], test_pred)  # matriz de confusion en test

    if save:  # si debe guardar archivos de salida
        save_metrics(test_metrics, METRICS_DIR / "baseline.json")  # guarda results/metrics/baseline.json
        details = {  # diccionario con toda la trazabilidad
            "modelo": "TF-IDF + Regresión Logística",  # nombre del modelo
            "seed": seed,  # semilla 42
            "tamanos": {"train": len(train), "val": len(val), "test": len(test)},  # conteos de splits
            "tfidf": {k: list(v) if isinstance(v, tuple) else v for k, v in TFIDF_PARAMS.items()},  # params TF-IDF
            "vocabulario": int(len(model.named_steps["tfidf"].vocabulary_)),  # tamano del vocabulario
            "regresion_logistica": {"C": best_C, "penalty": "l2", "solver": "liblinear"},  # params RL
            "busqueda_C_en_val": search_table.round(4).to_dict(orient="records"),  # tabla de busqueda de C
            "metricas_val": {k: round(v, 4) for k, v in val_metrics.items()},  # metricas en val
            "metricas_test": {k: round(v, 4) for k, v in test_metrics.items()},  # metricas en test
            "matriz_confusion_test": {  # matriz 2x2 en test
                "orden": "[[VN, FP], [FN, VP]] (filas = real, columnas = predicción)",  # formato de celdas
                "valores": cm.tolist(),  # valores enteros
            },
        }
        (METRICS_DIR / "baseline_detalles.json").write_text(  # guarda detalles en JSON
            json.dumps(details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        ax = plot_confusion_matrix(  # grafica y guarda matriz de confusion
            test["label"],  # reales
            test_pred,  # predichas
            title="Baseline TF-IDF + RL (test)",  # titulo
            save_path=FIGURES_DIR / "04_matriz_confusion_baseline.png",  # ruta destino
        )
        plt.close(ax.figure)  # libera memoria de figura
        plt.close(plot_top_features(model, save_path=FIGURES_DIR / "05_baseline_palabras_clave.png"))  # guarda palabras clave

    return {  # regresa resumen completo
        "model": model,  # pipeline entrenado
        "best_C": best_C,  # C ganador (0.5)
        "search_table": search_table,  # tabla de C en val
        "val_metrics": val_metrics,  # metricas val
        "test_metrics": test_metrics,  # metricas test
        "confusion_matrix": cm,  # matriz 2x2
    }


if __name__ == "__main__":  # corre si ejecutas: python -m src.baseline
    out = run_baseline(save=True)  # entrena y guarda todo
    print(f"C elegido en validación: {out['best_C']}")  # muestra C ganador
    print("Búsqueda de C (val):")  # encabezado tabla
    print(out["search_table"].round(4).to_string(index=False))  # imprime tabla de busqueda
    print(f"Validación -> {format_metrics(out['val_metrics'])}")  # imprime metricas val
    print(f"Prueba     -> {format_metrics(out['test_metrics'])}")  # imprime metricas test
    print("Matriz de confusión (test) [[VN, FP], [FN, VP]]:")  # encabezado matriz
    print(out["confusion_matrix"])  # imprime matriz
    print(f"Guardado en {METRICS_DIR / 'baseline.json'}")  # confirma archivo guardado
