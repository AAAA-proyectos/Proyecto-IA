"""Módulo de carga y partición reproducible del dataset Dreaddit.

Implementa el contrato de datos compartido del proyecto "Detección de estrés
con Transformers" usando el dataset Dreaddit (Turcan & McKeown, 2019) desde
Hugging Face Datasets (`andreagasparini/dreaddit`).

Reglas del contrato:
    - Mantiene intacto el conjunto oficial de prueba (`test`, 715 ejemplos)
      para prevenir fuga de datos.
    - Divide el conjunto oficial de entrenamiento (`train`, 2,838 ejemplos)
      en `train` y `val` de forma estratificada con semilla fija (`SEED = 42`).
    - Por defecto regresa `(train, val, test)` como `pandas.DataFrame` con
      estrictamente las columnas `["text", "label"]` e índices reiniciados.
"""

from __future__ import annotations  # permite tipos modernos en anotaciones

from typing import Tuple  # tipo para tuplas en firmas

import pandas as pd  # tablas DataFrame
from datasets import load_dataset  # descarga datasets de Hugging Face
from sklearn.model_selection import train_test_split  # divide train/val estratificado

SEED: int = 42  # semilla fija para reproducibilidad
DATASET_ID: str = "andreagasparini/dreaddit"  # nombre oficial en Hugging Face
CONTRACT_COLUMNS: tuple[str, str] = ("text", "label")  # columnas obligatorias del contrato
METADATA_COLUMNS: tuple[str, ...] = (  # columnas extra solo para EDA
    "subreddit",  # comunidad de Reddit
    "post_id",  # id del post original
    "sentence_range",  # rango de oraciones
    "id",  # id del segmento
    "confidence",  # confianza del etiquetado humano
    "sentiment",  # polaridad de sentimiento
    "social_karma",  # karma del post
    "social_upvote_ratio",  # proporcion de votos positivos
    "social_num_comments",  # numero de comentarios
    "social_timestamp",  # fecha/hora del post
)


def _clean_split(df: pd.DataFrame, include_metadata: bool = False) -> pd.DataFrame:  # limpia un split y valida tipos
    """Aplica limpieza mínima indispensable y garantiza los tipos del contrato."""
    missing = [col for col in CONTRACT_COLUMNS if col not in df.columns]  # busca columnas faltantes
    if missing:  # si falta text o label
        raise ValueError(f"Faltan columnas obligatorias en el dataset: {missing}")  # detiene con error

    selected_cols = list(CONTRACT_COLUMNS)  # inicia con text y label
    if include_metadata:  # si se pidieron metadatos para EDA
        extra_cols = [col for col in METADATA_COLUMNS if col in df.columns]  # toma metadatos existentes
        selected_cols.extend(extra_cols)  # los agrega a la seleccion

    cleaned = df.loc[:, selected_cols].copy()  # copia solo columnas elegidas

    cleaned = cleaned.dropna(subset=["text", "label"])  # quita filas con texto o etiqueta nulos

    cleaned["text"] = cleaned["text"].astype(str)  # fuerza columna text a string
    cleaned = cleaned[cleaned["text"].str.strip().ne("")]  # quita textos vacios o solo espacios

    cleaned["label"] = cleaned["label"].astype(int)  # fuerza etiqueta a entero (0 o 1)
    invalid_labels = set(cleaned["label"].unique()) - {0, 1}  # revisa si hay etiquetas raras
    if invalid_labels:  # si hay valores distintos de 0 y 1
        raise ValueError(  # lanza error de validacion
            f"Se encontraron etiquetas fuera del rango binario {{0, 1}}: {invalid_labels}"
        )

    return cleaned.reset_index(drop=True)  # reinicia indices 0..N-1 y regresa


def load_dreaddit(  # funcion principal del contrato de datos
    val_size: float = 0.15,  # 15% del train oficial va a validacion
    seed: int = SEED,  # semilla fija 42 por defecto
    include_metadata: bool = False,  # False devuelve solo text y label
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Carga Dreaddit y genera los splits estratificados `train`, `val` y `test`."""
    if not (0.0 < val_size < 1.0):  # valida que val_size sea porcentaje valido
        raise ValueError(f"`val_size` debe estar entre 0 y 1 (recibido: {val_size}).")  # error si es invalido

    raw_dataset = load_dataset(DATASET_ID)  # descarga Dreaddit desde Hugging Face

    train_full_df = _clean_split(  # limpia el split oficial de train (2,838)
        raw_dataset["train"].to_pandas(),  # convierte a DataFrame
        include_metadata=include_metadata,  # incluye o no metadatos
    )
    test_df = _clean_split(  # limpia el split oficial de test (715, intacto)
        raw_dataset["test"].to_pandas(),  # convierte a DataFrame
        include_metadata=include_metadata,  # incluye o no metadatos
    )

    train_df, val_df = train_test_split(  # divide train oficial en train (2,412) y val (426)
        train_full_df,  # datos a dividir
        test_size=val_size,  # proporcion para val (0.15)
        random_state=seed,  # semilla fija para repetir split
        stratify=train_full_df["label"],  # mantiene misma proporcion de clases 0/1
    )

    train_df = train_df.reset_index(drop=True)  # reinicia indice de train
    val_df = val_df.reset_index(drop=True)  # reinicia indice de val
    test_df = test_df.reset_index(drop=True)  # reinicia indice de test

    return train_df, val_df, test_df  # regresa los 3 DataFrames listos


def _verify_contract(  # prueba automatica del contrato de datos
    train: pd.DataFrame,  # split de entrenamiento
    val: pd.DataFrame,  # split de validacion
    test: pd.DataFrame,  # split de prueba
) -> None:
    """Verifica que los tres splits cumplan estrictamente el contrato por defecto."""
    expected_columns = list(CONTRACT_COLUMNS)  # ["text", "label"]
    for name, split_df in (("train", train), ("val", val), ("test", test)):  # revisa cada split
        assert list(split_df.columns) == expected_columns, (  # valida columnas exactas
            f"Columnas inválidas en {name}: {list(split_df.columns)}"
        )
        assert list(split_df.index) == list(range(len(split_df))), (  # valida indices 0..N-1
            f"El índice de {name} no fue reiniciado correctamente."
        )
        assert split_df["text"].isna().sum() == 0, f"Existen textos nulos en {name}."  # cero nulos
        assert split_df["text"].str.strip().eq("").sum() == 0, (  # cero vacios
            f"Existen textos vacíos en {name}."
        )
        assert all(isinstance(val_text, str) for val_text in split_df["text"]), (  # todos str
            f"No todos los elementos de `text` en {name} son `str`."
        )
        assert pd.api.types.is_integer_dtype(split_df["label"]), (  # etiquetas enteras
            f"La columna `label` en {name} no es entera: {split_df['label'].dtype}"
        )
        assert set(split_df["label"].unique()) == {0, 1}, (  # solo 0 y 1
            f"Etiquetas inesperadas en {name}: {set(split_df['label'].unique())}"
        )

    assert len(train) + len(val) == 2838, (  # comprueba total oficial train+val
        f"Se esperaban 2,838 ejemplos en train+val, se obtuvieron {len(train) + len(val)}."
    )
    assert len(test) == 715, (  # comprueba total oficial test
        f"Se esperaban 715 ejemplos en test, se obtuvieron {len(test)}."
    )


if __name__ == "__main__":  # corre si ejecutas: python -m src.data
    train_df, val_df, test_df = load_dreaddit(  # carga los 3 splits
        val_size=0.15,  # 15% validacion
        seed=SEED,  # semilla 42
        include_metadata=False,  # modo contrato estricto
    )
    _verify_contract(train_df, val_df, test_df)  # ejecuta validaciones

    print(f"Dataset verificado: {DATASET_ID} (SEED={SEED})")  # imprime confirmacion
    print("-" * 60)  # separador visual
    for split_name, split_df in (  # recorre splits para resumen
        ("train", train_df),  # entrenamiento
        ("val", val_df),  # validacion
        ("test", test_df),  # prueba
    ):
        counts = split_df["label"].value_counts().sort_index().to_dict()  # cuenta 0s y 1s
        stress_pct = split_df["label"].mean() * 100  # porcentaje de clase 1 (estres)
        print(  # imprime resumen por split
            f"{split_name:>5}: {len(split_df):>4} ejemplos | "
            f"columnas={list(split_df.columns)} | "
            f"clases={counts} | estrés={stress_pct:.2f}%"
        )
    print("-" * 60)  # separador visual
    print("Contrato verificado correctamente (columnas, tipos, etiquetas e índices).")  # fin OK
