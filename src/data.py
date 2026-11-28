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

from __future__ import annotations

from typing import Tuple

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

SEED: int = 42
DATASET_ID: str = "andreagasparini/dreaddit"
CONTRACT_COLUMNS: tuple[str, str] = ("text", "label")
METADATA_COLUMNS: tuple[str, ...] = (
    "subreddit",
    "post_id",
    "sentence_range",
    "id",
    "confidence",
    "sentiment",
    "social_karma",
    "social_upvote_ratio",
    "social_num_comments",
    "social_timestamp",
)


def _clean_split(df: pd.DataFrame, include_metadata: bool = False) -> pd.DataFrame:
    """Aplica limpieza mínima indispensable y garantiza los tipos del contrato.

    Elimina filas con texto nulo/vacío o etiqueta nula, fuerza `text` a `str`
    y `label` a `int` binario (`0` = no estrés, `1` = estrés), y selecciona las
    columnas correspondientes según `include_metadata`.

    Args:
        df: DataFrame crudo proveniente de un split de Dreaddit.
        include_metadata: Si es `True`, conserva `subreddit` y metadatos útiles
            adicionales para análisis exploratorio.

    Returns:
        DataFrame limpio y con índice reiniciado.

    Raises:
        ValueError: Si faltan columnas obligatorias o existen etiquetas fuera
            de `{0, 1}`.
    """
    missing = [col for col in CONTRACT_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas obligatorias en el dataset: {missing}")

    selected_cols = list(CONTRACT_COLUMNS)
    if include_metadata:
        extra_cols = [col for col in METADATA_COLUMNS if col in df.columns]
        selected_cols.extend(extra_cols)

    cleaned = df.loc[:, selected_cols].copy()

    # Eliminar filas con texto o etiqueta nulos
    cleaned = cleaned.dropna(subset=["text", "label"])

    # Asegurar tipo string y descartar textos vacíos o solo espacios
    cleaned["text"] = cleaned["text"].astype(str)
    cleaned = cleaned[cleaned["text"].str.strip().ne("")]

    # Asegurar etiquetas enteras binarias (0 = no estrés, 1 = estrés)
    cleaned["label"] = cleaned["label"].astype(int)
    invalid_labels = set(cleaned["label"].unique()) - {0, 1}
    if invalid_labels:
        raise ValueError(
            f"Se encontraron etiquetas fuera del rango binario {{0, 1}}: {invalid_labels}"
        )

    return cleaned.reset_index(drop=True)


def load_dreaddit(
    val_size: float = 0.15,
    seed: int = SEED,
    include_metadata: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Carga Dreaddit y genera los splits estratificados `train`, `val` y `test`.

    Descarga el dataset oficial de Dreaddit (`andreagasparini/dreaddit`, 2,838
    ejemplos de entrenamiento y 715 de prueba), conserva intacto el split
    oficial de `test` y realiza una partición estratificada del split oficial
    de `train` en entrenamiento (`train`) y validación (`val`).

    Args:
        val_size: Proporción del conjunto oficial de entrenamiento reservada
            para validación. Debe estar en el intervalo abierto `(0, 1)`.
            Por defecto `0.15`.
        seed: Semilla aleatoria para reproducibilidad de la partición
            estratificada. Por defecto `SEED = 42`.
        include_metadata: Si es `False` (por defecto), cada DataFrame contiene
            estrictamente las columnas `["text", "label"]`. Si es `True`,
            conserva además `subreddit` y metadatos útiles para EDA.

    Returns:
        Tupla `(train, val, test)` con tres `pandas.DataFrame` con índices
        reiniciados (`0..N-1`), listos para usarse con `scikit-learn` o
        `datasets.Dataset.from_pandas()`.

    Raises:
        ValueError: Si `val_size` no está en `(0, 1)` o si los datos no cumplen
            con el esquema esperado.
    """
    if not (0.0 < val_size < 1.0):
        raise ValueError(f"`val_size` debe estar entre 0 y 1 (recibido: {val_size}).")

    raw_dataset = load_dataset(DATASET_ID)

    train_full_df = _clean_split(
        raw_dataset["train"].to_pandas(),
        include_metadata=include_metadata,
    )
    test_df = _clean_split(
        raw_dataset["test"].to_pandas(),
        include_metadata=include_metadata,
    )

    train_df, val_df = train_test_split(
        train_full_df,
        test_size=val_size,
        random_state=seed,
        stratify=train_full_df["label"],
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    return train_df, val_df, test_df


def _verify_contract(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
) -> None:
    """Verifica que los tres splits cumplan estrictamente el contrato por defecto."""
    expected_columns = list(CONTRACT_COLUMNS)
    for name, split_df in (("train", train), ("val", val), ("test", test)):
        assert list(split_df.columns) == expected_columns, (
            f"Columnas inválidas en {name}: {list(split_df.columns)}"
        )
        assert list(split_df.index) == list(range(len(split_df))), (
            f"El índice de {name} no fue reiniciado correctamente."
        )
        assert split_df["text"].isna().sum() == 0, f"Existen textos nulos en {name}."
        assert split_df["text"].str.strip().eq("").sum() == 0, (
            f"Existen textos vacíos en {name}."
        )
        assert all(isinstance(val_text, str) for val_text in split_df["text"]), (
            f"No todos los elementos de `text` en {name} son `str`."
        )
        assert pd.api.types.is_integer_dtype(split_df["label"]), (
            f"La columna `label` en {name} no es entera: {split_df['label'].dtype}"
        )
        assert set(split_df["label"].unique()) == {0, 1}, (
            f"Etiquetas inesperadas en {name}: {set(split_df['label'].unique())}"
        )

    assert len(train) + len(val) == 2838, (
        f"Se esperaban 2,838 ejemplos en train+val, se obtuvieron {len(train) + len(val)}."
    )
    assert len(test) == 715, (
        f"Se esperaban 715 ejemplos en test, se obtuvieron {len(test)}."
    )


if __name__ == "__main__":
    train_df, val_df, test_df = load_dreaddit(
        val_size=0.15,
        seed=SEED,
        include_metadata=False,
    )
    _verify_contract(train_df, val_df, test_df)

    print(f"Dataset verificado: {DATASET_ID} (SEED={SEED})")
    print("-" * 60)
    for split_name, split_df in (
        ("train", train_df),
        ("val", val_df),
        ("test", test_df),
    ):
        counts = split_df["label"].value_counts().sort_index().to_dict()
        stress_pct = split_df["label"].mean() * 100
        print(
            f"{split_name:>5}: {len(split_df):>4} ejemplos | "
            f"columnas={list(split_df.columns)} | "
            f"clases={counts} | estrés={stress_pct:.2f}%"
        )
    print("-" * 60)
    print("Contrato verificado correctamente (columnas, tipos, etiquetas e índices).")
