# Detección de estrés en redes sociales con Transformers (DistilBERT)

Proyecto final de **Inteligencia Artificial** orientado al desarrollo, evaluación e interpretación de un modelo basado en la arquitectura **Transformer** (`distilbert-base-uncased`) para detectar señales de estrés en publicaciones de Reddit, comparado frente a un modelo clásico de procesamiento de lenguaje natural (**TF-IDF + Regresión Logística**).

**Objetivo general:** Desarrollar un clasificador de texto basado en Transformers que detecte estrés en publicaciones de redes sociales y demostrar, mediante métricas cuantitativas y mapas de atención, que el modelado contextual supera a un enfoque clásico de bolsa de palabras.

---

## Integrantes

- Alexander Chávez Guzmán
- Alan Gerardo Xotla
- Andres Priciliano Flores
- Axel Ayala Trejo
- Axel Breña Ruiz

---

## Dataset y cita

Se utiliza el conjunto de datos **Dreaddit** alojado en Hugging Face:

- **Enlace al dataset:** [andreagasparini/dreaddit (Hugging Face)](https://huggingface.co/datasets/andreagasparini/dreaddit)
- **Contenido:** 3,553 fragmentos de publicaciones en inglés provenientes de 10 subreddits distribuidos en 5 dominios (abuso, ansiedad, financiero, PTSD y relaciones sociales), divididos en 2,838 ejemplos oficiales de entrenamiento (particionados estratificadamente en 2,412 de entrenamiento y 426 de validación con `SEED = 42`) y 715 ejemplos oficiales de prueba (`test`).
- **Etiquetas:** `1` = estrés, `0` = no estrés.
- **Cita oficial:**
  > Turcan, E., & McKeown, K. (2019). *Dreaddit: A Reddit Dataset for Stress Analysis in Social Media*. In Proceedings of the Tenth International Workshop on Health Text Mining and Information Analysis (LOUHI 2019), pp. 97–107. Association for Computational Linguistics.

---

## Estructura del repositorio

```text
Proyecto-IA/
├── README.md                                  # Guía de instalación, uso y resultados
├── requirements.txt                           # Dependencias de Python
├── .gitignore                                 # Ignora datos crudos, modelos y checkpoints
├── src/
│   ├── __init__.py
│   ├── data.py                                # Carga y partición reproducible de Dreaddit
│   ├── evaluate.py                            # Métricas compartidas y matriz de confusión
│   ├── baseline.py                            # Baseline clásico: TF-IDF + Regresión Logística
│   ├── train_transformer.py                   # Fine-tuning de DistilBERT con HF Trainer
│   └── app.py                                 # Interfaz web interactiva con Gradio
├── notebooks/
│   ├── 01_eda.ipynb                           # Análisis exploratorio de datos (EDA)
│   ├── 02_baseline.ipynb                      # Entrenamiento y análisis del baseline
│   ├── 03_transformer.ipynb                   # Fine-tuning de DistilBERT en Google Colab
│   └── 04_atencion_demo.ipynb                 # Mapas de atención (BertViz), errores y demo
├── results/
│   ├── figures/                               # Gráficas de EDA, matrices y comparativa
│   └── metrics/
│       ├── baseline.json                      # Métricas oficiales del baseline en test
│       ├── baseline_detalles.json             # Búsqueda de C y matriz de confusión
│       └── transformer.json                   # Métricas oficiales de DistilBERT en test
└── docs/
    └── reporte/
        ├── reporte_final.md                   # Reporte final integrado (Markdown)
        ├── reporte_final.pdf                  # Reporte final exportado a PDF
        ├── seccion_baseline_persona3.docx     # Contribución original: Baseline
        └── seccion_interpretacion_demo_persona5.md # Contribución original: Atención y demo
```

---

## Contrato de funciones y reproducibilidad

Todo el código reutilizable reside en `src/` y utiliza una semilla global fija (`SEED = 42`):

- `src.data.load_dreaddit(val_size=0.15, seed=42)` devuelve `(train, val, test)` como `pandas.DataFrame` con las columnas `["text", "label"]`, preservando intacto el conjunto oficial `test` (715 ejemplos).
- `src.evaluate.compute_metrics(y_true, y_pred)` devuelve `{"accuracy", "precision", "recall", "f1"}` tomando `1` (estrés) como clase positiva.
- Las métricas oficiales en `test` se guardan en `results/metrics/baseline.json` y `results/metrics/transformer.json`.

---

## Modelo entrenado

Los pesos del modelo `DistilBERT` ajustado sobre Dreaddit (~268 MB) no se suben a GitHub debido al límite de tamaño de archivos. Están disponibles en Google Drive:

- **Enlace de descarga:** [DistilBERT Dreaddit — Google Drive](https://drive.google.com/drive/folders/1MP9JUC1sMrrj17dBsCSYVJygh9qnc6B7?usp=drive_link)

Para usar el modelo localmente en la demo de Gradio o en el notebook de BertViz, descarga la carpeta completa y colócala en:

```text
models/distilbert-dreaddit/
```

---

## Instalación y ejecución desde cero

### 1. Entorno local

Requiere **Python 3.10+** (se recomienda GPU NVIDIA con CUDA para el entrenamiento de DistilBERT; el EDA, baseline y demo funcionan también en CPU).

```bash
git clone https://github.com/AAAA-proyectos/Proyecto-IA.git
cd Proyecto-IA

python -m venv .venv
# En Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# En Linux / macOS:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Ejecución por módulos (desde la raíz del repositorio)

1. **Verificar carga y contrato del dataset:**
   ```bash
   python -m src.data
   ```
2. **Verificar módulo de métricas:**
   ```bash
   python -m src.evaluate
   ```
3. **Entrenar y evaluar el baseline (TF-IDF + Regresión Logística):**
   ```bash
   python -m src.baseline
   ```
   Genera `results/metrics/baseline.json`, `results/metrics/baseline_detalles.json` y las gráficas `04_matriz_confusion_baseline.png` y `05_baseline_palabras_clave.png`.
4. **Entrenar y evaluar DistilBERT (recomendado en GPU / Google Colab):**
   ```bash
   python -m src.train_transformer
   ```
   Exporta el modelo en `models/distilbert-dreaddit/` y guarda `results/metrics/transformer.json`.
5. **Ejecutar la demo interactiva en Gradio:**
   ```bash
   python -m src.app
   ```
   Abrir `http://localhost:7860` en el navegador (asegúrate de tener los pesos entrenados en `models/distilbert-dreaddit/`).

### 3. Ejecución en Google Colab

Los notebooks en `notebooks/` están preparados para ejecutarse en orden (`01_eda.ipynb` → `02_baseline.ipynb` → `03_transformer.ipynb` → `04_atencion_demo.ipynb`). Para `03_transformer.ipynb` y `04_atencion_demo.ipynb`, selecciona **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU T4**.

---

## Resumen de resultados (conjunto de prueba, `n = 715`)

| Modelo | Accuracy | Precisión | Recall | F1-score |
| :--- | :---: | :---: | :---: | :---: |
| TF-IDF + Regresión Logística (`C = 0.5`) | 0.7007 (70.07 %) | 0.6742 (67.42 %) | 0.8130 (81.30 %) | 0.7371 (73.71 %) |
| **DistilBERT fine-tuned (3 épocas, `lr = 2e-5`)** | **0.8042 (80.42 %)** | **0.7943 (79.43 %)** | **0.8374 (83.74 %)** | **0.8153 (81.53 %)** |
| **Mejora absoluta (Δ)** | **+10.35 pp** | **+12.01 pp** | **+2.44 pp** | **+7.82 pp** |

DistilBERT reduce los errores totales en el conjunto de prueba de 214 (145 FP, 69 FN) a 140 (80 FP, 60 FN), disminuyendo en un 44.8 % los falsos positivos gracias a su mecanismo de autoatención bidireccional.

---

## Limitaciones y aviso ético

Este proyecto tiene fines estrictamente académicos y de investigación. **El modelo NO diagnostica estrés clínico ni trastornos psicológicos**; únicamente identifica patrones lingüísticos asociados a señales de estrés en publicaciones en inglés de Reddit. Bajo ninguna circunstancia debe utilizarse como sustituto de una evaluación profesional de salud mental.
