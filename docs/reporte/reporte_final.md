# Detección de Estrés en Publicaciones de Redes Sociales mediante Modelos Transformer (DistilBERT)

**Materia:** Inteligencia Artificial  
**Fecha de entrega:** 30 de noviembre de 2026  
**Integrantes:**
- Alexander Chávez Guzmán
- Alan Xotla
- Andres Priciliano Flores
- Axel Ayala Trejo
- Axel Breña Ruiz

**Recursos del proyecto:**
- **Repositorio en GitHub:** https://github.com/AAAA-proyectos/Proyecto-IA
- **Dataset oficial (Dreaddit en Hugging Face):** https://huggingface.co/datasets/andreagasparini/dreaddit
- **Modelo entrenado (DistilBERT en Google Drive):** https://drive.google.com/drive/folders/1MP9JUC1sMrrj17dBsCSYVJygh9qnc6B7?usp=drive_link

---

## 1. Introducción

El estrés psicológico crónico constituye uno de los problemas de salud pública más frecuentes en la actualidad, con repercusiones directas en el bienestar físico, emocional y productivo de las personas. En la última década, las redes sociales y foros en línea —en particular plataformas basadas en texto como Reddit— se han consolidado como espacios donde millones de usuarios comparten de forma espontánea experiencias cotidianas, crisis personales y estados de angustia. Analizar estas publicaciones mediante técnicas de Procesamiento de Lenguaje Natural (PLN) permite explorar patrones lingüísticos asociados a señales de estrés a gran escala.

Tradicionalmente, la clasificación automática de texto se abordó mediante modelos estadísticos de bolsa de palabras (*bag-of-words*), como **TF-IDF combinado con Regresión Logística**. Aunque estos enfoques son rápidos, interpretables y efectivos cuando existen palabras clave explícitas, presentan una limitación estructural: ignoran el orden de las palabras y el contexto semántico global. En el análisis de publicaciones emocionales, esta carencia resulta crítica: un usuario puede emplear términos asociados al estrés en un contexto resuelto (*"Work was exhausting, but I feel relieved now"*), en tercera persona (*"My friend was in an accident"*) o mediante negaciones (*"I am not anxious anymore"*).

La arquitectura **Transformer** (Vaswani et al., 2017) transformó el procesamiento del lenguaje al reemplazar la recurrencia secuencial por mecanismos de **autoatención** (*self-attention*), capaces de ponderar dinámicamente la relación entre todas las palabras de una oración en paralelo. Modelos preentrenados como **BERT** y su versión destilada **DistilBERT** (Sanh et al., 2019) aprenden representaciones contextuales bidireccionales que, tras un ajuste fino (*fine-tuning*), pueden adaptarse con alta precisión a tareas específicas con conjuntos de datos moderados.

En este proyecto se desarrolla, entrena y evalúa un clasificador binario basado en **DistilBERT** sobre el corpus **Dreaddit** (Turcan & McKeown, 2019), comparándolo bajo un protocolo estrictamente reproducible (`SEED = 42`) frente a un modelo clásico de **TF-IDF + Regresión Logística**. Además de cuantificar la mejora en desempeño, se examinan los mapas de atención con **BertViz**, se analizan los patrones de error del modelo y se construye una interfaz interactiva con **Gradio** para demostrar su funcionamiento en tiempo real.

---

## 2. Objetivos

### 2.1. Objetivo general

Desarrollar un modelo de clasificación de texto basado en la arquitectura Transformer (**DistilBERT**) que detecte señales de estrés en publicaciones de redes sociales (Reddit), y demostrar mediante métricas cuantitativas y mapas de atención que el modelado contextual mejora la detección frente a un método clásico (**TF-IDF + Regresión Logística**).

### 2.2. Objetivos específicos

1. **Establecer un flujo de trabajo reproducible:** Estandarizar la carga y partición estratificada del dataset Dreaddit (`src/data.py`) y un módulo común de evaluación (`src/evaluate.py`) con semilla fija (`SEED = 42`).
2. **Caracterizar el conjunto de datos (EDA):** Analizar el balance de clases, la distribución de longitudes en palabras y tokens de DistilBERT, y la prevalencia de estrés por subreddit para fundamentar las decisiones de preprocesamiento.
3. **Construir un punto de referencia clásico (baseline):** Entrenar y sintonizar un modelo de TF-IDF + Regresión Logística para cuantificar el desempeño alcanzable sin modelado contextual.
4. **Realizar el ajuste fino de DistilBERT:** Configurar, justificar técnicamente y ejecutar el *fine-tuning* de `distilbert-base-uncased` sobre GPU, evaluando su desempeño final sobre el conjunto oficial de prueba.
5. **Interpretar el comportamiento del Transformer:** Visualizar las matrices de autoatención mediante **BertViz**, analizar falsos positivos y falsos negativos, y desplegar una demostración interactiva con **Gradio** incorporando advertencias éticas claras sobre las limitaciones del sistema.

---

## 3. Marco Teórico

La arquitectura **Transformer**, introducida por Vaswani et al. (2017) en *Attention Is All You Need*, constituye la base de los modelos modernos de lenguaje. A continuación se resumen los cuatro pilares conceptuales que explican cómo un Transformer procesa texto y cómo **DistilBERT** aprovecha estos mecanismos para clasificar publicaciones.

### 3.1. Tokenización (WordPiece y tokens especiales)

Las redes neuronales no operan directamente sobre cadenas de caracteres, sino sobre secuencias de identificadores numéricos enteros. El primer paso del *pipeline* es la **tokenización**, que divide el texto crudo en unidades mínimas llamadas **tokens**.

DistilBERT emplea el algoritmo **WordPiece**, un tokenizador por subpalabras con un vocabulario de 30,522 entradas (en su variante `distilbert-base-uncased`, que convierte todo el texto a minúsculas y elimina acentos). Las palabras frecuentes permanecen completas (`"anxiety"`, `"stress"`), mientras que las palabras poco comunes, neologismos o errores tipográficos frecuentes en redes sociales se fragmentan en subpalabras prefijadas con `##` (por ejemplo, `"overwhelmed"` o `"psyochologie"` → subpalabras conocidas). Esto evita el problema de palabras fuera de vocabulario (*out-of-vocabulary*, OOV) que afecta a los modelos clásicos.

Además, el tokenizador inserta tokens especiales de control:
- `[CLS]` (*Classification*): se coloca al inicio de toda secuencia; su representación final en la última capa agrega el significado global del texto y alimenta la capa de clasificación.
- `[SEP]` (*Separator*): marca el final de la secuencia.
- `[PAD]` (*Padding*): rellena secuencias más cortas para formar lotes (*batches*) de longitud uniforme hasta `max_length = 256`.

### 3.2. Embeddings de tokens

Una vez convertido el texto en una secuencia de índices enteros $[t_1, t_2, \dots, t_n]$, cada token se proyecta mediante una matriz de consulta (*lookup table*) hacia un vector denso de números reales de dimensión $d_{\text{model}} = 768$:

$$\mathbf{e}_i = E[t_i] \in \mathbb{R}^{768}$$

A diferencia de las representaciones dispersas como TF-IDF (vectores de 26,476 dimensiones llenos de ceros), los **embeddings** codifican similitud semántica en un espacio continuo: términos con significados o usos cercanos (*"panic"*, *"anxious"*, *"terrified"*) ocupan regiones próximas en el espacio vectorial.

### 3.3. Codificación posicional (Positional Embeddings)

A diferencia de las redes recurrentes (RNN/LSTM) que leen una palabra tras otra, el Transformer procesa **todos los tokens de la secuencia simultáneamente** en paralelo. Sin información adicional, la arquitectura sería invariante al orden de las palabras (confundiendo *"I am not stressed"* con *"stressed am I not"*).

Para inyectar el orden secuencial, el modelo suma a cada embedding de token un **vector de codificación posicional** $\mathbf{p}_i \in \mathbb{R}^{768}$ correspondiente a su posición $i \in \{0, 1, \dots, 511\}$:

$$\mathbf{x}_i^{(0)} = \mathbf{e}_i + \mathbf{p}_i$$

Mientras el Transformer original utiliza funciones sinusoidales fijas, BERT y DistilBERT aprenden los embeddings posicionales durante el preentrenamiento. De este modo, las capas posteriores disponen simultáneamente de la identidad semántica de cada palabra y de su ubicación exacta dentro de la oración.

### 3.4. Mecanismo de Autoatención (Self-Attention) y Atención Multicabezal

El núcleo del Transformer es la **autoatención por producto punto escalado** (*Scaled Dot-Product Attention*). Para cada token, su representación $\mathbf{x}_i$ se transforma linealmente en tres vectores:
- **Query ($Q$):** qué información busca el token actual.
- **Key ($K$):** qué información ofrece cada token de la secuencia para ser consultado.
- **Value ($V$):** el contenido semántico que cada token aporta si recibe atención.

La matriz de salida de atención se calcula en paralelo para toda la secuencia como:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

El producto $QK^\top$ mide la afinidad entre cada par de tokens; la división por $\sqrt{d_k}$ estabiliza los gradientes cuando la dimensión es grande; la función $\text{softmax}$ convierte las afinidades en pesos de probabilidad que suman 1; y la multiplicación por $V$ produce una representación **contextualizada** de cada palabra como combinación ponderada del resto de la oración.

En lugar de ejecutar una sola atención, el Transformer utiliza **Atención Multicabezal (*Multi-Head Attention*)**, proyectando $Q, K, V$ en $h$ subespacios paralelos ($h = 12$ cabezales de dimensión $d_k = 64$ en DistilBERT). Esto permite que distintos cabezales se especialicen simultáneamente en relaciones complementarias: unos atienden a concordancias sintácticas locales, otros a negaciones y conjunciones adversativas (*"but"*, *"however"*), y otros a la carga emocional global proyectada hacia `[CLS]`.

### 3.5. Arquitectura DistilBERT y Transfer Learning

**BERT** (Devlin et al., 2019) apila 12 bloques codificadores (*Encoder*) de Transformer preentrenados de manera bidireccional sobre grandes corpus de texto. **DistilBERT** (Sanh et al., 2019) comprime BERT mediante **destilación de conocimiento** (*knowledge distillation*), entrenando un modelo estudiante más ligero para imitar las distribuciones de salida y representaciones ocultas del modelo maestro:

- Reduce el número de capas codificadoras de 12 a **6** (manteniendo 12 cabezales por capa = **72 cabezales en total** y $d_{\text{model}} = 768$).
- Reduce el total de parámetros en aproximadamente un **40 %** (~66 millones frente a ~110 millones en BERT-base) y acelera la inferencia en ~60 %.
- Conserva cerca del **97 %** de la capacidad de comprensión lingüística de BERT.

Para clasificación de secuencias (`DistilBertForSequenceClassification`), se añade una capa lineal sobre el vector contextual final del token `[CLS]` que genera los *logits* para las clases `0` (no estrés) y `1` (estrés), optimizando la entropía cruzada durante el ajuste fino (*fine-tuning*).

---

## 4. Descripción del Dataset y Análisis Exploratorio (EDA)

### 4.1. Fuente, particiones y calidad de datos

Se utilizó el conjunto de datos **Dreaddit** (Turcan & McKeown, 2019), disponible públicamente en Hugging Face (`andreagasparini/dreaddit`), el cual recopila fragmentos de cinco oraciones extraídos de publicaciones en inglés de 10 subreddits pertenecientes a cinco dominios temáticos: **abuso**, **ansiedad**, **problemas financieros**, **trastorno de estrés postraumático (PTSD)** y **relaciones sociales**. Cada publicación fue etiquetada por anotadores humanos como `1` (estrés) o `0` (no estrés).

Mediante el contrato de datos implementado en `src/data.py` (`load_dreaddit(val_size=0.15, seed=42)`), se conservó intacto el conjunto oficial de prueba (`test`, 715 ejemplos) para evitar cualquier fuga de datos (*data leakage*), y el conjunto oficial de entrenamiento (2,838 ejemplos) se dividió de forma estratificada en entrenamiento (`train`, 85 %) y validación (`val`, 15 %):

| Partición | Ejemplos | % del total | Nulos (`text`/`label`) | Textos vacíos | Duplicados exactos (`text`) | Posts únicos (`post_id`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | 2,412 | 67.89 % | 0 | 0 | 12 | 2,051 |
| `val` | 426 | 11.99 % | 0 | 0 | 1 | 413 |
| `test` | 715 | 20.12 % | 0 | 0 | 0 | 586 |
| **Total** | **3,553** | **100.00 %** | **0** | **0** | **21** | **2,929** |

La verificación de solapamiento confirmó **0 `post_id` compartidos** entre `train`/`val` y el conjunto oficial `test`, asegurando una evaluación independiente y libre de contaminación.

### 4.2. Balance de clases

El corpus presenta un equilibrio natural muy favorable entre ambas clases, preservado con exactitud por la partición estratificada:

| Partición | Total | No estrés (`0`) | % No estrés | Estrés (`1`) | % Estrés | Ratio (`1/0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Entrenamiento (`train`) | 2,412 | 1,147 | 47.55 % | 1,265 | 52.45 % | 1.103 |
| Validación (`val`) | 426 | 203 | 47.65 % | 223 | 52.35 % | 1.099 |
| Prueba oficial (`test`) | 715 | 346 | 48.39 % | 369 | 51.61 % | 1.066 |
| **Total** | **3,553** | **1,696** | **47.73 %** | **1,857** | **52.27 %** | **1.095** |

Al no existir un desbalance severo (~52 % estrés frente a ~48 % no estrés), no se requirieron técnicas de sobremuestreo ni ponderación artificial de clases.

![Balance de clases en train, val y test](../../results/figures/01_balance_clases.png)  
*Figura 1. Distribución de clases en las particiones de entrenamiento, validación y prueba oficial de Dreaddit.*

### 4.3. Longitud de los textos y justificación de `max_length = 256`

Se analizó la longitud de las 3,553 publicaciones tanto en palabras como en tokens reales generados por el tokenizador WordPiece de `distilbert-base-uncased` (incluyendo `[CLS]` y `[SEP]`):

| Métrica | Media | Desv. Est. | Mín | Mediana (P50) | P75 | P90 | P95 | P99 | Máx |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Palabras (Total) | 85.63 | 32.08 | 1 | 80.0 | 101.0 | 126.0 | 143.0 | 187.0 | 310 |
| Tokens DistilBERT (Total) | 107.06 | 37.74 | 5 | 101.0 | 124.0 | 153.8 | 176.0 | 228.5 | 378 |
| Tokens DistilBERT (`train`) | 107.43 | 37.86 | 5 | 101.5 | 125.0 | 155.0 | 175.0 | 229.0 | 378 |
| Tokens DistilBERT (`test`) | 106.51 | 36.15 | 26 | 102.0 | 124.0 | 151.0 | 178.3 | 214.4 | 308 |

Las publicaciones etiquetadas con estrés son ligeramente más extensas (media de 110.57 tokens) que las de no estrés (103.21 tokens). Al evaluar umbrales de truncamiento:
- Con **`max_length = 128`**, se cubriría solo el **77.82 %** del corpus (truncando 788 publicaciones, 22.18 %).
- Con **`max_length = 256`**, se cubre el **99.44 %** del corpus sin pérdida de información (3,533 de 3,553 publicaciones; solo 20 textos sufren truncamiento parcial), manteniendo acotado el costo cuadrático $O(n^2)$ de la autoatención.

![Distribución de longitudes en palabras y tokens](../../results/figures/02_longitud_textos.png)  
*Figura 2. Distribución de longitud de los textos en palabras y tokens de DistilBERT, evidenciando la cobertura del 99.44 % con el umbral `max_length = 256`.*

### 4.4. Distribución y tasa de estrés por subreddit

El análisis por comunidad muestra que los tres subreddits con mayor volumen (`r/ptsd`, `r/relationships` y `r/anxiety`) concentran el **57.83 %** del dataset, mientras que las tasas de estrés varían considerablemente según la temática (desde 35.49 % en `r/assistance` hasta 64.18 % en `r/domesticviolence`):

| Subreddit | Total | % del total | Estrés (`1`) | No estrés (`0`) | % Estrés | Tokens (media) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `r/ptsd` | 711 | 20.01 % | 414 | 297 | 58.23 % | 103.9 |
| `r/relationships` | 694 | 19.53 % | 307 | 387 | 44.24 % | 111.5 |
| `r/anxiety` | 650 | 18.29 % | 416 | 234 | 64.00 % | 107.6 |
| `r/domesticviolence` | 388 | 10.92 % | 249 | 139 | 64.18 % | 105.3 |
| `r/assistance` | 355 | 9.99 % | 126 | 229 | 35.49 % | 102.0 |
| `r/survivorsofabuse` | 315 | 8.87 % | 143 | 172 | 45.40 % | 110.3 |
| `r/homeless` | 220 | 6.19 % | 81 | 139 | 36.82 % | 105.5 |
| `r/almosthomeless` | 99 | 2.79 % | 59 | 40 | 59.60 % | 110.4 |
| `r/stress` | 78 | 2.20 % | 45 | 33 | 57.69 % | 116.5 |
| `r/food_pantry` | 43 | 1.21 % | 17 | 26 | 39.53 % | 96.0 |

Un hallazgo crucial del EDA es que incluso en subreddits altamente sensibles (`r/ptsd`, `r/anxiety`), entre un 36 % y 42 % de las publicaciones corresponden a la clase **no estrés** (por ejemplo, usuarios que comparten consejos, agradecimientos o reflexiones serenas). Esto anticipa que la detección no puede basarse únicamente en vocabulario temático, sino en el contexto discursivo.

![Distribución de posts y tasa de estrés por subreddit](../../results/figures/03_posts_por_subreddit.png)  
*Figura 3. Volumen de publicaciones y tasa de estrés por subreddit en el corpus Dreaddit.*

---

## 5. Metodología del Baseline Clásico (TF-IDF + Regresión Logística)

Para establecer una línea base objetiva que permita cuantificar el aporte real del mecanismo de atención, se implementó un modelo clásico en `src/baseline.py` utilizando exactamente las mismas particiones (`load_dreaddit()`) y la misma función de evaluación (`compute_metrics()` en `src/evaluate.py`).

### 5.1. Representación TF-IDF

La representación **TF-IDF** (*Term Frequency – Inverse Document Frequency*) transforma cada publicación en un vector disperso donde cada dimensión corresponde a un unigrama o bigrama del vocabulario:

$$\text{tf-idf}(t, d) = \text{tf}(t, d) \times \text{idf}(t), \qquad \text{idf}(t) = \ln\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1$$

Cada vector se normaliza con norma $L_2$. La configuración aplicada produjo un vocabulario de **26,476 términos**:

| Parámetro | Valor | Justificación |
| :--- | :---: | :--- |
| `ngram_range` | `(1, 2)` | Unigramas y bigramas para capturar expresiones cortas (*"don know"*, *"thank you"*). |
| `min_df` | `2` | Descarta términos que aparecen en una sola publicación (ruido y errores tipográficos). |
| `max_df` | `0.95` | Excluye términos prácticamente universales sin capacidad discriminativa. |
| `sublinear_tf` | `True` | Aplica $1 + \log(\text{tf})$ para evitar que la repetición excesiva de una palabra domine el vector. |
| `lowercase` / `strip_accents` | `True` / `unicode` | Normaliza mayúsculas y caracteres acentuados. |

### 5.2. Clasificador y selección del hiperparámetro $C$

Sobre los vectores TF-IDF se entrenó una **Regresión Logística** con regularización $L_2$, *solver* `liblinear`, máximo 1,000 iteraciones y `random_state = 42`:

$$P(\text{estrés} \mid \mathbf{x}) = \sigma(\mathbf{w} \cdot \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w} \cdot \mathbf{x} + b)}}$$

El hiperparámetro $C$ (inverso de la fuerza de regularización) se seleccionó entrenando únicamente sobre `train` y maximizando el **F1-score** en `val`:

| $C$ | Accuracy (`val`) | Precisión (`val`) | Recall (`val`) | F1-score (`val`) |
| :---: | :---: | :---: | :---: | :---: |
| 0.01 | 0.5235 | 0.5235 | 1.0000 | 0.6872 |
| 0.1 | 0.7066 | 0.6623 | 0.8969 | 0.7619 |
| **0.5 (elegido)** | **0.7582** | **0.7542** | **0.7982** | **0.7756** |
| 1.0 | 0.7606 | 0.7619 | 0.7892 | 0.7753 |
| 2.0 | 0.7512 | 0.7600 | 0.7668 | 0.7634 |
| 5.0 | 0.7512 | 0.7577 | 0.7713 | 0.7644 |
| 10.0 | 0.7441 | 0.7522 | 0.7623 | 0.7572 |
| 100.0 | 0.7488 | 0.7613 | 0.7578 | 0.7596 |

### 5.3. Resultados e interpretabilidad del baseline

Al evaluar el modelo seleccionado ($C = 0.5$) sobre el conjunto oficial de prueba (`test`, 715 publicaciones), se obtuvieron las métricas almacenadas en `results/metrics/baseline.json`:

- **Accuracy:** `0.7007` (70.07 %)
- **Precisión:** `0.6742` (67.42 %)
- **Recall:** `0.8130` (81.30 %)
- **F1-score:** `0.7371` (73.71 %)

El análisis de los coeficientes lineales muestra que el baseline asocia fuertemente la clase *estrés* con pronombres en primera persona (`me`, `my`, `myself`, `am`), estados internos (`feel`, `anxiety`) y expresiones de impotencia (`don know`, `what to do`), mientras que asocia *no estrés* con pronombres dirigidos a terceros (`you`, `your`, `she`, `we`), fórmulas de cortesía (`thank you`) y enlaces (`url`).

![Palabras clave del baseline](../../results/figures/05_baseline_palabras_clave.png)  
*Figura 4. Términos con mayor magnitud de coeficiente hacia las clases «Estrés» y «No estrés» en la Regresión Logística.*

Sin embargo, el modelo presenta **145 falsos positivos** (frente a 69 falsos negativos): al carecer de noción de orden y contexto, tiende a clasificar como estrés cualquier publicación con vocabulario sensible aunque el autor esté ofreciendo consejos, narrando una situación superada o negando sentir angustia.

---

## 6. Metodología del Transformer (DistilBERT)

### 6.1. Arquitectura base y preprocesamiento

Para la clasificación binaria contextual se utilizó el modelo preentrenado **DistilBERT** (`distilbert-base-uncased`) acoplado a una cabeza de clasificación de secuencias (`DistilBertForSequenceClassification`) configurada para dos clases (`0` = no estresado, `1` = estresado), implementado en `src/train_transformer.py` y ejecutado en `notebooks/03_transformer.ipynb`.

Los textos provenientes de `load_dreaddit()` (2,412 de entrenamiento, 426 de validación y 715 de prueba con `SEED = 42`) fueron procesados con el tokenizador WordPiece de DistilBERT aplicando truncamiento y relleno dinámico (*dynamic padding* vía `DataCollatorWithPadding`) hasta una longitud máxima de **256 tokens**.

### 6.2. Justificación técnica de los parámetros de fine-tuning

El ajuste fino se implementó con la clase `Trainer` de Hugging Face `transformers` sobre una GPU **NVIDIA Tesla T4** en Google Colab. Cada hiperparámetro fue seleccionado bajo criterios técnicos reproducibles:

| Parámetro | Valor configurado | Justificación técnica |
| :--- | :--- | :--- |
| **Modelo base** | `distilbert-base-uncased` | Ofrece representaciones contextuales bidireccionales robustas para texto en inglés con un 40 % menos de parámetros que BERT-base, adecuado para entrenamiento ágil en GPU gratuita. |
| **Tasa de aprendizaje (`learning_rate`)** | `2e-5` | Valor estándar recomendado para el ajuste fino de arquitecturas tipo BERT; permite adaptar los pesos preentrenados al dominio de detección de estrés sin provocar olvido catastrófico (*catastrophic forgetting*). |
| **Épocas (`num_train_epochs`)** | `3` | Número óptimo de pasadas completas sobre los 2,412 ejemplos de entrenamiento para lograr convergencia estable sin sobreajustar (*overfitting*) a expresiones particulares del corpus. |
| **Tamaño de lote (`batch_size`)** | `16` (train y eval) | Equilibra la estabilidad en la estimación del gradiente durante la optimización AdamW con el consumo de memoria VRAM disponible en la GPU Tesla T4. |
| **Longitud máxima (`max_length`)** | `256 tokens` | Respaldada por el EDA: cubre el 99.44 % de las publicaciones de Dreaddit sin truncamiento, preservando el contexto discursivo sin penalizar el costo cuadrático de la autoatención. |
| **Semilla aleatoria (`SEED`)** | `42` | Garantiza la reproducibilidad exacta en la inicialización de la cabeza de clasificación, el ordenamiento de los lotes (`data_seed = 42`) y las particiones del dataset. |
| **Métrica de selección (`metric_for_best_model`)** | `F1-score` (en `val`) | Al finalizar cada época se evalúa sobre `val` y se conserva automáticamente (`load_best_model_at_end=True`) el *checkpoint* con mayor F1, equilibrando precisión y exhaustividad (*recall*). |

### 6.3. Proceso de entrenamiento y resultados obtenidos

El entrenamiento completó **453 pasos** en **2 minutos con 51 segundos**. Se observó una reducción constante de la pérdida de entrenamiento (*Training Loss*), alcanzando el mejor F1-score de validación en la tercera época (`F1 = 0.8364`), punto seleccionado automáticamente como modelo final:

| Época | Training Loss | Validation Loss | Accuracy (`val`) | Precisión (`val`) | Recall (`val`) | F1-score (`val`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.5013 | 0.4098 | 0.8169 | 0.8112 | 0.8475 | 0.8289 |
| 2 | 0.3191 | 0.4644 | 0.8122 | 0.8454 | 0.7848 | 0.8140 |
| **3 (mejor)** | **0.2127** | **0.4850** | **0.8310** | **0.8479** | **0.8251** | **0.8364** |

Al evaluar el modelo seleccionado una sola vez sobre el conjunto oficial de prueba (`test`, 715 publicaciones) mediante `compute_metrics()`, se obtuvieron las métricas almacenadas en `results/metrics/transformer.json`:

- **Accuracy:** `0.8042` (80.42 %)
- **Precisión:** `0.7943` (79.43 %)
- **Recall:** `0.8374` (83.74 %)
- **F1-score:** `0.8153` (81.53 %)

Los pesos entrenados y el tokenizador (~268 MB) se exportaron mediante `save_pretrained()` y se alojaron en Google Drive (enlace documentado en el `README.md`) para su carga directa en BertViz y en la interfaz Gradio.

---

## 7. Resultados Comparativos, Interpretación de Atención y Demo

### 7.1. Tabla comparativa y matrices de confusión

Al comparar ambos modelos sobre el mismo conjunto de prueba independiente (`n = 715`), **DistilBERT supera de forma contundente al baseline en todas las métricas**:

| Modelo | Accuracy | Precisión | Recall | F1-score | Errores totales |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + Regresión Logística (`C = 0.5`) | 0.7007 (70.07 %) | 0.6742 (67.42 %) | 0.8130 (81.30 %) | 0.7371 (73.71 %) | 214 / 715 |
| **DistilBERT fine-tuned (3 épocas, `lr = 2e-5`)** | **0.8042 (80.42 %)** | **0.7943 (79.43 %)** | **0.8374 (83.74 %)** | **0.8153 (81.53 %)** | **140 / 715** |
| **Mejora absoluta (Δ)** | **+10.35 pp** | **+12.01 pp** | **+2.44 pp** | **+7.82 pp** | **−74 errores (−34.6 %)** |

![Comparativa de desempeño Baseline vs DistilBERT](../../results/figures/07_comparativa_modelos.png)  
*Figura 5. Comparación de Accuracy, Precisión, Recall y F1-score entre TF-IDF + Regresión Logística y DistilBERT sobre el conjunto de prueba oficial (n = 715).*

El contraste entre las matrices de confusión revela **dónde ocurre la mayor ganancia**:

- **Baseline (TF-IDF + Regresión Logística):** `VN = 201`, `FP = 145`, `FN = 69`, `VP = 300`.
- **DistilBERT fine-tuned:** `VN = 266`, `FP = 80`, `FN = 60`, `VP = 309`.

Mientras el *recall* mejora moderadamente (+2.44 pp, rescatando 9 casos adicionales de estrés real), la **precisión aumenta +12.01 puntos porcentuales** al reducir los falsos positivos de **145 a 80 (−44.8 %)**. Esto confirma la hipótesis central del proyecto: el contexto bidireccional permite a DistilBERT distinguir publicaciones donde aparecen palabras emocionalmente intensas pero el autor no experimenta estrés real.

![Matriz de confusión Baseline](../../results/figures/04_matriz_confusion_baseline.png)  
*Figura 6. Matriz de confusión del baseline TF-IDF + Regresión Logística en el conjunto de prueba.*

![Matriz de confusión DistilBERT](../../results/figures/06_matriz_confusion_transformer.png)  
*Figura 7. Matriz de confusión de DistilBERT fine-tuned en el conjunto de prueba (VN = 266, FP = 80, FN = 60, VP = 309).*

### 7.2. Análisis de mapas de atención con BertViz

Una ventaja fundamental de DistilBERT frente a modelos opacos o de bolsa de palabras es la posibilidad de inspeccionar las matrices de autoatención de sus 6 capas × 12 cabezales (72 cabezales en total). Mediante **BertViz** (`head_view` y `model_view` en `notebooks/04_atencion_demo.ipynb`), se analizaron tres escenarios representativos:

1. **Caso 1 — Publicación con estrés evidente (Verdadero Positivo):**
   - *Texto:* `"I feel completely overwhelmed by everything right now. My chest feels tight, I am having constant panic attacks and I cannot cope with this workload."`
   - *Hallazgo en atención:* En capas tempranas (Capas 0 y 1), los cabezales capturan dependencias sintácticas locales (asociando el intensificador `"completely"` a `"overwhelmed"`). En capas superiores (Capas 4 y 5), el token de clasificación `[CLS]` concentra pesos de atención elevados sobre los núcleos semánticos de crisis: `"overwhelmed"`, `"panic"`, `"attacks"` y la negación de capacidad `"cannot"`.

2. **Caso 2 — Narrativa neutral sin estrés (Verdadero Negativo):**
   - *Texto:* `"Spent the afternoon reorganizing my bookshelf by color and genre. It took a few hours, but having everything sorted feels great and now I am having some tea."`
   - *Hallazgo en atención:* Los pesos se distribuyen de manera equilibrada a lo largo de la secuencia sin picos de alerta. En las últimas capas, `[CLS]` atiende principalmente a verbos cotidianos neutros (`"spent"`, `"reorganizing"`) y al cierre afectivo positivo (`"great"`, `"tea"`), manteniendo baja la probabilidad de la clase positiva.

3. **Caso 3 — Ambigüedad y contraste sintáctico (Resolución contextual):**
   - *Texto:* `"Work was intense and exhausting this week, but our team solved the bug and now I feel relieved and happy."`
   - *Hallazgo en atención:* Un modelo TF-IDF suele equivocarse ante términos como `"intense"` y `"exhausting"`. En DistilBERT, los cabezales de las capas 3 y 4 conectan bidireccionalmente la cláusula de agotamiento con la conjunción adversativa `"but"` y el desenlace resolutivo (`"solved"`, `"relieved"`, `"happy"`), ponderando correctamente la publicación como libre de estrés sostenido.

### 7.3. Análisis de errores

El examen cualitativo de los **140 errores** de DistilBERT en el conjunto de prueba (80 FP y 60 FN) reveló patrones sistemáticos:

- **Falsos Positivos (80 casos — Real = `0`, Predicción = `1`):**
  1. *Léxico dramático en vivencias de terceros:* Posts donde el autor describe la crisis de un amigo o familiar (*"My friend was in the hospital after a terrible accident, but I am helping her recover"*); tokens como `"hospital"` o `"accident"` elevan la activación hacia estrés aunque el remitente mantenga calma.
  2. *Lenguaje figurativo y jerga de redes sociales:* Hipérboles coloquiales (*"this game is driving me crazy"*, *"I'm dying of laughter"*) que coocurren con vocabulario de queja.

- **Falsos Negativos (60 casos — Real = `1`, Predicción = `0`):**
  1. *Estrés implícito o distanciamiento emocional:* Relatos de situaciones traumáticas descritos con tono formal, factual o monocorde, sin palabras explícitas de pánico.
  2. *Sarcasmo e ironía:* Humor ácido empleado como mecanismo de afrontamiento cuya polaridad real requiere contexto pragmático externo.
  3. *Truncamiento por longitud máxima:* Aunque `max_length = 256` cubre el 99.44 % del corpus, en las escasas publicaciones que superan ese límite el desenlace crítico puede quedar fuera de la ventana de entrada.

### 7.4. Demo interactiva en Gradio (`src/app.py`)

Para facilitar la prueba en vivo del clasificador, se desarrolló una aplicación web con **Gradio** (`src/app.py`) que incorpora:
- **Carga desacoplada (`StressPredictor`):** carga automáticamente los pesos entrenados desde `models/distilbert-dreaddit/` (y notifica con `[WARN]` si aún no han sido descargados).
- **Inferencia probabilística en tiempo real:** aplica normalización *Softmax* sobre los *logits* para mostrar el porcentaje de confianza de *«Estrés»* y *«No estrés»*.
- **Ejemplos predefinidos:** incluye casos representativos de estrés evidente, narrativa neutral y contraste sintáctico.
- **Aviso ético visible:** advierte en la parte superior de la interfaz que la herramienta no realiza diagnósticos clínicos.

---

## 8. Conclusiones, Limitaciones y Referencias

### 8.1. Conclusiones

1. **Superioridad demostrada del modelado contextual:** DistilBERT alcanzó **80.42 % de Accuracy** y **81.53 % de F1-score** en el conjunto oficial de prueba de Dreaddit, superando al baseline TF-IDF + Regresión Logística por **+10.35 pp en Accuracy**, **+12.01 pp en Precisión** y **+7.82 pp en F1-score**, reduciendo los falsos positivos en un 44.8 %.
2. **Explicabilidad respaldada por BertViz:** La inspección de los cabezales de atención evidenció que las capas tempranas modelan dependencias sintácticas locales, mientras que las capas superiores proyectan la semántica afectiva y las conjunciones adversativas hacia `[CLS]`.
3. **Eficiencia y reproducibilidad:** Gracias a la destilación de conocimiento de DistilBERT y a un contrato modular con semilla fija (`SEED = 42`), el ajuste fino se completó en menos de 3 minutos en una GPU T4 gratuita de Google Colab, garantizando trazabilidad completa desde la carga de datos hasta la demostración interactiva.

### 8.2. Limitaciones metodológicas y consideraciones éticas

- **No es una herramienta de diagnóstico clínico:** El sistema detecta únicamente correlaciones lingüísticas superficiales en publicaciones textuales. **Bajo ninguna circunstancia diagnostica estrés clínico, ansiedad ni trastornos psicológicos**, ni debe sustituir la evaluación de profesionales de la salud mental.
- **Sesgo de dominio, idioma y plataforma:** Al entrenarse exclusivamente con publicaciones en inglés de 10 subreddits específicos de Dreaddit, su desempeño puede degradarse en otros idiomas, redes sociales con dinámicas distintas (como X/Twitter o mensajería corta) o contextos socioculturales diferentes.
- **Privacidad y uso responsable:** Cualquier aplicación orientada al análisis de señales emocionales en redes sociales debe operar bajo anonimización estricta y consentimiento informado, evitando usos de vigilancia no autorizada o estigmatización.

### 8.3. Referencias

- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. Proceedings of NAACL-HLT 2019, pp. 4171–4186.
- Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter*. NeurIPS EMC² Workshop (arXiv:1910.01108).
- Turcan, E., & McKeown, K. (2019). *Dreaddit: A Reddit Dataset for Stress Analysis in Social Media*. Proceedings of the Tenth International Workshop on Health Text Mining and Information Analysis (LOUHI 2019), pp. 97–107. Dataset disponible en: https://huggingface.co/datasets/andreagasparini/dreaddit
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. Advances in Neural Information Processing Systems (NeurIPS 2017), 30.
- Vig, J. (2019). *A Multiscale Visualization of Attention in the Transformer Model*. Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics: System Demonstrations, pp. 37–42.
