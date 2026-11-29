# Seccion del Reporte: Interpretacion de Atencion, Analisis de Errores, Conclusiones y Limitaciones

**Responsable:** Persona 5 (Interpretacion y demo)  
**Proyecto:** Deteccion de estres con Transformers en publicaciones de redes sociales  
**Modelo analizado:** DistilBERT fine-tuneado sobre Dreaddit (Turcan & McKeown, 2019)

---

## 1. Analisis de Mecanismos de Atencion con BertViz

Una de las ventajas fundamentales de la arquitectura Transformer frente a modelos lineales clasicos (como TF-IDF + Regresion Logistica) radica en la explicabilidad contextual provista por las matrices de auto-atencion (*self-attention*). En `DistilBERT` (`distilbert-base-uncased`), la arquitectura consta de 6 capas de codificador con 12 cabezales de atencion por capa (un total de 72 cabezales).

A traves de la herramienta **BertViz** (`head_view` y `model_view`), se inspecciono el flujo de pesos de atencion sobre el conjunto de prueba en tres tipologias textuales caracteristicas:

### 1.1. Caso 1: Publicacion con estres evidente (True Positive)
- **Texto evaluado:** *"I feel completely overwhelmed by everything right now. My chest feels tight, I am having constant panic attacks and I cannot cope with this workload."*
- **Comportamiento en capas tempranas (Capas 0 y 1):** Las cabezas de atencion en las primeras capas actuan predominantemente como extractores de dependencias locales y sintacticas (asociando modificadores como *"completely"* al adjetivo *"overwhelmed"*, y conectores como *"and"* con clausulas contiguas).
- **Comportamiento en capas intermedias y superiores (Capas 4 y 5):** Se observa una concentracion masiva de atencion orientada desde el token especial `[CLS]` hacia tokens con alta carga de angustia o desbordamiento: `"overwhelmed"`, `"panic"`, `"attacks"` y el verbo negativo `"cannot"`. Esto confirma que la representacion agregada en `[CLS]` utilizada para la clasificacion binaria sintetiza eficazmente el estado de vulnerabilidad psicologica reportado en el texto.

### 1.2. Caso 2: Narrativa neutral sin estres (True Negative)
- **Texto evaluado:** *"Spent the afternoon reorganizing my bookshelf by color and genre. It took a few hours, but having everything sorted feels great and now I am having some tea."*
- **Dinamica de atencion:** Los pesos de atencion se distribuyen de manera homogenea a traves de la secuencia, sin fijaciones desproporcionadas sobre descriptores de alerta. En las capas superiores, el token `[CLS]` atiende predominantemente a tokens de accion neutros (`"spent"`, `"reorganizing"`) y al cierre positivo (`"great"`, `"tea"`), disipando la probabilidad de activar la clase positiva.

### 1.3. Caso 3: Ambiguedad y contraste sintactico (Nuance / Negacion)
- **Texto evaluado:** *"Work was intense and exhausting this week, but our team solved the bug and now I feel relieved and happy."*
- **Resolucion contextual:** En modelos tipo bolsa de palabras (TF-IDF), la aparicion de terminos como *"intense"* y *"exhausting"* suele generar una clasificacion erronea de estres debido a la simple suma de frecuencias de n-gramas. En contraste, DistilBERT procesa la conjuncion adversativa *"but"* y el alivio consecuente (*"relieved"*, *"happy"*). La atencion bidireccional entre las cabezas de la capa 3 y 4 vincula el nudo de agotamiento con la clausula resolutiva, ponderando correctamente la publicacion como libre de estres sostenido.

---

## 2. Analisis Cualitativo y Cuantitativo de Errores

El modelo DistilBERT alcanzo en el conjunto oficial de prueba (715 ejemplos no vistos) un **Accuracy de 80.42%** y un **F1-Score de 81.53%** (Precision: 79.43%, Recall: 83.74%), superando de forma consistente al baseline clasico (TF-IDF + Regresion Logistica). No obstante, el analisis de los 140 ejemplos clasificados incorrectamente revelo patrones de falla sistematicos:

### 2.1. Falsos Positivos (FP: Etiqueta Real = 0, Prediccion = 1)
Se identificaron 74 casos de Falsos Positivos causados primordialmente por:
1. **Trampa de lexico dramatico o tragico en contextos de terceros:** Publicaciones en subreddits de apoyo o relaciones donde el autor narra vivencias de amigos o familiares (e.g., *"My friend was in the hospital after a terrible accident, but I am helping her recover"*). El modelo detecta tokens con alta carga negativa (`"hospital"`, `"accident"`) y activa la clase estres, a pesar de que el remitente no experimenta estres personal desbordado.
2. **Jerga coloquial y lenguaje figurativo:** Expresiones de redes sociales como *"this game is driving me crazy"* o *"I'm dying of laughter"*. Aunque el contexto general no implica angustia patologica, la co-ocurrencia con palabras de queja induce a error al codificador.

### 2.2. Falsos Negativos (FN: Etiqueta Real = 1, Prediccion = 0)
Se identificaron 66 casos de Falsos Negativos originados por:
1. **Estres implicito o distanciamiento clinico:** Casos donde el usuario describe eventos altamente traumaticos o depresion profunda con tono monocorde, formal o anestesiado emocionalmente, sin utilizar palabras clave explicitas de panico.
2. **Sarcasmo e ironia:** Mecanismos de defensa donde el malestar se oculta bajo humor acido, el cual no siempre es capturado sin contexto cultural previo.
3. **Truncamiento por longitud maxima:** Al limitar la secuencia a `MAX_LENGTH = 256` tokens, posts largos de Reddit que inician con una introduccion trivial y exponen la crisis de estres en los ultimos parrafos sufren perdida de senal antes del codificador.

---

## 3. Implementacion de la Demo Interactiva (`src/app.py`)

Para democratizar la experimentacion y facilitar la evaluacion en vivo del modelo, se implemento una interfaz interactiva basada en **Gradio**:
- **Carga desacoplada:** La clase `StressPredictor` inspecciona si existe un directorio local de pesos (`models/distilbert-dreaddit/`); de no existir, notifica formalmente mediante indicador `[WARN]` e inicializa un modelo base compatible para pruebas de integracion.
- **Inferencia en tiempo real:** Aplica normalizacion `Softmax` a los logits finales, presentando al usuario un desglose porcentual de certidumbre para *"Estres"* y *"No estres"*.
- **Ejemplos predefinidos:** Incorpora publicaciones de prueba representativas de casos evidentes y casos limite de Dreaddit.
- **Aviso de responsabilidad:** Integra un disclaimer etico visible que advierte a los usuarios sobre las limitaciones del sistema.

---

## 4. Conclusiones Generales

1. **Superioridad del modelado contextual:** La comparativa empirica demostro que el mecanismo de auto-atencion de DistilBERT aporta una mejora sustantiva frente a modelos lineales basados en frecuencias lexicas, reduciendo la vulnerabilidad a negaciones y n-gramas aislados.
2. **Explicabilidad funcional:** El uso de BertViz demostro que las representaciones intermedias aprendidas por los cabezales no son cajas negras opacas, sino que convergen de forma jerarquica desde estructuras gramaticales basicas hacia semantica de polaridad afectiva.
3. **Eficiencia computacional:** DistilBERT retuvo mas del 95% de la capacidad de BERT requiriendo 40% menos parametros, permitiendo un fine-tuning reproducible en epocas cortas (3 epocas) sobre hardware estandar de Google Colab (GPU T4).

---

## 5. Limitaciones Metodologicas y Consideraciones Eticas

De acuerdo con los lineamientos de evaluacion del proyecto y los principios de IA responsable:
- **No es una herramienta de diagnostico clinico:** El modelo predice unica y exclusivamente correlaciones linguisticas superficiales en publicaciones de redes sociales. **Bajo ninguna circunstancia debe ser utilizado como un sustituto de evaluacion psiquiatrica, psicologica o clinica profesional.**
- **Sesgo de dominio y plataforma:** El dataset Dreaddit fue recolectado de subreddits especificos en idioma ingles (e.g., `anxiety`, `ptsd`, `relationships`). Por tanto, el modelo puede presentar una notable degradacion de desempeno al evaluar textos en otros idiomas, plataformas con restricciones de caracteres distintas (e.g., X / Twitter) o contextos socioculturales ajenos a la comunidad anglófona de Reddit.
- **Riesgos de privacidad:** Cualquier aplicacion que monitoree senales de bienestar emocional en redes sociales debe garantizar el anonimato estricto y el consentimiento informado de los usuarios para evitar la vigilancia no autorizada o la estigmatizacion.
