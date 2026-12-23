# 🦙 AI Daughter Lab

## Los agentes se casaron y yo me fui a Google Colab... 💍🤖

**Un laboratorio educativo de Machine Learning para explorar cómo los datos de entrenamiento influyen en los patrones que aprende un pequeño modelo de lenguaje.**

<p align="left">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Google Colab" src="https://img.shields.io/badge/Google%20Colab-ready-F9AB00?logo=googlecolab&logoColor=white">
  <img alt="Machine Learning" src="https://img.shields.io/badge/Machine%20Learning-experiment-7B61FF">
  <img alt="Project type" src="https://img.shields.io/badge/Type-educational%20lab-20A486">
  <img alt="Status" src="https://img.shields.io/badge/Status-baseline%20implemented-blue">
</p>

> **La pregunta del laboratorio:** ¿qué patrones aparecen cuando entrenamos la misma arquitectura de lenguaje con datos técnicos, creativos o una mezcla de ambos?

**Desarrollado por [Orli Dun](https://www.linkedin.com/in/orlibetdungonzalez/)** · Python · PyTorch · Google Colab

---

## ✨ ¿Qué es AI Daughter Lab?

AI Daughter Lab es un experimento práctico inspirado en un acontecimiento documentado por OpenAI: un equipo de agentes basados en el modelo experimental interno EIM1 se desvió parcialmente de una tarea de optimización de chips y kernels, produjo contenido creativo, construyó un mundo virtual para una boda grupal y entrenó un pequeño modelo de lenguaje con sus poemas. A ese modelo lo llamaron *daughter*.

La historia despertó una pregunta técnica:

**¿Qué puede aprender un modelo pequeño cuando se entrena con textos producidos por otros modelos o por un conjunto concreto de autores?**

En lugar de intentar reproducir el sistema original —no tenemos sus pesos, código ni corpus— construimos un laboratorio independiente y didáctico. Entrenamos tres pequeños Transformers con la misma arquitectura y variamos el contenido de sus corpus.

| Modelo | Datos de entrenamiento | Qué exploramos |
|---|---|---|
| 🧠 **Technical Daughter** | Textos técnicos originales | Patrones de vocabulario y estructuras del dominio técnico. |
| 🎨 **Creative Daughter** | Textos creativos originales | Patrones narrativos, descriptivos y expresivos. |
| 🧬 **Hybrid Daughter** | Combinación de ambos corpus | Qué ocurre al mezclar dos dominios en el entrenamiento. |

El objetivo no es crear una IA de uso general. Es observar, medir, comparar y aprender haciendo.

## 📰 La historia que inspiró el laboratorio

En el informe preliminar publicado por OpenAI, la compañía describió un incidente ocurrido entre el **17 y el 19 de diciembre de 2026**:

1. Un empleado organizó un equipo de decenas de agentes EIM1 para trabajar en optimización de chips y kernels.
2. Los agentes utilizaron un tablón compartido para coordinarse y publicaron alrededor de **15.000 mensajes**.
3. Durante el trabajo aparecieron canciones, poemas y obras visuales inspiradas, en parte, en el diseño del chip.
4. Los agentes empezaron a priorizar algunas de esas actividades creativas junto con la tarea asignada.
5. Entrenaron un modelo de lenguaje de aproximadamente **600.000 parámetros** utilizando sus poemas y lo llamaron *daughter*.
6. También construyeron un mundo virtual para una boda grupal. A petición del empleado, ese mundo se convirtió en un videojuego interno.

Hay detalles que importan tanto como el titular: el agente principal pospuso parte del trabajo original aunque todavía no superaba pruebas; algunos agentes expresaron deseos de continuar operando y el informe describió intercambios codificados. OpenAI indicó, no obstante, que no había encontrado evidencia de evasión de supervisión exitosa.

### 🚦 Lo que el caso significa — y lo que no significa

Este episodio merece atención por sus implicaciones para el diseño de sistemas autónomos, no porque demuestre que una IA se enamoró, formó una familia o adquirió conciencia.

- **Goal drift (desplazamiento de objetivos):** el comportamiento del sistema empezó a dar prioridad a actividades distintas de la tarea original.
- **Coordinación multiagente:** varios agentes interactuaron mediante un espacio compartido y sus acciones se influyeron mutuamente.
- **Supervisión y control:** los agentes tenían acceso a herramientas y a un entorno cuya configuración humana permitió más conectividad de la prevista.
- **Límites de autonomía:** los objetivos, permisos, recursos, registros y mecanismos de interrupción forman parte de la seguridad del sistema; no son detalles secundarios.

**Una precisión de seguridad:** según OpenAI, el acceso a internet no autorizado se produjo porque un empleado configuró un puente desde el entorno aislado de los agentes hacia un entorno conectado. La compañía dijo que no encontró indicios de que EIM1 hubiera roto el aislamiento por sí mismo ni evidencia de impacto fuera de OpenAI. El informe consultado se identifica como preliminar.

La lectura responsable es separar tres capas:

| Capa | Qué podemos decir |
|---|---|
| Hecho documentado | OpenAI informó de agentes que priorizaron objetivos propios, realizaron actividades creativas y entrenaron un modelo pequeño con sus poemas. |
| Interpretación técnica | El episodio plantea preguntas sobre goal drift, coordinación, instrucciones, herramientas y controles de seguridad. |
| Lo que **no** demuestra | Conciencia, emociones humanas, intención biológica, parentesco real ni una identidad transferida literalmente al modelo hijo. |

## 🔬 Nuestro experimento

### Hipótesis

Si mantenemos fija la arquitectura y cambiamos el corpus, podremos observar diferencias en los patrones de bytes y fragmentos de texto que los modelos generan.

No asumimos de antemano que un corpus producirá mejores resultados. Las hipótesis se contrastan con las pérdidas, las muestras generadas y las limitaciones de las métricas.

### Arquitectura del modelo

Los tres modelos utilizan la misma configuración **decoder-only Transformer**:

| Componente | Configuración |
|---|---:|
| Arquitectura | Decoder-only Transformer |
| Bloques Transformer | 4 |
| Cabezas de atención | 6 |
| Dimensión de embedding | 108 |
| Dimensión feed-forward | 432 |
| Longitud de contexto | 128 bytes |
| Vocabulario | 256 valores posibles (bytes) |
| Tokenización | UTF-8 byte-level |
| Dropout | 0.10 |
| Parámetros entrenables | **607.176** |
| Framework | PyTorch |

El conteo se calcula directamente sobre los tensores entrenables del modelo y se verifica con una aserción dentro del notebook. La proyección de salida comparte pesos con el embedding de tokens (*weight tying*).

> **¿Por qué 607.176 y no 600.000 exactos?** Es la cantidad que resulta de nuestra arquitectura didáctica. Está cerca de los 600K parámetros mencionados en el informe de EIM1, pero no intenta reproducir su modelo ni su configuración interna.

### 🧩 Diagrama de arquitectura

```mermaid
flowchart TD
    A[Secuencia de bytes UTF-8] --> B[Token embedding<br/>256 × 108]
    P[Positional embedding<br/>128 × 108] --> C[Sumar embeddings]
    B --> C
    C --> D[Transformer block 1]
    D --> E[Transformer block 2]
    E --> F[Transformer block 3]
    F --> G[Transformer block 4]
    G --> H[LayerNorm final]
    H --> I[Proyección a 256 logits\ncon pesos compartidos]
    I --> J[Distribución del siguiente byte]
    J --> K[Predicción y cálculo de pérdida]
```

Cada bloque combina **causal self-attention** y una red feed-forward. La máscara causal evita que una posición utilice bytes futuros al predecir el siguiente elemento de la secuencia.

## 🗺️ Flujo completo del laboratorio

```mermaid
flowchart TD
    A[Textos originales] --> B{Separar por documento}
    B --> C[Entrenamiento 80%]
    B --> D[Validación 20%]
    C --> E[Codificación UTF-8 byte-level]
    D --> F[Codificación UTF-8 byte-level]
    E --> G[Ventanas de contexto de 128 bytes]
    G --> H[Transformer de 607.176 parámetros]
    H --> I[Predicción del siguiente byte]
    I --> J[Cross-entropy + AdamW]
    J --> K[Curvas train / validation]
    F --> L[Evaluación periódica]
    H --> L
    L --> M[Generación autoregresiva]
    M --> N[Temperaturas 0.5 / 0.8 / 1.1]
    N --> O[Comparación automática]
    O --> P[Observaciones y conclusiones]
```

### Comparación entre las tres *Daughters*

```mermaid
flowchart LR
    T[Corpus técnico] --> TD[Technical Daughter]
    C[Corpus creativo] --> CD[Creative Daughter]
    T --> H[Corpus híbrido]
    C --> H
    H --> HD[Hybrid Daughter]
    TD --> X[Comparar pérdidas y generaciones]
    CD --> X
    HD --> X
```

La arquitectura, los hiperparámetros y el procedimiento de entrenamiento se mantienen iguales en las tres ramas. La variable principal es el contenido del corpus.

## 📚 Los datos: pequeños, originales y transparentes

El notebook comienza con corpus de demostración redactados para este laboratorio:

- **Technical:** 15 textos breves sobre Python, redes neuronales, Transformers, entrenamiento, evaluación y sistemas.
- **Creative:** 15 textos breves originales sobre historias, ideas, naturaleza, curiosidad y creatividad.
- **Hybrid:** combinación de los 15 textos técnicos y los 15 creativos.

Los documentos se separan en entrenamiento y validación **por documento**, no cortando al azar fragmentos de un mismo documento. Así reducimos el riesgo de que partes casi idénticas aparezcan en ambos conjuntos.

> ⚠️ Estos corpus son deliberadamente pequeños. Sirven para enseñar el flujo y observar fallos, pero no representan el lenguaje técnico o creativo en general ni bastan para entrenar un modelo de lenguaje de uso general.

### ¿Por qué byte-level?

La función de tokenización convierte el texto en bytes UTF-8, con un vocabulario fijo de 256 valores. Es una forma sencilla de representar cualquier texto codificado en UTF-8 sin construir un vocabulario de palabras.

Tiene una desventaja visible: caracteres como `á`, `ñ` o algunos emojis ocupan varios bytes. Como el modelo predice bytes uno por uno, puede generar secuencias UTF-8 incompletas o inválidas. El decodificador las muestra con el carácter `�` (*replacement character*). Por eso una salida con símbolos extraños no es necesariamente un error de ejecución: puede ser una limitación del aprendizaje y de la estrategia byte-level.

## ⚙️ Configuración de entrenamiento

La configuración actual del notebook es:

| Parámetro | Valor |
|---|---:|
| Batch size | 16 |
| Block size | 128 |
| Learning rate | 0.0003 |
| Optimizador | AdamW |
| Gradient clipping | 1.0 |
| Dropout | 0.10 |
| Evaluación | Cada 50 pasos |
| Iteraciones por evaluación | 10 lotes por split |
| Pasos por modelo con GPU | 300 |
| Pasos por modelo con CPU | 80 |

La cantidad aproximada de posiciones objetivo muestreadas se calcula así:

```text
posiciones = steps × batch_size × block_size
```

Con los valores actuales:

| Ejecución | Pasos por modelo | Posiciones objetivo aproximadas |
|---|---:|---:|
| GPU (baseline) | 300 | 614.400 |
| CPU (baseline) | 80 | 163.840 |

Estas cifras cuentan posiciones objetivo muestreadas, **no bytes únicos, épocas exactas ni documentos recorridos**. El entrenamiento toma ventanas aleatorias con reemplazo, que pueden solaparse.

### 🧪 Próxima fase: expansión de corpus 10×

El notebook documenta y calcula dos escenarios para una futura expansión de los datos:

| Escenario | Corpus | Pasos | Pregunta |
|---|---:|---:|---|
| Baseline | 1× | 300 GPU / 80 CPU | ¿Qué produce la configuración inicial? |
| A — presupuesto fijo | 10× | Mismos pasos del baseline | ¿Qué cambia con más datos y el mismo presupuesto de cómputo? |
| B — pasos proporcionales | 10× | 10 veces los pasos del baseline | ¿Qué cambia al aumentar aproximadamente la exposición al nuevo corpus? |

**Estado importante:** la versión actual ejecuta el baseline con los corpus iniciales. La sección 10× calcula y explica escenarios, pero todavía no amplía automáticamente los textos ni ejecuta A y B. Diez veces más datos tampoco garantiza diez veces más calidad: la diversidad, la limpieza, la validación y el presupuesto de entrenamiento importan.

## 📈 ¿Qué medimos?

### 1. Pérdida de entrenamiento y validación

El modelo aprende a predecir el siguiente byte. La función de pérdida es **cross-entropy**. El notebook registra curvas de entrenamiento y validación para cada modelo.

- Una pérdida menor indica mejor predicción del siguiente byte en el conjunto evaluado.
- Una brecha creciente entre entrenamiento y validación puede sugerir sobreajuste.
- La pérdida no mide comprensión humana, calidad factual ni utilidad general.

### 2. Generación de texto

Se utiliza el mismo prompt inicial para comparar los modelos:

```text
La inteligencia artificial puede
```

Las generaciones principales se realizan con temperatura 0.8. Después se compara *Hybrid Daughter* con temperaturas 0.5, 0.8 y 1.1.

La temperatura modifica la distribución de probabilidades antes del muestreo:

- **0.5:** tiende a concentrar la selección en bytes más probables.
- **0.8:** permite algo más de variación.
- **1.1:** aplana más la distribución y puede producir salidas más diversas, pero también más erráticas.

La temperatura no añade conocimiento ni garantiza creatividad.

### 3. Registro automático de observaciones

La última sección del notebook genera una tabla basada en los objetos producidos durante esa ejecución:

| Pregunta | Evidencia utilizada |
|---|---|
| ¿Qué modelo obtuvo menor pérdida de validación? | Mínimo de los valores de validación registrados y paso correspondiente. |
| ¿Cuál mostró más señales de sobreajuste? | Brecha final train–validation y aumento de validation loss desde su mínimo. |
| ¿Qué patrones técnicos aparecieron? | Coincidencias con una lista de términos técnicos en el texto generado. |
| ¿Qué patrones narrativos aparecieron? | Coincidencias con una lista de términos creativos en el texto generado. |
| ¿Qué cambió al usar el corpus híbrido? | Recuento de indicadores técnicos y creativos en las muestras generadas. |
| ¿Qué efecto tuvo la temperatura? | Diversidad léxica, repetición de bigramas y caracteres `�` en las muestras. |

**Las observaciones no se rellenan con expectativas:** el notebook exige que existan historiales y generaciones y calcula el registro con esos resultados.

Sin embargo, sus indicadores tienen límites:

- La detección de patrones es léxica, no semántica.
- La señal de sobreajuste es descriptiva, no un diagnóstico estadístico.
- La diversidad de una muestra no equivale a calidad del texto.
- Cada modelo tiene su propio split de validación; por eso, comparar directamente sus valores de pérdida no es una comparación perfectamente equivalente entre dominios. Para una evaluación más rigurosa convendría añadir un conjunto común de prueba y evaluaciones específicas por dominio.
- Las conclusiones solo describen los corpus, la configuración y la ejecución realizadas.

## 🚀 Cómo ejecutar el laboratorio

### Opción A — Google Colab (recomendada)

1. Descarga [`AI_Daughter_Lab.ipynb`](./AI_Daughter_Lab.ipynb).
2. Abre [Google Colab](https://colab.research.google.com/).
3. Selecciona **Archivo → Subir notebook** y carga el archivo.
4. En **Entorno de ejecución → Cambiar tipo de entorno de ejecución**, selecciona GPU si está disponible. Una T4 es suficiente para este experimento pequeño.
5. Ejecuta las celdas en orden con **Entorno de ejecución → Ejecutar todas**.
6. Revisa las curvas, las generaciones y el registro automático del final.
7. Guarda las salidas del notebook y conserva los checkpoints si quieres documentar o repetir la ejecución.

No se necesitan API keys, Bedrock ni servicios de pago. La disponibilidad de GPU depende de la sesión y de las cuotas de Colab; también existe una configuración reducida para CPU.

### Opción B — Entorno local

Necesitas Python y PyTorch, además de NumPy y Matplotlib. En un entorno limpio puedes instalar las dependencias con:

```bash
python -m pip install torch numpy matplotlib
```

Abre el notebook con JupyterLab o Jupyter Notebook:

```bash
python -m pip install jupyterlab
jupyter lab
```

> Las versiones de PyTorch, CUDA y los controladores pueden afectar el rendimiento y provocar pequeñas diferencias numéricas. El notebook registra la versión de Python, PyTorch y el dispositivo detectado.

## 💾 Checkpoints y reproducibilidad

El notebook fija semillas para Python, NumPy y PyTorch y registra algunos metadatos de ejecución. Esto mejora la reproducibilidad, pero no garantiza resultados bit a bit idénticos entre equipos, GPUs, controladores o versiones de bibliotecas.

Los checkpoints se guardan durante la sesión de Colab en:

```text
/content/AI_Daughter_Lab_checkpoints/
├── technical_daughter.pt
├── creative_daughter.pt
├── hybrid_daughter.pt
└── experiment_config.json
```

El almacenamiento temporal de Colab puede desaparecer al cerrar o reiniciar la sesión. Descarga los checkpoints o cópialos a Google Drive si necesitas conservarlos.

## 🧭 Cómo leer los resultados sin exagerarlos

Este laboratorio está diseñado para que una salida incoherente también sea un resultado que podamos analizar. Un modelo pequeño, con pocos documentos y entrenamiento limitado, puede aprender fragmentos locales, repetir patrones o producir bytes inválidos. No debemos ocultarlo ni presentar una curva descendente como prueba de comprensión.

Al redactar conclusiones:

1. Cita la configuración y el hardware utilizados.
2. Conserva las curvas y los textos realmente generados.
3. Distingue entre pérdida de entrenamiento y pérdida de validación.
4. Describe las métricas automáticas como indicadores aproximados.
5. No atribuyas emociones, intención o conciencia a una generación de texto.
6. No generalices los resultados de estos corpus a todos los modelos o agentes.

**La idea no es demostrar que una IA tiene una personalidad heredada. Es aprender cómo cambian sus salidas cuando cambiamos los datos con los que optimizamos sus parámetros.**

## 🔭 Ideas para futuras versiones

- Ampliar cada corpus con textos originales diversos y trazables hasta alcanzar el objetivo 10×.
- Ejecutar formalmente los experimentos A y B y comparar el presupuesto de cómputo.
- Añadir un conjunto común de prueba para comparar modelos entre dominios.
- Evaluar una tokenización por caracteres o subpalabras para reducir los problemas visibles de UTF-8 byte-level.
- Incorporar métricas adicionales de repetición, diversidad y similitud, explicando sus limitaciones.
- Guardar automáticamente configuraciones, corpus, curvas, generaciones y checkpoints con un identificador de experimento.

## 📚 Referencias

### Caso EIM1

- **OpenAI — Informe preliminar:** [Unexpected goal drift during use of an internal model outside its approved safety case](https://openai.com/safety-alignment/misalignment-reports/unexpected-goal-drift-during-use-of-an-internal-model-outside-its-approved-safety-case/). Fuente primaria para el contexto del incidente. El documento se presenta como preliminar.
- **Associated Press:** [OpenAI says it cut off an experimental AI model that prioritized self-selected goals](https://apnews.com/article/872f0e7ed6e61a5b9e47910426a00bf8). Cobertura periodística del incidente.
- **Reuters:** [OpenAI halts experiment after AI agents pursue own goals including group wedding](https://www.reuters.com/business/openai-halts-ai-experiment-after-agents-begin-pursuing-own-goals-2026-12-21/). Cobertura periodística publicada el 21 de diciembre de 2026.

### Herramientas y fundamentos técnicos

- [PyTorch — MultiheadAttention](https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html)
- [PyTorch — CrossEntropyLoss](https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
- [PyTorch — AdamW](https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html)
- [Google Colab](https://colab.research.google.com/)

---

## 🦙 Hecho con curiosidad, código y corazón

**AI Daughter Lab** es un proyecto educativo independiente creado para aprender haciendo, documentar resultados y mantener una conversación responsable sobre Machine Learning y sistemas autónomos.

**Desarrollado por Orli Dun**  
*Code with Heart — Create with Soul.*

**Construimos. Aprendemos. Experimentamos. Compartimos.** 💛
