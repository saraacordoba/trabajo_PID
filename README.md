# Detección de caras generadas por IA: redes densas, descriptores clásicos y redes convolucionales

**Asignatura:** Procesamiento de Imágenes Digitales (PID), Grado en Ingeniería Informática – Tecnologías Informáticas, ETSII, Universidad de Sevilla

**Autores:** Sara Córdoba Fatmi, Andrea Gritti, María Rodríguez Romero

Este repositorio contiene el código del trabajo de PID, en el que se comparan tres formas de distinguir **caras reales** de **caras generadas por IA**, desde la más simple hasta la más avanzada:

| Fase | Método | Idea | Mejor accuracy en test |
|---|---|---|---|
| I | Red neuronal densa (MLP) | Clasifica la imagen aplanada píxel a píxel | 76,48 % |
| II | LBP + SVM | Describe la textura local y la clasifica con una SVM | 74,64 % |
| II | HOG + SVM | Describe la dirección de los bordes y la clasifica con una SVM | 85,04 % |
| III | Red neuronal convolucional (CNN) | La red aprende sus propios filtros a partir de los datos | **90,20 %** |

Todos los resultados son sobre el dataset *140k Real and Fake Faces* con imágenes de 128×128 píxeles y unas 10.000 imágenes por clase. Además, la Fase I muestra que el buen resultado del MLP se debe en gran parte a un **sesgo posicional**: como las caras están alineadas, la red aprende posiciones de píxeles, y su accuracy cae al 60 % cuando las caras se desplazan o giran ligeramente.

La memoria del trabajo explica en detalle la teoría, la implementación y todos los experimentos.

---

## Estructura del repositorio

```
trabajo_PID/
├── FASE 1/                      Red densa (MLP) y estudio del sesgo posicional
│   ├── 1_exp_CIFAKE.ipynb           Primer experimento con CIFAKE (32×32)
│   ├── 2_exp_new_dataset.ipynb      MLP sobre caras alineadas (128×128)
│   ├── 3_exp_new_dataset.ipynb      Evaluación con perturbaciones geométricas
│   ├── 4_exp_new_dataset.ipynb      Entrenamiento con data augmentation geométrico
│   └── 5_exp_new_dataset.ipynb      Evaluación cruzada sobre las imágenes originales
├── FASE 2/                      Descriptores clásicos + SVM
│   └── LBP/
│       ├── 1_Algoritmo_LBP_Introduccion.ipynb
│       ├── 2_SVM_Lineal_extraccion.ipynb
│       ├── 3_SVM_No_Lineal_con_extraccion.ipynb
│       ├── 4_Experimentos_cambiando_MASK.ipynb          Estudio del tamaño de la rejilla
│       ├── 5_new3_SVM_NO_LINEAL_con_Extraccion_y_Perturbacion.ipynb
│       └── 8x8_con_perturbazione.ipynb
├── FASE 3/                      Red neuronal convolucional (PyTorch)
│   ├── 01_aprendiendo_gatos_perros.ipynb     Validación del código con gatos y perros
│   ├── 02_cnn_64x64_5k_25epochs.ipynb
│   ├── 03_cnn_64x64_5k_40epochs.ipynb
│   ├── 04_cnn_64x64_10k_40epochs.ipynb
│   ├── 05_cnn_128x128_10k_earlystopping.ipynb
│   └── 06_cnn_128x128_10k_mejorada.ipynb     Mejor modelo (90,2 %)
└── requirements.txt
```

## Instalación

Se necesita Python 3 con Jupyter.

```bash
git clone https://github.com/saraacordoba/trabajo_PID.git
cd trabajo_PID
python -m venv venv
# Windows: venv\Scripts\activate    |    Linux / macOS: source venv/bin/activate
pip install -r requirements.txt
pip install jupyter
```

## Datos

- **Dataset original:** [140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) (Kaggle). Las caras reales proceden de FFHQ (Flickr) y las falsas se generaron con StyleGAN.
- **Submuestras ya preparadas:** [carpeta de Google Drive del proyecto](https://drive.google.com/drive/folders/1004H1hlAik_gUwgYM8QSRzTfadpMldct). Contiene subconjuntos equilibrados de 1.000, 5.000 y 10.000 imágenes por clase, redimensionados a 64×64, 128×128 y 256×256 píxeles (semilla 42; los subconjuntos pequeños están contenidos en los grandes).

Descarga la carpeta `datasets_procesados` y colócala junto a los notebooks. Cada subconjunto tiene esta forma:

```
datasets_procesados/size_128x128/sample_10k/
├── fake/
└── real/
```

Para usar otras imágenes basta con organizarlas igual, con una subcarpeta por clase. El notebook `01` de la Fase III necesita además una carpeta `gatos_perros/` con las subcarpetas `cats/` y `dogs/`.

## Cómo ejecutar los experimentos

1. Abre el notebook con `jupyter notebook`.
2. Ajusta la **celda de configuración** del principio (ruta de los datos y parámetros del experimento: resolución, número de épocas, parámetros del descriptor o del SVM, etc.).
3. Ejecuta todas las celdas en orden.

Cada notebook explica cada paso y muestra al final las métricas en test (accuracy, precision, recall y F1), la matriz de confusión y las gráficas correspondientes. Todos fijan la semilla 42, así que los resultados se pueden reproducir (con pequeñas diferencias numéricas si se cambia de CPU a GPU).

## Aportación propia y créditos

- **Fase III:** parte del tutorial [Binary Image Classifier using PyTorch](https://medium.com/hackernoon/binary-face-classifier-using-pytorch-2d835ccb7816) (J. Rodge, 2018). Sobre él se corrigieron errores en el reparto de los datos y en el cálculo de la pérdida, se adaptó la red a nuestro dataset y se añadieron el early stopping, las métricas por clase, las matrices de confusión, los mapas de activación y la red mejorada (batch normalization, tercer bloque convolucional y más dropout). La memoria detalla todos los cambios.
- **Fases I y II:** implementación propia con PyTorch, scikit-image y scikit-learn, incluido el módulo `PerturbacionOpenCV` para aplicar traslaciones, rotaciones y cambios de escala controlados y medir el sesgo posicional.
- **Librerías:** PyTorch, torchvision, scikit-learn, scikit-image, OpenCV, NumPy, pandas, Matplotlib y Seaborn.
- **Uso de IA:** durante el trabajo se usaron herramientas de IA (Gemini, Claude y DeepSeek) como apoyo para la teoría, la depuración del código y la redacción. Su uso y cómo se verificaron las respuestas se declaran en la memoria.
