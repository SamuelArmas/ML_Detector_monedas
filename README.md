# ML_Detector_monedas — Proyecto 5: Contador de Monedas Mexicanas (YOLO26n)

Sistema de visión por computadora para detectar monedas mexicanas (**\$1, \$2, \$5 y \$10 MXN**) sobre una mesa e indicar el total en pesos en tiempo real usando **Ultralytics YOLO26n**.

## Estructura del Proyecto

* `entregables/` — Entregables oficiales organizados para evaluación:
  * `01_notebook_colab/` — Notebook completo ejecutable en Google Colab (`Proyecto5_Contador_Monedas_YOLO.ipynb`).
  * `02_experimentos_y_tabla/` — Tabla comparativa de los 5 experimentos, curvas de entrenamiento, ejemplo de aumento de datos y pesos del modelo ganador (`mejor_modelo_yolo26n.pt`).
  * `03_analisis_de_errores/` — Matrices de confusión (Validación y Prueba), curvas F1/PR y 8 fallas reales explicadas.
  * `04_presentacion_y_reporte/` — Guion por diapositiva y fuentes citadas.
* `demo_en_vivo/` — Servidor FastAPI + WebSockets (procesamiento en RTX 4060 con monitor en PC y terminal móvil de resultados).
* `docs/` — Interfaz móvil estática publicada en **GitHub Pages** (`https://samuelarmas.github.io/ML_Detector_monedas/`).
* `MiniApp_Local/` — Herramienta local de etiquetado YOLO con validación automática por carpeta y auto-etiquetado asistido.
* `scripts/` — Scripts reproducibles de preparación de datos sin fuga, entrenamiento comparativo y generación de entregables.

## Resultados Principales (YOLO26n, 100 épocas, partición por sesión sin fuga)

| Experimento | Val mAP@50 | Test mAP@50 | MAE Test |
| :--- | :---: | :---: | :---: |
| 1. Desde cero (sin aumento) | 37.9% | 23.6% | \$14.58 |
| 2. Desde cero (con aumento) | 52.9% | 28.1% | \$8.71 |
| 3. Preentrenado COCO (sin aumento) | 77.6% | 55.5% | \$5.17 |
| 4. Transferencia congelada (`freeze=10`, con aumento) | 67.2% | 60.9% | \$4.38 |
| **5. Ajuste fino completo (con aumento)** | **98.8%** | **83.8%** | **\$2.17** |

## Ejecución de la Demo en Vivo

1. En la laptop (Windows + GPU NVIDIA), ejecutar `demo_en_vivo/iniciar_demo.bat`.
2. Se abrirá automáticamente el monitor de procesamiento en `http://127.0.0.1:8090/monitor` con el código QR del túnel HTTPS.
3. Escanear el QR desde el teléfono (o abrir `https://samuelarmas.github.io/ML_Detector_monedas/`).
