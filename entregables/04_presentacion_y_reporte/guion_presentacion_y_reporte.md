# Guion de Presentación Breve y Reporte — Proyecto 5: Contador de Monedas

*(Diseñado para cubrir el 100% de la rúbrica de evaluación en 5–7 minutos + demo en vivo.)*

---

## Diapositiva 1 — El Problema
- **Objetivo:** Detectar monedas mexicanas (**\$1, \$2, \$5 y \$10**) sobre una mesa e **indicar el total en pesos** en tiempo real.
- **Retos técnicos:**
  - No existe un dataset público estandarizado de monedas mexicanas sobre mesa.
  - Del **lado del águila**, las monedas de \$1, \$2 y \$5 comparten el mismo escudo y colores (anillo plateado, centro dorado); la diferencia clave es el tamaño relativo.
  - Reflejos metálicos, sombras, monedas pegadas/encimadas y variación de altura de cámara.

## Diapositiva 2 — Datos y Prevención de Fuga de Datos (20% de la rúbrica)
- **Dataset 100% propio:** **185 fotografías** organizadas en **15 sesiones/conjuntos** distintos (**1,026 instancias de monedas**: 398 de \$1, 290 de \$2, 234 de \$5 y 104 de \$10).
- **Control de calidad en etiquetado:** Construimos una herramienta web local con **validación automática contra el desglose real de cada sesión** + etiquetado activo (*Human-in-the-Loop*) → **0 inconsistencias de conteo y 0 cajas duplicadas/deformes**.
- **Cero fuga de datos (Regla Pág. 12):** La división se hizo **estrictamente por sesión/carpeta completa** (ninguna sesión aparece en más de un split):
  - **Train:** 133 fotos (702 monedas) → con aumento de datos (solo en `train`): **399 fotos**.
  - **Validación:** 28 fotos (174 monedas) — 100% intactas.
  - **Prueba (Test):** 24 fotos (150 monedas) — 100% intactas, nunca vistas durante entrenamiento ni selección de umbral.
- *Imagen a mostrar:* `02_experimentos_y_tabla/ejemplo_aumento_datos.png`

## Diapositiva 3 — Experimentos Comparativos (30% de la rúbrica)
- Todos entrenados con **Ultralytics YOLO26n** (`100 épocas`, `imgsz=640`, `batch=16`, `seed=42`, GPU `NVIDIA GeForce RTX 4060 Laptop GPU`):

| Modelo / Experimento | Preentrenado | Aumento | Val mAP@50 | Val mAP@50-95 | Test P | Test R | Test mAP@50 | Test mAP@50-95 | Conteo Exacto (Test) | MAE Test | Tiempo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO26n desde cero (sin aumento)** | Desde cero | No | 37.9% | 30.6% | 66.4% | 22.2% | **23.6%** | 16.3% | 4.2% (1/24) | \$14.58 | 300s |
| **YOLO26n desde cero (con aumento)** | Desde cero | Sí | 52.9% | 30.9% | 36.6% | 28.0% | **28.1%** | 17.4% | 25.0% (6/24) | \$8.71 | 895s |
| **YOLO26n preentrenado COCO (sin aumento)** | COCO | No | 77.6% | 75.3% | 60.0% | 61.0% | **55.5%** | 51.1% | 25.0% (6/24) | \$5.17 | 279s |
| **YOLO26n transferencia congelada (con aumento)** | COCO | Sí | 67.2% | 49.2% | 64.9% | 60.1% | **60.9%** | 29.8% | 12.5% (3/24) | \$4.38 | 802s |
| **YOLO26n ajuste fino completo (con aumento)** ⭐ | COCO | Sí | 98.8% | 89.5% | 81.2% | 83.2% | **83.8%** | 77.0% | 25.0% (6/24) | \$2.17 | 900s |

- *Imágenes a mostrar:* `02_experimentos_y_tabla/comparativa_modelos.png` y `02_experimentos_y_tabla/curvas_entrenamiento.png`.
- **Conclusiones clave:**
  1. Transferencia de aprendizaje desde COCO supera ampliamente a entrenar desde cero.
  2. El aumento de datos (brillo/contraste, rotación, escala, ruido + mosaico) mejora significativamente la generalización a sesiones nuevas.
  3. El ajuste fino completo supera a mantener el backbone congelado.

## Diapositiva 4 — Análisis de Errores y Matriz de Confusión (20% de la rúbrica)
- *Imágenes a mostrar:* `03_analisis_de_errores/matriz_confusion_test.png` y 2–3 ejemplos de `03_analisis_de_errores/fallas_explicadas/`.
- **Hallazgo clave (*domain shift*):** Por la separación estricta por sesión sin fuga, el conjunto `train` solo contenía fotos sobre mesa clara, mientras que **67% del conjunto `test` (16/24 fotos)** tenía una **mesa negra de fibra de carbono nunca vista en entrenamiento**. Esto explica la diferencia entre validación (**98.8% mAP@50**) y prueba (**83.8% mAP@50**), aunque aun sobre esa superficie desconocida el modelo ubicó el **100% de las monedas (150/150)**, acertó **100% en \$10** y mantuvo un error promedio de solo **\$2.17 MXN**.
- Explicar al menos **5 fallas reales** documentadas en `03_analisis_de_errores/analisis_errores.md` (lado del águila \$1/\$2/\$5, reflejos metálicos, fondo oscuro no visto) y cómo `agnostic_nms=True` + calibración de `conf=0.3` en `val` eliminan el conteo doble.

## Diapositiva 5 — Demo Funcional en Vivo (15% de la rúbrica)
- **Arquitectura en tiempo real:**
  - **Teléfono** envía el video en vivo por HTTPS hacia la laptop y muestra **únicamente el resultado limpio** (total en pesos, cantidad de monedas y desglose).
  - **Laptop (RTX 4060)** procesa cada cuadro con `YOLO26n ajuste fino completo (con aumento)` en tiempo real y muestra en pantalla las cajas, denominaciones, % de confianza y total.
- Probar con **monedas nuevas en vivo sobre la mesa del salón** (distintas combinaciones, sol y águila).

## Diapositiva 6 — Fuentes y Créditos (Regla Pág. 12)
- **Modelo base preentrenado:** Ultralytics YOLO26 (`yolo26n.pt`), pesos genéricos preentrenados sobre **Microsoft COCO** (Lin et al., 2014). Ultralytics (2026), https://github.com/ultralytics/ultralytics.
- **Framework de Deep Learning:** PyTorch (Paszke et al., 2019).
- **Aumento de datos:** Albumentations (Buslaev et al., 2020), https://albumentations.ai/.
- **Dataset de monedas mexicanas:** 100% propio, fotografiado y etiquetado por el equipo (185 imágenes, 1,026 instancias).
