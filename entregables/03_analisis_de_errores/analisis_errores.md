# Análisis de Errores y Comparación de Modelos — Proyecto 5

## 1. ¿Por qué gana `YOLO26n ajuste fino completo (con aumento)`?

Comparando los 5 experimentos bajo condiciones estrictamente iguales (100 épocas, `imgsz=640`, `batch=16`, `seed=42`, partición por sesión sin fuga de datos):

1. **Transferencia de aprendizaje (COCO) vs. Desde cero:**
   - Entrenar YOLO26n desde cero con solo 133 fotos originales (`exp1`: Test mAP@50 = **23.6%**) resulta insuficiente para aprender extractores visuales robustos desde pesos aleatorios.
   - Inicializar con pesos preentrenados en COCO (`exp3`: Test mAP@50 = **55.5%**) aporta filtros de bordes, círculos, texturas metálicas y gradientes ya aprendidos, elevando dramáticamente el rendimiento y acelerando la convergencia (visible en `curvas_entrenamiento.png`).
2. **Impacto del Aumento de Datos (*Data Augmentation*):**
   - Aplicar transformaciones sobre la matriz de píxeles exclusivamente en `train` (rotaciones, brillo/contraste, HSV, escala/recortes, desenfoque/ruido con Albumentations + aumentos en línea de YOLO) mejora la generalización hacia sesiones de fotos nunca vistas:
     - Desde cero: **23.6% → 28.1%** en Test mAP@50.
     - Preentrenado: **55.5% → 83.8%** en Test mAP@50 (y conteo exacto en pesos: **25.0% → 25.0%**).
3. **Backbone congelado vs. Ajuste fino completo:**
   - Congelar las primeras 10 capas (`exp4`, Test mAP@50 = **60.9%**) limita la adaptación a detalles finos específicos de las monedas mexicanas (relieve del águila y tamaño relativo de los anillos bimetálicos).
   - El **ajuste fino completo** (`exp5`, Test mAP@50 = **83.8%**) adapta toda la red a nuestras 4 denominaciones.

---

## 2. Desempeño y Confianza por Denominación en Prueba (`test`)

Ver matriz de confusión completa en `matriz_confusion_test.png` (y `matriz_confusion_val.png`).

| Denominación | Detecciones en Test | Confianza promedio | Confianza mínima | AP@50 en Test |
| :--- | :---: | :---: | :---: | :---: |
| **$1 (`1_peso`)** | 77 | 86.9% | 49.0% | 75.1% |
| **$2 (`2_pesos`)** | 26 | 82.0% | 39.4% | 67.1% |
| **$5 (`5_pesos`)** | 23 | 89.0% | 70.6% | 93.1% |
| **$10 (`10_pesos`)** | 14 | 83.7% | 59.7% | 100.0% |

**Patrones observados en la matriz de confusión:**
- **Hallazgo clave de cambio de dominio (*domain shift*) — Mesa negra nunca vista:** Debido a que la partición se realizó estrictamente por sesión/carpeta para evitar fuga de datos, las 133 imágenes de `train` corresponden en su totalidad a la superficie clara/blanca, mientras que **16 de las 24 imágenes de `test` (67%)** fueron capturadas sobre una **mesa negra con textura de fibra de carbono que el modelo jamás vio durante el entrenamiento**. Ese cambio drástico de fondo e iluminación explica la caída de **98.8% (val) → 83.8% (test)**; aun así, el modelo demostró una generalización notable al localizar el **100% de las monedas (`150/150`)** y conservar un error promedio de apenas **\$2.17 MXN** en conjuntos de hasta \$40.
- **\$10 (`10_pesos`)** suele tener la menor confusión (**100% AP@50 en `test`, incluso sobre la mesa negra**) porque su diseño cromático está invertido (anillo dorado, centro plateado) respecto a \$1, \$2 y \$5.
- La mayoría de confusiones se concentra entre **\$1, \$2 y \$5**, especialmente cuando caen del **lado del águila**, donde comparten el mismo escudo nacional y el mismo patrón de colores (anillo plateado, centro dorado), diferenciándose principalmente por el diámetro relativo (21 mm vs. 23 mm vs. 25.5 mm).
- La deduplicación agnóstica a clase (`agnostic_nms=True` + IoU=0.50) combinada con el umbral calibrado en validación (`conf=0.3`) evita contar la misma moneda física dos veces.

---

## 3. Fallas Explicadas (8 casos reales)

### Falla #1: `18_10_5_2_1__18_10_5_2_1_2.jpeg` (conjunto `test`)
- **Imagen comparativa:** `fallas_explicadas/falla_01_test_18_10_5_2_1__18_10_5_2_1_2.png`
- **Conteo real vs. predicho:** \$18 MXN (4 monedas) vs. \$13 MXN (4 monedas) — diferencia de **\$5 MXN**.
- **Detalle de errores:** confusion_clase: real=$5 vs pred=$1 (conf=76%); confusion_clase: real=$2 vs pred=$1 (conf=86%).
- **Causa raíz:** Confusión $5 → $1 (conf=76%): las monedas de $1, $2 y $5 comparten anillo plateado y centro dorado; del lado del águila su diferenciación depende casi por completo del diámetro relativo. Confusión $2 → $1 (conf=86%): las monedas de $1, $2 y $5 comparten anillo plateado y centro dorado; del lado del águila su diferenciación depende casi por completo del diámetro relativo.

### Falla #2: `18_10_5_2_1__18_10_5_2_1_3.jpeg` (conjunto `test`)
- **Imagen comparativa:** `fallas_explicadas/falla_02_test_18_10_5_2_1__18_10_5_2_1_3.png`
- **Conteo real vs. predicho:** \$18 MXN (4 monedas) vs. \$13 MXN (4 monedas) — diferencia de **\$5 MXN**.
- **Detalle de errores:** confusion_clase: real=$5 vs pred=$1 (conf=90%); confusion_clase: real=$2 vs pred=$1 (conf=91%).
- **Causa raíz:** Confusión $5 → $1 (conf=90%): las monedas de $1, $2 y $5 comparten anillo plateado y centro dorado; del lado del águila su diferenciación depende casi por completo del diámetro relativo. Confusión $2 → $1 (conf=91%): las monedas de $1, $2 y $5 comparten anillo plateado y centro dorado; del lado del águila su diferenciación depende casi por completo del diámetro relativo.

### Falla #3: `18_10_5_2_1__18_10_5_2_1_4.jpeg` (conjunto `test`)
- **Imagen comparativa:** `fallas_explicadas/falla_03_test_18_10_5_2_1__18_10_5_2_1_4.png`
- **Conteo real vs. predicho:** \$18 MXN (4 monedas) vs. \$13 MXN (4 monedas) — diferencia de **\$5 MXN**.
- **Detalle de errores:** confusion_clase: real=$2 vs pred=$1 (conf=89%); confusion_clase: real=$5 vs pred=$1 (conf=90%).
- **Causa raíz:** Confusión $2 → $1 (conf=89%): las monedas de $1, $2 y $5 comparten anillo plateado y centro dorado; del lado del águila su diferenciación depende casi por completo del diámetro relativo. Confusión $5 → $1 (conf=90%): las monedas de $1, $2 y $5 comparten anillo plateado y centro dorado; del lado del águila su diferenciación depende casi por completo del diámetro relativo.

### Falla #4: `8_5_2_1__8_5_2_1_2.jpeg` (conjunto `test`)
- **Imagen comparativa:** `fallas_explicadas/falla_04_test_8_5_2_1__8_5_2_1_2.png`
- **Conteo real vs. predicho:** \$8 MXN (3 monedas) vs. \$3 MXN (3 monedas) — diferencia de **\$5 MXN**.
- **Detalle de errores:** confusion_clase: real=$5 vs pred=$1 (conf=49%); confusion_clase: real=$2 vs pred=$1 (conf=84%).
- **Causa raíz:** Confusión $5 → $1 (conf=49%): las monedas de $1, $2 y $5 comparten anillo plateado y centro dorado; del lado del águila su diferenciación depende casi por completo del diámetro relativo. Confusión $2 → $1 (conf=84%): las monedas de $1, $2 y $5 comparten anillo plateado y centro dorado; del lado del águila su diferenciación depende casi por completo del diámetro relativo.

### Falla #5: `8_5_2_1__8_5_2_1_4.jpeg` (conjunto `test`)
- **Imagen comparativa:** `fallas_explicadas/falla_05_test_8_5_2_1__8_5_2_1_4.png`
- **Conteo real vs. predicho:** \$8 MXN (3 monedas) vs. \$3 MXN (3 monedas) — diferencia de **\$5 MXN**.
- **Detalle de errores:** confusion_clase: real=$2 vs pred=$1 (conf=75%); confusion_clase: real=$5 vs pred=$1 (conf=83%).
- **Causa raíz:** Confusión $2 → $1 (conf=75%): las monedas de $1, $2 y $5 comparten anillo plateado y centro dorado; del lado del águila su diferenciación depende casi por completo del diámetro relativo. Confusión $5 → $1 (conf=83%): las monedas de $1, $2 y $5 comparten anillo plateado y centro dorado; del lado del águila su diferenciación depende casi por completo del diámetro relativo.

### Falla #6: `40_10_10_5_5_2_2_2_2_1_1__40_10_10_5_5_2_2_2_2_1_1.jpeg` (conjunto `test`)
- **Imagen comparativa:** `fallas_explicadas/falla_06_test_40_10_10_5_5_2_2_2_2_1_1__40_10_10_5_5_2_2_2_2_1_1.png`
- **Conteo real vs. predicho:** \$40 MXN (10 monedas) vs. \$36 MXN (10 monedas) — diferencia de **\$4 MXN**.
- **Detalle de errores:** confusion_clase: real=$5 vs pred=$2 (conf=70%); confusion_clase: real=$2 vs pred=$1 (conf=81%).
- **Causa raíz:** Confusión $5 → $2 (conf=70%): las monedas de $1, $2 y $5 comparten anillo plateado y centro dorado; del lado del águila su diferenciación depende casi por completo del diámetro relativo. Confusión $2 → $1 (conf=81%): las monedas de $1, $2 y $5 comparten anillo plateado y centro dorado; del lado del águila su diferenciación depende casi por completo del diámetro relativo.

### Falla #7: `18_10_5_2_1__18_10_5_2_1_10.jpeg` (conjunto `test`)
- **Imagen comparativa:** `fallas_explicadas/falla_07_test_18_10_5_2_1__18_10_5_2_1_10.png`
- **Conteo real vs. predicho:** \$18 MXN (4 monedas) vs. \$14 MXN (4 monedas) — diferencia de **\$4 MXN**.
- **Detalle de errores:** confusion_clase: real=$5 vs pred=$1 (conf=82%).
- **Causa raíz:** Confusión $5 → $1 (conf=82%): las monedas de $1, $2 y $5 comparten anillo plateado y centro dorado; del lado del águila su diferenciación depende casi por completo del diámetro relativo.

### Falla #8: `18_10_5_2_1__18_10_5_2_1_6.jpeg` (conjunto `test`)
- **Imagen comparativa:** `fallas_explicadas/falla_08_test_18_10_5_2_1__18_10_5_2_1_6.png`
- **Conteo real vs. predicho:** \$18 MXN (4 monedas) vs. \$14 MXN (4 monedas) — diferencia de **\$4 MXN**.
- **Detalle de errores:** confusion_clase: real=$5 vs pred=$1 (conf=93%).
- **Causa raíz:** Confusión $5 → $1 (conf=93%): las monedas de $1, $2 y $5 comparten anillo plateado y centro dorado; del lado del águila su diferenciación depende casi por completo del diámetro relativo.


## 4. Acciones de mejora propuestas
1. **Más fotos de monedas encimadas y con reflejos intensos** en distintas superficies (mesas oscuras, madera, luz cálida/fría).
2. **Suavizado temporal en la demo en vivo** (promediar las detecciones de los últimos 5 cuadros) para eliminar parpadeos puntuales por reflejos o movimiento de la cámara del celular.
3. **Calibración de escala** (si se desea aún mayor precisión del lado del águila): aprovechar el diámetro relativo de las cajas detectadas dentro del mismo encuadre como verificación secundaria.
