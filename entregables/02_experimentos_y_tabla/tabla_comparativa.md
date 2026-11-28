# Tabla Comparativa de Experimentos — Proyecto 5 (Contador de Monedas)

- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU
- **Condiciones comparables:** 100 épocas, `imgsz=640`, `batch=16`, `seed=42`, partición estricta por sesión (133 train / 28 val / 24 test).
- **Modelo ganador (seleccionado en validación):** `YOLO26n ajuste fino completo (con aumento)` (`conf` calibrado = `0.3`).

| Modelo / Experimento | Preentrenado | Aumento | Val mAP@50 | Val mAP@50-95 | Test P | Test R | Test mAP@50 | Test mAP@50-95 | Conteo Exacto (Test) | MAE Test | Tiempo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO26n desde cero (sin aumento)** | Desde cero | No | 37.9% | 30.6% | 66.4% | 22.2% | **23.6%** | 16.3% | 4.2% (1/24) | \$14.58 | 300s |
| **YOLO26n desde cero (con aumento)** | Desde cero | Sí | 52.9% | 30.9% | 36.6% | 28.0% | **28.1%** | 17.4% | 25.0% (6/24) | \$8.71 | 895s |
| **YOLO26n preentrenado COCO (sin aumento)** | COCO | No | 77.6% | 75.3% | 60.0% | 61.0% | **55.5%** | 51.1% | 25.0% (6/24) | \$5.17 | 279s |
| **YOLO26n transferencia congelada (con aumento)** | COCO | Sí | 67.2% | 49.2% | 64.9% | 60.1% | **60.9%** | 29.8% | 12.5% (3/24) | \$4.38 | 802s |
| **YOLO26n ajuste fino completo (con aumento)** ⭐ | COCO | Sí | 98.8% | 89.5% | 81.2% | 83.2% | **83.8%** | 77.0% | 25.0% (6/24) | \$2.17 | 900s |
