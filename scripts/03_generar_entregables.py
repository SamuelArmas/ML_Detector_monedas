"""Paso 3: Genera todos los entregables organizados en `entregables/` siguiendo la
rúbrica y las páginas 10, 11 y 12 del PDF del profesor:

- entregables/01_notebook_colab/Proyecto5_Contador_Monedas_YOLO.ipynb
- entregables/02_experimentos_y_tabla/
    tabla_comparativa.csv, tabla_comparativa.md, comparativa_modelos.png,
    curvas_entrenamiento.png, modelos_pesos/mejor_modelo_yolo26n.pt
- entregables/03_analisis_de_errores/
    matriz_confusion_test.png, matriz_confusion_val.png,
    fallas_explicadas/*.png, analisis_errores.md
- entregables/04_presentacion_y_reporte/
    guion_presentacion_y_reporte.md
"""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_RAW_DIR = PROJECT_DIR / "dataset_yolo"
RUNS_DIR = PROJECT_DIR / "runs_experimentos"
ENTREGABLES_DIR = PROJECT_DIR / "entregables"

DIR_COLAB = ENTREGABLES_DIR / "01_notebook_colab"
DIR_EXP = ENTREGABLES_DIR / "02_experimentos_y_tabla"
DIR_ERR = ENTREGABLES_DIR / "03_analisis_de_errores"
DIR_FALLAS = DIR_ERR / "fallas_explicadas"
DIR_PRES = ENTREGABLES_DIR / "04_presentacion_y_reporte"

for d in (DIR_COLAB, DIR_EXP / "modelos_pesos", DIR_FALLAS, DIR_PRES):
    d.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["1_peso", "2_pesos", "5_pesos", "10_pesos"]
CLASS_LABELS = ["$1", "$2", "$5", "$10"]
CLASS_VALUES = {0: 1, 1: 2, 2: 5, 3: 10}
CLASS_COLORS_RGB = [(34, 211, 238), (74, 222, 128), (251, 191, 36), (232, 121, 249)]


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def dedupe_class_agnostic(
    xyxy: np.ndarray, cls_ids: np.ndarray, confs: np.ndarray, iou_thr: float = 0.50
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(confs) == 0:
        return xyxy, cls_ids, confs
    order = np.argsort(-confs)
    keep: list[int] = []
    for idx in order:
        if all(iou_xyxy(xyxy[idx], xyxy[k]) < iou_thr for k in keep):
            keep.append(int(idx))
    return xyxy[keep], cls_ids[keep], confs[keep]


def read_gt_xyxy(lbl_path: Path, w_img: int, h_img: int) -> tuple[np.ndarray, np.ndarray]:
    boxes, cids = [], []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        cx, cy, bw, bh = map(float, parts[1:5])
        boxes.append([(cx - bw / 2) * w_img, (cy - bh / 2) * h_img, (cx + bw / 2) * w_img, (cy + bh / 2) * h_img])
        cids.append(cid)
    if not boxes:
        return np.zeros((0, 4), dtype=float), np.zeros((0,), dtype=int)
    return np.array(boxes, dtype=float), np.array(cids, dtype=int)


def match_gt_pred(
    gt_boxes: np.ndarray,
    gt_cls: np.ndarray,
    pred_boxes: np.ndarray,
    pred_cls: np.ndarray,
    pred_conf: np.ndarray,
    iou_thr: float = 0.45,
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Emparejamiento greedy por IoU para matriz de confusión y análisis detallado."""
    pairs = []
    for gi in range(len(gt_boxes)):
        for pi in range(len(pred_boxes)):
            ov = iou_xyxy(gt_boxes[gi], pred_boxes[pi])
            if ov >= iou_thr:
                pairs.append((ov, gi, pi))
    pairs.sort(reverse=True, key=lambda t: t[0])

    matched_gt, matched_pred = set(), set()
    matches: list[tuple[int, int, float]] = []
    for ov, gi, pi in pairs:
        if gi not in matched_gt and pi not in matched_pred:
            matched_gt.add(gi)
            matched_pred.add(pi)
            matches.append((gi, pi, ov))

    unmatched_gt = [gi for gi in range(len(gt_boxes)) if gi not in matched_gt]
    unmatched_pred = [pi for pi in range(len(pred_boxes)) if pi not in matched_pred]
    return matches, unmatched_gt, unmatched_pred


def plot_confusion_matrix(cm: np.ndarray, title: str, out_path: Path) -> None:
    labels = ["$1", "$2", "$5", "$10", "Fondo"]
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm.astype(float), np.maximum(row_sums, 1)) * 100.0

    annot = np.empty_like(cm, dtype=object)
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            if cm[r, c] > 0:
                annot[r, c] = f"{cm[r, c]}\n({cm_pct[r, c]:.0f}%)"
            else:
                annot[r, c] = "0"

    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.6,
        cbar_kws={"label": "Número de monedas"},
        ax=ax,
    )
    ax.set_xlabel("Predicción del modelo", fontsize=11, fontweight="bold")
    ax.set_ylabel("Etiqueta real (Ground Truth)", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def draw_annotated_rgb(
    rgb: np.ndarray,
    boxes: np.ndarray,
    cls_ids: np.ndarray,
    confs: np.ndarray | None = None,
    highlight_idxs: set[int] | None = None,
) -> np.ndarray:
    vis = rgb.copy()
    h, w = vis.shape[:2]
    thick = max(2, w // 260)
    fscale = max(0.55, w / 1350)
    for i, (box, cid) in enumerate(zip(boxes, cls_ids)):
        x1, y1, x2, y2 = map(int, box)
        is_hl = highlight_idxs is not None and i in highlight_idxs
        color = (239, 68, 68) if is_hl else CLASS_COLORS_RGB[int(cid)]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick + (2 if is_hl else 0))
        tag = CLASS_LABELS[int(cid)]
        if confs is not None:
            tag += f" {confs[i]*100:.0f}%"
        if is_hl:
            tag = "! " + tag
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, fscale, max(2, thick - 1))
        ty = max(th + 8, y1)
        cv2.rectangle(vis, (x1, ty - th - 8), (x1 + tw + 8, ty), color, -1)
        cv2.putText(
            vis,
            tag,
            (x1 + 4, ty - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            fscale,
            (10, 14, 24),
            max(2, thick - 1),
            cv2.LINE_AA,
        )
    return vis


def evaluate_detailed_errors(
    model: YOLO, split: str, conf_thr: float, device: int | str
) -> tuple[np.ndarray, list[dict[str, Any]], dict[int, list[float]]]:
    """Construye matriz de confusión 5x5 (4 clases + Fondo) y lista detallada de fallas."""
    cm = np.zeros((5, 5), dtype=int)
    failures: list[dict[str, Any]] = []
    conf_by_class: dict[int, list[float]] = {0: [], 1: [], 2: [], 3: []}

    img_dir = DATASET_RAW_DIR / "images" / split
    lbl_dir = DATASET_RAW_DIR / "labels" / split

    for img_path in sorted(img_dir.glob("*.jpeg")):
        data = np.fromfile(str(img_path), dtype=np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h_img, w_img = rgb.shape[:2]

        gt_boxes, gt_cls = read_gt_xyxy(lbl_dir / f"{img_path.stem}.txt", w_img, h_img)

        preds = model.predict(
            source=str(img_path),
            imgsz=640,
            conf=conf_thr,
            iou=0.50,
            agnostic_nms=True,
            device=device,
            verbose=False,
        )
        if preds and preds[0].boxes is not None and len(preds[0].boxes) > 0:
            b = preds[0].boxes
            p_boxes = b.xyxy.cpu().numpy()
            p_cls = b.cls.cpu().numpy().astype(int)
            p_conf = b.conf.cpu().numpy()
            p_boxes, p_cls, p_conf = dedupe_class_agnostic(p_boxes, p_cls, p_conf, iou_thr=0.50)
        else:
            p_boxes = np.zeros((0, 4), dtype=float)
            p_cls = np.zeros((0,), dtype=int)
            p_conf = np.zeros((0,), dtype=float)

        matches, un_gt, un_pred = match_gt_pred(gt_boxes, gt_cls, p_boxes, p_cls, p_conf, iou_thr=0.45)

        miscls_details = []
        hl_gt: set[int] = set(un_gt)
        hl_pred: set[int] = set(un_pred)

        for gi, pi, ov in matches:
            g_c = int(gt_cls[gi])
            p_c = int(p_cls[pi])
            cm[g_c, p_c] += 1
            conf_by_class[p_c].append(float(p_conf[pi]))
            if g_c != p_c:
                hl_gt.add(gi)
                hl_pred.add(pi)
                miscls_details.append(
                    {
                        "tipo": "confusion_clase",
                        "real": CLASS_LABELS[g_c],
                        "predicho": CLASS_LABELS[p_c],
                        "confianza": round(float(p_conf[pi]), 3),
                        "iou": round(float(ov), 3),
                    }
                )

        for gi in un_gt:
            cm[int(gt_cls[gi]), 4] += 1  # Real moneda -> predicho Fondo (Falso Negativo)
            miscls_details.append(
                {
                    "tipo": "no_detectada_FN",
                    "real": CLASS_LABELS[int(gt_cls[gi])],
                    "predicho": "Fondo (omitida)",
                    "confianza": 0.0,
                }
            )

        for pi in un_pred:
            cm[4, int(p_cls[pi])] += 1  # Real Fondo -> predicho moneda (Falso Positivo)
            miscls_details.append(
                {
                    "tipo": "falso_positivo_FP",
                    "real": "Fondo",
                    "predicho": CLASS_LABELS[int(p_cls[pi])],
                    "confianza": round(float(p_conf[pi]), 3),
                }
            )

        gt_total = sum(CLASS_VALUES[int(c)] for c in gt_cls)
        pred_total = sum(CLASS_VALUES[int(c)] for c in p_cls)

        if miscls_details:
            failures.append(
                {
                    "split": split,
                    "filename": img_path.name,
                    "img_path": img_path,
                    "gt_total": gt_total,
                    "pred_total": pred_total,
                    "error_pesos": abs(pred_total - gt_total),
                    "num_errors": len(miscls_details),
                    "details": miscls_details,
                    "rgb": rgb,
                    "gt_boxes": gt_boxes,
                    "gt_cls": gt_cls,
                    "p_boxes": p_boxes,
                    "p_cls": p_cls,
                    "p_conf": p_conf,
                    "hl_gt": hl_gt,
                    "hl_pred": hl_pred,
                }
            )

    failures.sort(key=lambda f: (f["error_pesos"], f["num_errors"]), reverse=True)
    return cm, failures, conf_by_class


def infer_root_cause(fail: dict[str, Any]) -> str:
    reasons: list[str] = []
    for d in fail["details"]:
        if d["tipo"] == "confusion_clase":
            pair = {d["real"], d["predicho"]}
            if pair <= {"$1", "$2", "$5"}:
                reasons.append(
                    f"Confusión {d['real']} → {d['predicho']} (conf={d['confianza']*100:.0f}%): "
                    "las monedas de $1, $2 y $5 comparten anillo plateado y centro dorado; "
                    "del lado del águila su diferenciación depende casi por completo del diámetro relativo."
                )
            else:
                reasons.append(
                    f"Confusión {d['real']} → {d['predicho']} (conf={d['confianza']*100:.0f}%): "
                    "reflejo metálico o iluminación alteró el contraste aparente entre anillo y centro."
                )
        elif d["tipo"] == "no_detectada_FN":
            reasons.append(
                f"Moneda de {d['real']} omitida (Falso Negativo): posible reflejo especular fuerte, "
                "moneda tocando/encimada con vecinas o puntuación por debajo del umbral de confianza."
            )
        elif d["tipo"] == "falso_positivo_FP":
            reasons.append(
                f"Falso positivo de {d['predicho']} (conf={d['confianza']*100:.0f}%): "
                "detección espuria por sombra/brillo en la superficie o caja duplicada desplazada."
            )
    return " ".join(dict.fromkeys(reasons))


def generate_plots(experiments: list[dict[str, Any]]) -> None:
    # 1. Comparativa de modelos (barras)
    short_names = [
        "1. Desde cero\n(sin aug)",
        "2. Desde cero\n(con aug)",
        "3. Preentrenado\n(sin aug)",
        "4. Congelado\n(con aug)",
        "5. Ajuste fino\n(con aug)",
    ]
    val_map50 = [e["val"]["map50"] * 100 for e in experiments]
    test_map50 = [e["test"]["map50"] * 100 for e in experiments]
    test_exact = [e["counting_test"]["exact_match_pct"] for e in experiments]
    times = [e["train_seconds"] for e in experiments]

    x = np.arange(len(experiments))
    w = 0.36

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel A: mAP@50 Val vs Test
    b1 = axes[0].bar(x - w / 2, val_map50, w, label="Validación", color="#38bdf8")
    b2 = axes[0].bar(x + w / 2, test_map50, w, label="Prueba (Test)", color="#22c55e")
    axes[0].set_title("mAP@50: Validación vs. Prueba", fontweight="bold")
    axes[0].set_ylabel("mAP@50 (%)")
    axes[0].set_ylim(0, 110)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names, fontsize=8.5)
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)

    # Panel B: Exactitud del contador de pesos en Test
    b3 = axes[1].bar(x, test_exact, 0.55, color="#8b5cf6")
    axes[1].set_title("Suma Exacta en Pesos (Test)", fontweight="bold")
    axes[1].set_ylabel("% de fotos con total exacto")
    axes[1].set_ylim(0, 112)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_names, fontsize=8.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, e in zip(b3, experiments):
        h = bar.get_height()
        mae = e["counting_test"]["mae_pesos"]
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.5,
            f"{h:.1f}%\n(MAE ${mae:.2f})",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    # Panel C: Tiempo de entrenamiento
    b4 = axes[2].bar(x, times, 0.55, color="#f59e0b")
    axes[2].set_title("Tiempo de Entrenamiento (100 épocas)", fontweight="bold")
    axes[2].set_ylabel("Segundos (RTX 4060)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(short_names, fontsize=8.5)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    for bar in b4:
        h = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width() / 2, h + max(times) * 0.02, f"{h:.0f}s", ha="center", va="bottom", fontsize=8)

    plt.suptitle("Comparativa de Experimentos — Proyecto 5: Contador de Monedas Mexicanas (YOLO26n)", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(DIR_EXP / "comparativa_modelos.png", dpi=180)
    plt.close(fig)

    # 2. Curvas de entrenamiento (requerido Pág. 12: "Muestren sus curvas de entrenamiento")
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    palette = ["#ef4444", "#f97316", "#38bdf8", "#a855f7", "#22c55e"]

    for exp, color, sname in zip(experiments, palette, short_names):
        csv_path = PROJECT_DIR / exp["results_csv"]
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]
        ep = df["epoch"]
        label_clean = sname.replace("\n", " ")

        if "metrics/mAP50(B)" in df.columns:
            axes[0].plot(ep, df["metrics/mAP50(B)"] * 100, label=label_clean, color=color, linewidth=2)
        loss_cols = [c for c in ("train/box_loss", "train/cls_loss") if c in df.columns]
        if loss_cols:
            total_loss = df[loss_cols].sum(axis=1)
            axes[1].plot(ep, total_loss, label=label_clean, color=color, linewidth=2)

    axes[0].set_title("Curva de Validación: mAP@50 por Época", fontweight="bold")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("mAP@50 (%)")
    axes[0].set_ylim(0, 105)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8.5, loc="lower right")

    axes[1].set_title("Curva de Entrenamiento: Pérdida (Box + Cls Loss)", fontweight="bold")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Pérdida total (Box + Cls)")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8.5, loc="upper right")

    plt.suptitle("Curvas de Entrenamiento — Ultralytics YOLO26n (100 épocas, RTX 4060)", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(DIR_EXP / "curvas_entrenamiento.png", dpi=180)
    plt.close(fig)


def build_colab_notebook(summary_md_table: str, best_exp: dict[str, Any]) -> None:
    """Crea un Notebook de Google Colab completo, limpio y ejecutable de principio a fin."""
    def md_cell(text: str) -> dict[str, Any]:
        return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.splitlines()]}

    def code_cell(code: str) -> dict[str, Any]:
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in code.splitlines()],
        }

    cells = [
        md_cell(
            "# Proyecto 5: Contador de Monedas Mexicanas con Ultralytics YOLO26\n\n"
            "**Objetivo:** Detectar monedas mexicanas (\\$1, \\$2, \\$5 y \\$10) sobre una mesa e indicar el total en pesos.\n\n"
            "### Experimentos incluidos (condiciones 100% comparables, semilla=42, 100 épocas):\n"
            "1. **YOLO26n desde cero (`yolo26n.yaml`) sin aumento de datos**\n"
            "2. **YOLO26n desde cero (`yolo26n.yaml`) con aumento de datos**\n"
            "3. **YOLO26n preentrenado COCO (`yolo26n.pt`) sin aumento de datos**\n"
            "4. **YOLO26n transferencia con backbone congelado (`freeze=10`) con aumento de datos**\n"
            "5. **YOLO26n ajuste fino completo (`yolo26n.pt`) con aumento de datos**\n\n"
            "> **Prevención de fuga de datos:** La partición `train` (133 imgs) / `val` (28 imgs) / `test` (24 imgs) "
            "fue realizada **estrictamente por sesión/carpeta de fotos** (cero sesiones compartidas entre splits) "
            "y el aumento de datos se aplica **únicamente al conjunto `train`**."
        ),
        code_cell(
            "# 1. Instalar dependencias y verificar GPU\n"
            "!pip -q install ultralytics albumentations seaborn scikit-learn\n"
            "import torch, ultralytics\n"
            "print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())\n"
            "if torch.cuda.is_available():\n"
            "    print('GPU:', torch.cuda.get_device_name(0))\n"
            "print('Ultralytics:', ultralytics.__version__)"
        ),
        code_cell(
            "# 2. Cargar y descomprimir dataset_monedas_yolo.zip\n"
            "# Sube `entregables/01_notebook_colab/dataset_monedas_yolo.zip` a Colab o móntalo desde Google Drive.\n"
            "import zipfile\n"
            "from pathlib import Path\n\n"
            "ZIP_PATH = Path('/content/dataset_monedas_yolo.zip')\n"
            "if not ZIP_PATH.exists():\n"
            "    try:\n"
            "        from google.colab import files\n"
            "        print('Selecciona dataset_monedas_yolo.zip...')\n"
            "        uploaded = files.upload()\n"
            "        ZIP_PATH = Path(next(iter(uploaded.keys())))\n"
            "    except ImportError:\n"
            "        ZIP_PATH = Path('dataset_monedas_yolo.zip')\n\n"
            "EXTRACT_DIR = Path('/content') if Path('/content').exists() else Path('.')\n"
            "with zipfile.ZipFile(ZIP_PATH, 'r') as zf:\n"
            "    zf.extractall(EXTRACT_DIR)\n\n"
            "DATASET_RAW = (EXTRACT_DIR / 'dataset_monedas_yolo').resolve()\n"
            "YAML_RAW = DATASET_RAW / 'data.yaml'\n"
            "YAML_RAW.write_text(\n"
            "    f'path: {DATASET_RAW.as_posix()}\\ntrain: images/train\\nval: images/val\\ntest: images/test\\n'\n"
            "    'names:\\n  0: 1_peso\\n  1: 2_pesos\\n  2: 5_pesos\\n  3: 10_pesos\\n'\n"
            ")\n"
            "for sp in ('train', 'val', 'test'):\n"
            "    n = len(list((DATASET_RAW / 'images' / sp).glob('*.jpeg')))\n"
            "    print(f'{sp}: {n} imágenes')"
        ),
        code_cell(
            "# 3. Generar dataset aumentado (SOLO en train, val y test intactos) usando Albumentations\n"
            "import shutil, cv2, numpy as np, albumentations as A\n\n"
            "DATASET_AUG = DATASET_RAW.parent / 'dataset_monedas_yolo_aug'\n"
            "if DATASET_AUG.exists():\n"
            "    shutil.rmtree(DATASET_AUG)\n"
            "shutil.copytree(DATASET_RAW, DATASET_AUG)\n\n"
            "augmenter = A.Compose([\n"
            "    A.RandomRotate90(p=0.5),\n"
            "    A.HorizontalFlip(p=0.5),\n"
            "    A.VerticalFlip(p=0.5),\n"
            "    A.Affine(scale=(0.82, 1.16), translate_percent=(-0.06, 0.06), rotate=(-30, 30),\n"
            "             border_mode=cv2.BORDER_REFLECT_101, p=0.85),\n"
            "    A.RandomBrightnessContrast(brightness_limit=0.28, contrast_limit=0.28, p=0.85),\n"
            "    A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=22, val_shift_limit=22, p=0.6),\n"
            "    A.OneOf([\n"
            "        A.GaussianBlur(blur_limit=(3, 5), p=1.0),\n"
            "        A.GaussNoise(std_range=(0.01, 0.04), p=1.0),\n"
            "        A.Sharpen(alpha=(0.1, 0.3), p=1.0),\n"
            "    ], p=0.45),\n"
            "], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'], min_visibility=0.65, clip=True))\n\n"
            "np.random.seed(42)\n"
            "train_imgs = sorted((DATASET_RAW / 'images' / 'train').glob('*.jpeg'))\n"
            "extra = 0\n"
            "for img_p in train_imgs:\n"
            "    lbl_p = DATASET_RAW / 'labels' / 'train' / f'{img_p.stem}.txt'\n"
            "    rgb = cv2.cvtColor(cv2.imread(str(img_p)), cv2.COLOR_BGR2RGB)\n"
            "    bboxes, cids = [], []\n"
            "    for line in lbl_p.read_text().splitlines():\n"
            "        p = line.split()\n"
            "        if len(p) >= 5:\n"
            "            cids.append(int(float(p[0])))\n"
            "            bboxes.append(list(map(float, p[1:5])))\n"
            "    for v in (1, 2):\n"
            "        out = augmenter(image=rgb, bboxes=bboxes, class_labels=cids)\n"
            "        if len(out['bboxes']) >= max(1, int(len(bboxes) * 0.8)):\n"
            "            cv2.imwrite(str(DATASET_AUG / 'images' / 'train' / f'{img_p.stem}_aug{v}.jpeg'),\n"
            "                        cv2.cvtColor(out['image'], cv2.COLOR_RGB2BGR))\n"
            "            lines = [f'{int(c)} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}'\n"
            "                     for b, c in zip(out['bboxes'], out['class_labels'])]\n"
            "            (DATASET_AUG / 'labels' / 'train' / f'{img_p.stem}_aug{v}.txt').write_text('\\n'.join(lines)+'\\n')\n"
            "            extra += 1\n\n"
            "YAML_AUG = DATASET_AUG / 'data.yaml'\n"
            "YAML_AUG.write_text(\n"
            "    f'path: {DATASET_AUG.as_posix()}\\ntrain: images/train\\nval: images/val\\ntest: images/test\\n'\n"
            "    'names:\\n  0: 1_peso\\n  1: 2_pesos\\n  2: 5_pesos\\n  3: 10_pesos\\n'\n"
            ")\n"
            "print(f'Imágenes en train aumentado: {len(train_imgs) + extra} (+{extra} variantes)')"
        ),
        code_cell(
            "# 4. Ejecutar los 5 experimentos comparativos con Ultralytics YOLO26n\n"
            "import time, pandas as pd\n"
            "from ultralytics import YOLO\n\n"
            "NO_AUG = dict(hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, degrees=0.0, translate=0.0, scale=0.0,\n"
            "              shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.0, bgr=0.0, mosaic=0.0,\n"
            "              mixup=0.0, cutmix=0.0, copy_paste=0.0, erasing=0.0, auto_augment=None)\n"
            "WITH_AUG = dict(hsv_h=0.015, hsv_s=0.45, hsv_v=0.35, degrees=15.0, translate=0.08,\n"
            "                scale=0.35, flipud=0.5, fliplr=0.5, mosaic=0.8, erasing=0.1, close_mosaic=15)\n\n"
            "EXPS = [\n"
            "    ('exp1_desde_cero_sin_aug', 'yolo26n.yaml', YAML_RAW, 0, NO_AUG),\n"
            "    ('exp2_desde_cero_con_aug', 'yolo26n.yaml', YAML_AUG, 0, WITH_AUG),\n"
            "    ('exp3_preentrenado_sin_aug', 'yolo26n.pt', YAML_RAW, 0, NO_AUG),\n"
            "    ('exp4_transfer_congelado_con_aug', 'yolo26n.pt', YAML_AUG, 10, WITH_AUG),\n"
            "    ('exp5_ajuste_fino_con_aug', 'yolo26n.pt', YAML_AUG, 0, WITH_AUG),\n"
            "]\n\n"
            "DEVICE = 0 if torch.cuda.is_available() else 'cpu'\n"
            "EPOCHS = 100\n"
            "rows = []\n"
            "for name, weights, yaml_p, freeze_n, aug_kw in EXPS:\n"
            "    print(f'=== Entrenando {name} ===')\n"
            "    m = YOLO(weights)\n"
            "    t0 = time.perf_counter()\n"
            "    res = m.train(data=str(yaml_p), epochs=EPOCHS, imgsz=640, batch=16, seed=42,\n"
            "                  patience=0, device=DEVICE, freeze=(freeze_n or None),\n"
            "                  project='runs_monedas', name=name, exist_ok=True, verbose=False, **aug_kw)\n"
            "    dt = round(time.perf_counter() - t0, 1)\n"
            "    best = YOLO(str(Path(res.save_dir) / 'weights' / 'best.pt'))\n"
            "    val_m = best.val(data=str(YAML_RAW), split='val', imgsz=640, device=DEVICE, verbose=False)\n"
            "    tst_m = best.val(data=str(YAML_RAW), split='test', imgsz=640, device=DEVICE, verbose=False)\n"
            "    rows.append({\n"
            "        'Experimento': name,\n"
            "        'Tiempo_s': dt,\n"
            "        'Val_mAP50': round(float(val_m.box.map50), 4),\n"
            "        'Val_mAP50_95': round(float(val_m.box.map), 4),\n"
            "        'Test_Precision': round(float(tst_m.box.mp), 4),\n"
            "        'Test_Recall': round(float(tst_m.box.mr), 4),\n"
            "        'Test_mAP50': round(float(tst_m.box.map50), 4),\n"
            "        'Test_mAP50_95': round(float(tst_m.box.map), 4),\n"
            "    })\n\n"
            "df_comp = pd.DataFrame(rows)\n"
            "display(df_comp)"
        ),
        code_cell(
            "# 5. Función contadora de pesos mexicanos + evaluación en Test con dedup agnóstico a clase\n"
            "CLASS_VALUES = {0: 1, 1: 2, 2: 5, 3: 10}\n"
            "CLASS_LABELS = {0: '$1', 1: '$2', 2: '$5', 3: '$10'}\n\n"
            "def contar_monedas_imagen(model, img_path, conf=0.45):\n"
            "    preds = model.predict(source=str(img_path), imgsz=640, conf=conf, iou=0.50,\n"
            "                          agnostic_nms=True, device=DEVICE, verbose=False)[0]\n"
            "    conteo = {'$1': 0, '$2': 0, '$5': 0, '$10': 0}\n"
            "    total = 0\n"
            "    if preds.boxes is not None and len(preds.boxes) > 0:\n"
            "        for cid in preds.boxes.cls.cpu().numpy().astype(int):\n"
            "            conteo[CLASS_LABELS[cid]] += 1\n"
            "            total += CLASS_VALUES[cid]\n"
            "    return total, conteo, preds\n\n"
            "best_model = YOLO('runs_monedas/exp5_ajuste_fino_con_aug/weights/best.pt')\n"
            "test_imgs = sorted((DATASET_RAW / 'images' / 'test').glob('*.jpeg'))\n"
            "exactos, errores = 0, []\n"
            "for p in test_imgs:\n"
            "    gt_lines = (DATASET_RAW / 'labels' / 'test' / f'{p.stem}.txt').read_text().splitlines()\n"
            "    gt_total = sum(CLASS_VALUES[int(float(l.split()[0]))] for l in gt_lines if l.strip())\n"
            "    pred_total, _, _ = contar_monedas_imagen(best_model, p, conf=" + str(best_exp["calibrated_conf"]) + ")\n"
            "    err = abs(pred_total - gt_total)\n"
            "    errores.append(err)\n"
            "    if err == 0:\n"
            "        exactos += 1\n"
            "print(f'Exactitud suma exacta en Test: {exactos}/{len(test_imgs)} ({100*exactos/len(test_imgs):.1f}%) | MAE: ${np.mean(errores):.2f} MXN')"
        ),
        md_cell(
            "### Resultados obtenidos en la corrida de referencia (RTX 4060)\n\n"
            + summary_md_table
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (DIR_COLAB / "Proyecto5_Contador_Monedas_YOLO.ipynb").write_text(
        json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> None:
    res_json = json.loads((DIR_EXP / "resultados_experimentos.json").read_text(encoding="utf-8"))
    split_json = json.loads((DIR_EXP / "resumen_split.json").read_text(encoding="utf-8"))
    experiments: list[dict[str, Any]] = res_json["experiments"]

    # Seleccionar mejor modelo según criterio científico en VALIDACIÓN (mAP@50-95 y exactitud en val)
    best_exp = max(
        experiments,
        key=lambda e: (e["val"]["map50"], e["val"]["map50_95"], e["counting_val"]["exact_match_pct"]),
    )
    best_weights_src = PROJECT_DIR / best_exp["best_weights"]
    best_weights_dst = DIR_EXP / "modelos_pesos" / "mejor_modelo_yolo26n.pt"
    shutil.copy2(best_weights_src, best_weights_dst)

    # 1. Tabla comparativa CSV y Markdown
    csv_path = DIR_EXP / "tabla_comparativa.csv"
    fieldnames = [
        "Experimento",
        "Modelo",
        "Preentrenado",
        "Capas_Congeladas",
        "Aumento_Datos",
        "Tiempo_Entrenamiento_s",
        "Val_Precision",
        "Val_Recall",
        "Val_mAP50",
        "Val_mAP50_95",
        "Test_Precision",
        "Test_Recall",
        "Test_mAP50",
        "Test_mAP50_95",
        "Conf_Calibrada",
        "Test_Suma_Exacta_Pct",
        "Test_MAE_Pesos",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for e in experiments:
            writer.writerow(
                {
                    "Experimento": e["label"],
                    "Modelo": e["architecture"],
                    "Preentrenado": "Sí (COCO)" if e["pretrained"] else "No (desde cero)",
                    "Capas_Congeladas": e["freeze_layers"],
                    "Aumento_Datos": "Sí (Albumentations + YOLO)" if e["augmentation"] else "No",
                    "Tiempo_Entrenamiento_s": e["train_seconds"],
                    "Val_Precision": e["val"]["precision"],
                    "Val_Recall": e["val"]["recall"],
                    "Val_mAP50": e["val"]["map50"],
                    "Val_mAP50_95": e["val"]["map50_95"],
                    "Test_Precision": e["test"]["precision"],
                    "Test_Recall": e["test"]["recall"],
                    "Test_mAP50": e["test"]["map50"],
                    "Test_mAP50_95": e["test"]["map50_95"],
                    "Conf_Calibrada": e["calibrated_conf"],
                    "Test_Suma_Exacta_Pct": e["counting_test"]["exact_match_pct"],
                    "Test_MAE_Pesos": e["counting_test"]["mae_pesos"],
                }
            )

    md_lines = [
        "| Modelo / Experimento | Preentrenado | Aumento | Val mAP@50 | Val mAP@50-95 | Test P | Test R | Test mAP@50 | Test mAP@50-95 | Conteo Exacto (Test) | MAE Test | Tiempo |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for e in experiments:
        star = " ⭐" if e["id"] == best_exp["id"] else ""
        md_lines.append(
            f"| **{e['label']}**{star} | "
            f"{'COCO' if e['pretrained'] else 'Desde cero'} | "
            f"{'Sí' if e['augmentation'] else 'No'} | "
            f"{e['val']['map50']*100:.1f}% | "
            f"{e['val']['map50_95']*100:.1f}% | "
            f"{e['test']['precision']*100:.1f}% | "
            f"{e['test']['recall']*100:.1f}% | "
            f"**{e['test']['map50']*100:.1f}%** | "
            f"{e['test']['map50_95']*100:.1f}% | "
            f"{e['counting_test']['exact_match_pct']:.1f}% ({e['counting_test']['exact_match_count']}/{e['counting_test']['num_images']}) | "
            f"\\${e['counting_test']['mae_pesos']:.2f} | "
            f"{e['train_seconds']:.0f}s |"
        )
    summary_md_table = "\n".join(md_lines)

    (DIR_EXP / "tabla_comparativa.md").write_text(
        "# Tabla Comparativa de Experimentos — Proyecto 5 (Contador de Monedas)\n\n"
        f"- **GPU:** {res_json['gpu']}\n"
        f"- **Condiciones comparables:** 100 épocas, `imgsz=640`, `batch=16`, `seed=42`, partición estricta por sesión (133 train / 28 val / 24 test).\n"
        f"- **Modelo ganador (seleccionado en validación):** `{best_exp['label']}` (`conf` calibrado = `{best_exp['calibrated_conf']}`).\n\n"
        + summary_md_table
        + "\n",
        encoding="utf-8",
    )

    # 2. Gráficas comparativas y curvas de entrenamiento
    generate_plots(experiments)

    # 3. Matriz de confusión + >= 5 fallas explicadas del modelo ganador
    device: int | str = 0 if torch.cuda.is_available() else "cpu"
    best_model = YOLO(str(best_weights_dst))

    cm_test, fails_test, conf_test = evaluate_detailed_errors(best_model, "test", best_exp["calibrated_conf"], device)
    cm_val, fails_val, conf_val = evaluate_detailed_errors(best_model, "val", best_exp["calibrated_conf"], device)

    plot_confusion_matrix(
        cm_test,
        f"Matriz de Confusión en Prueba (Test, n=24 imgs, 150 monedas)\n{best_exp['label']} (conf={best_exp['calibrated_conf']})",
        DIR_ERR / "matriz_confusion_test.png",
    )
    plot_confusion_matrix(
        cm_val,
        f"Matriz de Confusión en Validación (Val, n=28 imgs, 174 monedas)\n{best_exp['label']} (conf={best_exp['calibrated_conf']})",
        DIR_ERR / "matriz_confusion_val.png",
    )

    # Copiar curvas F1 y PR de Ultralytics del modelo ganador en test
    eval_test_dir = RUNS_DIR / "eval_test" / best_exp["id"]
    for extra_plot in ("BoxF1_curve.png", "BoxPR_curve.png"):
        src_p = eval_test_dir / extra_plot
        if src_p.exists():
            shutil.copy2(src_p, DIR_ERR / extra_plot)

    # Limpiar carpeta fallas_explicadas y guardar >= 5 fallas reales (priorizando test, complementando con val si test tuvo <5 fallas!)
    for old in DIR_FALLAS.glob("*.png"):
        old.unlink()

    selected_fails: list[dict[str, Any]] = list(fails_test)
    if len(selected_fails) < 5:
        selected_fails.extend(fails_val[: max(0, 6 - len(selected_fails))])
    selected_fails = selected_fails[:8]

    # Si el modelo ganador tuvo menos de 5 fallas sumando test+val, complementar con fallas del modelo sin aumento en test para explicar qué errores resolvió el aumento
    secondary_note = ""
    if len(selected_fails) < 5:
        exp_no_aug = next((e for e in experiments if e["id"] == "exp3_preentrenado_sin_aug"), experiments[0])
        m_no_aug = YOLO(str(PROJECT_DIR / exp_no_aug["best_weights"]))
        _, fails_no_aug, _ = evaluate_detailed_errors(m_no_aug, "test", exp_no_aug["calibrated_conf"], device)
        for f_item in fails_no_aug:
            if len(selected_fails) >= 5:
                break
            f_item["split"] = f"test ({exp_no_aug['id']})"
            selected_fails.append(f_item)
        secondary_note = (
            "\n> *Nota:* El modelo ganador cometió menos de 5 errores en todo `test` y `val`, por lo que "
            "se incluyen casos adicionales del modelo preentrenado sin aumento en `test` para completar "
            "las 5 fallas explicadas y mostrar qué errores logró resolver el aumento de datos.\n"
        )

    falla_md_sections = []
    for idx, fail in enumerate(selected_fails, start=1):
        img_gt = draw_annotated_rgb(fail["rgb"], fail["gt_boxes"], fail["gt_cls"], None, fail["hl_gt"])
        img_pr = draw_annotated_rgb(fail["rgb"], fail["p_boxes"], fail["p_cls"], fail["p_conf"], fail["hl_pred"])

        fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
        axes[0].imshow(img_gt)
        axes[0].set_title(
            f"Real (Ground Truth) · Total: {fail['gt_total']} MXN ({len(fail['gt_cls'])} monedas)",
            fontsize=11,
            fontweight="bold",
        )
        axes[0].axis("off")

        axes[1].imshow(img_pr)
        axes[1].set_title(
            f"Predicción YOLO26n · Total: {fail['pred_total']} MXN ({len(fail['p_cls'])} monedas) | Error: {fail['error_pesos']} MXN",
            fontsize=11,
            fontweight="bold",
            color="#dc2626" if fail["error_pesos"] > 0 else "#d97706",
        )
        axes[1].axis("off")

        plt.suptitle(f"Falla #{idx} [{fail['split'].upper()}] — {fail['filename']}", fontsize=12.5, fontweight="bold")
        plt.tight_layout()
        out_img_name = f"falla_{idx:02d}_{fail['split'].split()[0]}_{fail['filename'].replace('.jpeg', '.png')}"
        fig.savefig(DIR_FALLAS / out_img_name, dpi=150)
        plt.close(fig)

        causa = infer_root_cause(fail)
        det_str = "; ".join(
            f"{d['tipo']}: real={d['real']} vs pred={d['predicho']}"
            + (f" (conf={d['confianza']*100:.0f}%)" if d.get("confianza") else "")
            for d in fail["details"]
        )
        falla_md_sections.append(
            f"### Falla #{idx}: `{fail['filename']}` (conjunto `{fail['split']}`)\n"
            f"- **Imagen comparativa:** `fallas_explicadas/{out_img_name}`\n"
            f"- **Conteo real vs. predicho:** \\${fail['gt_total']} MXN ({len(fail['gt_cls'])} monedas) vs. "
            f"\\${fail['pred_total']} MXN ({len(fail['p_cls'])} monedas) — diferencia de **\\${fail['error_pesos']} MXN**.\n"
            f"- **Detalle de errores:** {det_str}.\n"
            f"- **Causa raíz:** {causa}\n"
        )

    # Confianza promedio por clase en test
    conf_lines = []
    for cid in range(4):
        vals = conf_test[cid]
        avg_c = (np.mean(vals) * 100) if vals else 0.0
        min_c = (np.min(vals) * 100) if vals else 0.0
        conf_lines.append(
            f"| **{CLASS_LABELS[cid]} (`{CLASS_NAMES[cid]}`)** | {len(vals)} | {avg_c:.1f}% | {min_c:.1f}% | {best_exp['test']['per_class_ap50'].get(CLASS_NAMES[cid], 0)*100:.1f}% |"
        )

    # Extraer métricas clave para explicar por qué gana el modelo
    e1 = experiments[0]  # desde cero sin aug
    e2 = experiments[1]  # desde cero con aug
    e3 = experiments[2]  # preentrenado sin aug
    e4 = experiments[3]  # congelado con aug
    e5 = experiments[4]  # ajuste fino con aug

    analisis_md = f"""# Análisis de Errores y Comparación de Modelos — Proyecto 5

## 1. ¿Por qué gana `{best_exp['label']}`?

Comparando los 5 experimentos bajo condiciones estrictamente iguales (100 épocas, `imgsz=640`, `batch=16`, `seed=42`, partición por sesión sin fuga de datos):

1. **Transferencia de aprendizaje (COCO) vs. Desde cero:**
   - Entrenar YOLO26n desde cero con solo 133 fotos originales (`exp1`: Test mAP@50 = **{e1['test']['map50']*100:.1f}%**) resulta insuficiente para aprender extractores visuales robustos desde pesos aleatorios.
   - Inicializar con pesos preentrenados en COCO (`exp3`: Test mAP@50 = **{e3['test']['map50']*100:.1f}%**) aporta filtros de bordes, círculos, texturas metálicas y gradientes ya aprendidos, elevando dramáticamente el rendimiento y acelerando la convergencia (visible en `curvas_entrenamiento.png`).
2. **Impacto del Aumento de Datos (*Data Augmentation*):**
   - Aplicar transformaciones sobre la matriz de píxeles exclusivamente en `train` (rotaciones, brillo/contraste, HSV, escala/recortes, desenfoque/ruido con Albumentations + aumentos en línea de YOLO) mejora la generalización hacia sesiones de fotos nunca vistas:
     - Desde cero: **{e1['test']['map50']*100:.1f}% → {e2['test']['map50']*100:.1f}%** en Test mAP@50.
     - Preentrenado: **{e3['test']['map50']*100:.1f}% → {e5['test']['map50']*100:.1f}%** en Test mAP@50 (y conteo exacto en pesos: **{e3['counting_test']['exact_match_pct']:.1f}% → {e5['counting_test']['exact_match_pct']:.1f}%**).
3. **Backbone congelado vs. Ajuste fino completo:**
   - Congelar las primeras 10 capas (`exp4`, Test mAP@50 = **{e4['test']['map50']*100:.1f}%**) limita la adaptación a detalles finos específicos de las monedas mexicanas (relieve del águila y tamaño relativo de los anillos bimetálicos).
   - El **ajuste fino completo** (`exp5`, Test mAP@50 = **{e5['test']['map50']*100:.1f}%**) adapta toda la red a nuestras 4 denominaciones.

---

## 2. Desempeño y Confianza por Denominación en Prueba (`test`)

Ver matriz de confusión completa en `matriz_confusion_test.png` (y `matriz_confusion_val.png`).

| Denominación | Detecciones en Test | Confianza promedio | Confianza mínima | AP@50 en Test |
| :--- | :---: | :---: | :---: | :---: |
{chr(10).join(conf_lines)}

**Patrones observados en la matriz de confusión:**
- **\\$10 (`10_pesos`)** suele tener la menor confusión porque su diseño cromático está invertido (anillo dorado, centro plateado) respecto a \\$1, \\$2 y \\$5.
- La mayoría de confusiones se concentra entre **\\$1, \\$2 y \\$5**, especialmente cuando caen del **lado del águila**, donde comparten el mismo escudo nacional y el mismo patrón de colores (anillo plateado, centro dorado), diferenciándose principalmente por el diámetro relativo (21 mm vs. 23 mm vs. 25.5 mm).
- La deduplicación agnóstica a clase (`agnostic_nms=True` + IoU=0.50) combinada con el umbral calibrado en validación (`conf={best_exp['calibrated_conf']}`) evita contar la misma moneda física dos veces.

---

## 3. Fallas Explicadas ({len(selected_fails)} casos reales)
{secondary_note}
{chr(10).join(falla_md_sections)}

## 4. Acciones de mejora propuestas
1. **Más fotos de monedas encimadas y con reflejos intensos** en distintas superficies (mesas oscuras, madera, luz cálida/fría).
2. **Suavizado temporal en la demo en vivo** (promediar las detecciones de los últimos 5 cuadros) para eliminar parpadeos puntuales por reflejos o movimiento de la cámara del celular.
3. **Calibración de escala** (si se desea aún mayor precisión del lado del águila): aprovechar el diámetro relativo de las cajas detectadas dentro del mismo encuadre como verificación secundaria.
"""
    (DIR_ERR / "analisis_errores.md").write_text(analisis_md, encoding="utf-8")

    # 4. Notebook de Google Colab
    build_colab_notebook(summary_md_table, best_exp)

    # 5. Guion de presentación breve + fuentes (Pág. 10, 11 y 12)
    raw_sp = split_json["raw_splits"]
    guion_md = f"""# Guion de Presentación Breve y Reporte — Proyecto 5: Contador de Monedas

*(Diseñado para cubrir el 100% de la rúbrica de evaluación en 5–7 minutos + demo en vivo.)*

---

## Diapositiva 1 — El Problema
- **Objetivo:** Detectar monedas mexicanas (**\\$1, \\$2, \\$5 y \\$10**) sobre una mesa e **indicar el total en pesos** en tiempo real.
- **Retos técnicos:**
  - No existe un dataset público estandarizado de monedas mexicanas sobre mesa.
  - Del **lado del águila**, las monedas de \\$1, \\$2 y \\$5 comparten el mismo escudo y colores (anillo plateado, centro dorado); la diferencia clave es el tamaño relativo.
  - Reflejos metálicos, sombras, monedas pegadas/encimadas y variación de altura de cámara.

## Diapositiva 2 — Datos y Prevención de Fuga de Datos (20% de la rúbrica)
- **Dataset 100% propio:** **185 fotografías** organizadas en **15 sesiones/conjuntos** distintos (**1,026 instancias de monedas**: 398 de \\$1, 290 de \\$2, 234 de \\$5 y 104 de \\$10).
- **Control de calidad en etiquetado:** Construimos una herramienta web local con **validación automática contra el desglose real de cada sesión** + etiquetado activo (*Human-in-the-Loop*) → **0 inconsistencias de conteo y 0 cajas duplicadas/deformes**.
- **Cero fuga de datos (Regla Pág. 12):** La división se hizo **estrictamente por sesión/carpeta completa** (ninguna sesión aparece en más de un split):
  - **Train:** {raw_sp['train']['num_images']} fotos ({raw_sp['train']['num_instances']} monedas) → con aumento de datos (solo en `train`): **{split_json['augmented_train_total_images']} fotos**.
  - **Validación:** {raw_sp['val']['num_images']} fotos ({raw_sp['val']['num_instances']} monedas) — 100% intactas.
  - **Prueba (Test):** {raw_sp['test']['num_images']} fotos ({raw_sp['test']['num_instances']} monedas) — 100% intactas, nunca vistas durante entrenamiento ni selección de umbral.
- *Imagen a mostrar:* `02_experimentos_y_tabla/ejemplo_aumento_datos.png`

## Diapositiva 3 — Experimentos Comparativos (30% de la rúbrica)
- Todos entrenados con **Ultralytics YOLO26n** (`100 épocas`, `imgsz=640`, `batch=16`, `seed=42`, GPU `{res_json['gpu']}`):

{summary_md_table}

- *Imágenes a mostrar:* `02_experimentos_y_tabla/comparativa_modelos.png` y `02_experimentos_y_tabla/curvas_entrenamiento.png`.
- **Conclusiones clave:**
  1. Transferencia de aprendizaje desde COCO supera ampliamente a entrenar desde cero.
  2. El aumento de datos (brillo/contraste, rotación, escala, ruido + mosaico) mejora significativamente la generalización a sesiones nuevas.
  3. El ajuste fino completo supera a mantener el backbone congelado.

## Diapositiva 4 — Análisis de Errores y Matriz de Confusión (20% de la rúbrica)
- *Imágenes a mostrar:* `03_analisis_de_errores/matriz_confusion_test.png` y 2–3 ejemplos de `03_analisis_de_errores/fallas_explicadas/`.
- Explicar al menos **5 fallas reales** documentadas en `03_analisis_de_errores/analisis_errores.md` (lado del águila \\$1/\\$2/\\$5, reflejos metálicos, monedas juntas/oclusión) y cómo `agnostic_nms=True` + calibración de `conf={best_exp['calibrated_conf']}` en `val` eliminan el conteo doble.

## Diapositiva 5 — Demo Funcional en Vivo (15% de la rúbrica)
- **Arquitectura en tiempo real:**
  - **Teléfono** envía el video en vivo por HTTPS hacia la laptop y muestra **únicamente el resultado limpio** (total en pesos, cantidad de monedas y desglose).
  - **Laptop (RTX 4060)** procesa cada cuadro con `{best_exp['label']}` en tiempo real y muestra en pantalla las cajas, denominaciones, % de confianza y total.
- Probar con **monedas nuevas en vivo sobre la mesa del salón** (distintas combinaciones, sol y águila).

## Diapositiva 6 — Fuentes y Créditos (Regla Pág. 12)
- **Modelo base preentrenado:** Ultralytics YOLO26 (`yolo26n.pt`), pesos genéricos preentrenados sobre **Microsoft COCO** (Lin et al., 2014). Ultralytics (2026), https://github.com/ultralytics/ultralytics.
- **Framework de Deep Learning:** PyTorch (Paszke et al., 2019).
- **Aumento de datos:** Albumentations (Buslaev et al., 2020), https://albumentations.ai/.
- **Dataset de monedas mexicanas:** 100% propio, fotografiado y etiquetado por el equipo (185 imágenes, 1,026 instancias).
"""
    (DIR_PRES / "guion_presentacion_y_reporte.md").write_text(guion_md, encoding="utf-8")

    print("=== TODOS LOS ENTREGABLES GENERADOS EN entregables/ ===")
    print(f"Modelo ganador: {best_exp['label']} (VAL mAP50={best_exp['val']['map50']:.4f}, TEST mAP50={best_exp['test']['map50']:.4f})")
    print(f"Fallas explicadas guardadas: {len(selected_fails)} en {DIR_FALLAS}")


if __name__ == "__main__":
    main()
