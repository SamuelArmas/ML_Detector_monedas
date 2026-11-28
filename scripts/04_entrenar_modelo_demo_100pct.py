"""Entrena el modelo de producción para la demo en vivo usando el 100% de las
185 imágenes etiquetadas (fondo claro + fondo negro de fibra de carbono)
con aumento de datos fuerte (Albumentations 3x + YOLO online augmentations)
para máxima generalización en cualquier mesa sin modificar `entregables/`.

Guarda los pesos en: demo_en_vivo/modelos/modelo_demo_100pct.pt
"""

from __future__ import annotations

import random
import shutil
import time
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent.parent
MONEDAS_DIR = PROJECT_DIR / "monedas"
LABELS_DIR = PROJECT_DIR / "MiniApp_Local" / "labels"
WORK_DATASET = PROJECT_DIR / "dataset_demo_100pct"
OUT_MODEL_PATH = PROJECT_DIR / "demo_en_vivo" / "modelos" / "modelo_demo_100pct.pt"


def read_yolo(txt_path: Path) -> tuple[list[list[float]], list[int]]:
    bboxes, cids = [], []
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        cx, cy, w, h = map(float, parts[1:5])
        x1, y1 = max(0.0, cx - w / 2), max(0.0, cy - h / 2)
        x2, y2 = min(1.0, cx + w / 2), min(1.0, cy + h / 2)
        nw, nh = x2 - x1, y2 - y1
        if nw > 1e-4 and nh > 1e-4:
            bboxes.append([(x1 + x2) / 2, (y1 + y2) / 2, nw, nh])
            cids.append(cid)
    return bboxes, cids


def write_yolo(txt_path: Path, bboxes: list[list[float]], cids: list[int]) -> None:
    lines = [f"{int(c)} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}" for b, c in zip(bboxes, cids)]
    txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> None:
    random.seed(42)
    np.random.seed(42)

    if WORK_DATASET.exists():
        shutil.rmtree(WORK_DATASET)
    for sp in ("train", "val"):
        (WORK_DATASET / "images" / sp).mkdir(parents=True, exist_ok=True)
        (WORK_DATASET / "labels" / sp).mkdir(parents=True, exist_ok=True)

    augmenter = A.Compose(
        [
            A.RandomRotate90(p=0.5),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Affine(
                scale=(0.80, 1.18),
                translate_percent=(-0.06, 0.06),
                rotate=(-35, 35),
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.85,
            ),
            A.RandomBrightnessContrast(brightness_limit=0.30, contrast_limit=0.30, p=0.85),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=24, val_shift_limit=24, p=0.65),
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                    A.GaussNoise(std_range=(0.01, 0.04), p=1.0),
                    A.Sharpen(alpha=(0.1, 0.3), p=1.0),
                ],
                p=0.45,
            ),
        ],
        bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"], min_visibility=0.65, clip=True),
    )

    all_imgs = sorted(MONEDAS_DIR.rglob("*.jpeg"))
    print(f"Preparando dataset 100% ({len(all_imgs)} imágenes originales, fondo claro + oscuro)...")

    total_train = 0
    for idx, img_path in enumerate(all_imgs):
        folder = img_path.parent.name
        lbl_path = (LABELS_DIR / folder / img_path.name).with_suffix(".txt")
        bboxes, cids = read_yolo(lbl_path)
        stem = f"{folder}__{img_path.stem}".replace("(", "_").replace(")", "").replace(" ", "_")

        # Original en train (y 1 de cada 6 también en val solo como monitor interno de Ultralytics)
        shutil.copy2(img_path, WORK_DATASET / "images" / "train" / f"{stem}.jpeg")
        write_yolo(WORK_DATASET / "labels" / "train" / f"{stem}.txt", bboxes, cids)
        total_train += 1

        if idx % 6 == 0:
            shutil.copy2(img_path, WORK_DATASET / "images" / "val" / f"{stem}.jpeg")
            write_yolo(WORK_DATASET / "labels" / "val" / f"{stem}.txt", bboxes, cids)

        # 2 variantes aumentadas por imagen original (extra: +1 variante extra para las de fondo oscuro para balancear superficies!)
        data = np.fromfile(str(img_path), dtype=np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        border = np.concatenate([bgr[0, :], bgr[-1, :], bgr[:, 0], bgr[:, -1]], axis=0)
        is_dark = float(border.mean()) < 120.0
        n_vars = 4 if is_dark else 2  # Sobremuestreo suave del fondo oscuro (23 -> 115) para equilibrar ambos fondos

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for v in range(1, n_vars + 1):
            for _ in range(5):
                out = augmenter(image=rgb, bboxes=bboxes, class_labels=cids)
                if len(out["bboxes"]) >= max(1, int(len(bboxes) * 0.8)):
                    aug_bgr = cv2.cvtColor(out["image"], cv2.COLOR_RGB2BGR)
                    cv2.imencode(".jpeg", aug_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(
                        str(WORK_DATASET / "images" / "train" / f"{stem}_aug{v}.jpeg")
                    )
                    write_yolo(
                        WORK_DATASET / "labels" / "train" / f"{stem}_aug{v}.txt",
                        [list(b) for b in out["bboxes"]],
                        [int(c) for c in out["class_labels"]],
                    )
                    total_train += 1
                    break

    yaml_path = WORK_DATASET / "data.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {WORK_DATASET.resolve().as_posix()}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: 1_peso",
                "  1: 2_pesos",
                "  2: 5_pesos",
                "  3: 10_pesos",
                "",
            ]
        ),
        encoding="utf-8",
    )

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Dataset 100% listo: {total_train} imágenes en train. Entrenando YOLO26n (85 épocas) en {device}...")

    t0 = time.perf_counter()
    model = YOLO("yolo26n.pt")
    res = model.train(
        data=str(yaml_path),
        epochs=85,
        imgsz=640,
        batch=16,
        seed=42,
        deterministic=True,
        patience=0,
        device=device,
        workers=0,
        cache="ram",
        hsv_h=0.015,
        hsv_s=0.45,
        hsv_v=0.35,
        degrees=15.0,
        translate=0.08,
        scale=0.35,
        flipud=0.5,
        fliplr=0.5,
        mosaic=0.8,
        erasing=0.1,
        close_mosaic=15,
        project=str(PROJECT_DIR / "runs_experimentos"),
        name="demo_produccion_100pct",
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    dt = round(time.perf_counter() - t0, 1)

    best_pt = Path(res.save_dir) / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = Path(res.save_dir) / "weights" / "last.pt"

    OUT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, OUT_MODEL_PATH)
    print(f"=== MODELO DEMO 100% LISTO EN {dt}s -> {OUT_MODEL_PATH} ===")


if __name__ == "__main__":
    main()
