"""Paso 1: Prepara el split limpio por sesión/carpeta (CERO fuga de datos),
genera la versión con aumento de datos (solo en train), guarda la muestra visual
de aumento de datos y empaqueta el ZIP listo para Google Colab.

Regla clave del proyecto (Pág. 12):
  "Separen entrenamiento, validación y prueba por objeto, persona o sesión de fotos,
   no foto por foto."

Por eso NINGUNA carpeta/sesión se comparte entre train, val y test.
"""

from __future__ import annotations

import json
import random
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import albumentations as A
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
MONEDAS_DIR = PROJECT_DIR / "monedas"
LABELS_DIR = PROJECT_DIR / "MiniApp_Local" / "labels"

DATASET_RAW_DIR = PROJECT_DIR / "dataset_yolo"
DATASET_AUG_DIR = PROJECT_DIR / "dataset_yolo_aug"
ENTREGABLES_DIR = PROJECT_DIR / "entregables"

CLASS_NAMES = ["1_peso", "2_pesos", "5_pesos", "10_pesos"]
CLASS_LABELS = ["$1", "$2", "$5", "$10"]
CLASS_COLORS = [(238, 211, 34), (128, 222, 74), (36, 191, 251), (249, 121, 232)]  # BGR

# Partición 100% por sesión/carpeta (cero traslape de sesiones entre splits)
# Balanceada por denominación (~70% train / ~15% val / ~15% test en las 4 clases, incluido $10)
SPLIT_FOLDERS: dict[str, list[str]] = {
    "train": [
        "1",
        "2",
        "5",
        "10",
        "13_1_1_1_1_2_2_5",
        "20_5_5_5_2_2_1",
        "28_10_10_5_2_1",
        "31_1_1_1_1_1_2_2_2_5_5_10",
    ],
    "val": [
        "10_1_1_1_2_5",
        "50_10_10_10_5_5_2_2_2_2_1_1",
        "24_10_5_2_2_2_2_1",
    ],
    "test": [
        "18_10_5_2_1",
        "24_5_5_2_2_2_2_1_1_1_1_1_1",
        "8_5_2_1",
        "40_10_10_5_5_2_2_2_2_1_1",
    ],
}


def read_yolo_labels(txt_path: Path) -> tuple[list[list[float]], list[int]]:
    bboxes: list[list[float]] = []
    class_ids: list[int] = []
    if not txt_path.exists():
        return bboxes, class_ids
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        cx, cy, w, h = map(float, parts[1:5])
        # Clip suave para evitar errores de redondeo en Albumentations
        x1 = max(0.0, cx - w / 2)
        y1 = max(0.0, cy - h / 2)
        x2 = min(1.0, cx + w / 2)
        y2 = min(1.0, cy + h / 2)
        nw = x2 - x1
        nh = y2 - y1
        if nw > 1e-4 and nh > 1e-4:
            bboxes.append([(x1 + x2) / 2, (y1 + y2) / 2, nw, nh])
            class_ids.append(cid)
    return bboxes, class_ids


def write_yolo_labels(txt_path: Path, bboxes: list[list[float]], class_ids: list[int]) -> None:
    lines = [
        f"{int(cid)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
        for (cx, cy, w, h), cid in zip(bboxes, class_ids)
    ]
    txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_data_yaml(dataset_dir: Path) -> Path:
    yaml_path = dataset_dir / "data.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {dataset_dir.resolve().as_posix()}",
                "train: images/train",
                "val: images/val",
                "test: images/test",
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
    return yaml_path


def make_augmenter() -> A.Compose:
    """Transformaciones realistas sobre la matriz de píxeles para monedas en mesa."""
    return A.Compose(
        [
            A.RandomRotate90(p=0.5),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Affine(
                scale=(0.82, 1.16),
                translate_percent=(-0.06, 0.06),
                rotate=(-30, 30),
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.85,
            ),
            A.RandomBrightnessContrast(brightness_limit=0.28, contrast_limit=0.28, p=0.85),
            A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=22, val_shift_limit=22, p=0.6),
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                    A.GaussNoise(std_range=(0.01, 0.04), p=1.0),
                    A.Sharpen(alpha=(0.1, 0.3), p=1.0),
                ],
                p=0.45,
            ),
        ],
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_labels"],
            min_visibility=0.65,
            clip=True,
        ),
    )


def draw_boxes_rgb(img_rgb: np.ndarray, bboxes: list[list[float]], cids: list[int]) -> np.ndarray:
    vis = img_rgb.copy()
    h, w = vis.shape[:2]
    for (cx, cy, bw, bh), cid in zip(bboxes, cids):
        x1 = int((cx - bw / 2) * w)
        y1 = int((cy - bh / 2) * h)
        x2 = int((cx + bw / 2) * w)
        y2 = int((cy + bh / 2) * h)
        bgr = CLASS_COLORS[int(cid)]
        rgb = (bgr[2], bgr[1], bgr[0])
        cv2.rectangle(vis, (x1, y1), (x2, y2), rgb, max(2, w // 250))
        cv2.putText(
            vis,
            CLASS_LABELS[int(cid)],
            (x1, max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.6, w / 1400),
            rgb,
            max(2, w // 450),
            cv2.LINE_AA,
        )
    return vis


def main() -> None:
    random.seed(42)
    np.random.seed(42)

    # Verificar que todas las carpetas de monedas/ están cubiertas exactamente una vez
    actual_folders = sorted(d.name for d in MONEDAS_DIR.iterdir() if d.is_dir())
    assigned = [f for fs in SPLIT_FOLDERS.values() for f in fs]
    assert len(assigned) == len(set(assigned)), "Hay carpetas duplicadas entre splits!"
    assert set(assigned) == set(actual_folders), f"Mismatch carpetas: {set(actual_folders) ^ set(assigned)}"

    # Crear directorios entregables
    for sub in [
        "01_notebook_colab",
        "02_experimentos_y_tabla/modelos_pesos",
        "03_analisis_de_errores/fallas_explicadas",
        "04_presentacion_y_reporte",
    ]:
        (ENTREGABLES_DIR / sub).mkdir(parents=True, exist_ok=True)

    # Limpiar datasets previos
    for d in (DATASET_RAW_DIR, DATASET_AUG_DIR):
        if d.exists():
            shutil.rmtree(d)
        for split in ("train", "val", "test"):
            (d / "images" / split).mkdir(parents=True, exist_ok=True)
            (d / "labels" / split).mkdir(parents=True, exist_ok=True)

    split_stats: dict[str, dict] = {}
    train_pairs_for_aug: list[tuple[Path, Path, str]] = []

    for split, folders in SPLIT_FOLDERS.items():
        img_count = 0
        cls_counter: Counter[int] = Counter()

        for folder in folders:
            img_files = sorted((MONEDAS_DIR / folder).glob("*.jpeg"))
            for img_path in img_files:
                lbl_path = (LABELS_DIR / folder / img_path.name).with_suffix(".txt")
                assert lbl_path.exists(), f"Falta etiqueta para {img_path}"
                bboxes, cids = read_yolo_labels(lbl_path)
                assert len(bboxes) > 0, f"Etiqueta vacía en {lbl_path}"

                # Nombre único y limpio sin espacios ni paréntesis problemáticos
                clean_stem = f"{folder}__{img_path.stem}".replace("(", "_").replace(")", "").replace(" ", "_")

                # Copiar a dataset_yolo y dataset_yolo_aug (originales)
                for target_root in (DATASET_RAW_DIR, DATASET_AUG_DIR):
                    dst_img = target_root / "images" / split / f"{clean_stem}.jpeg"
                    dst_lbl = target_root / "labels" / split / f"{clean_stem}.txt"
                    shutil.copy2(img_path, dst_img)
                    write_yolo_labels(dst_lbl, bboxes, cids)

                if split == "train":
                    train_pairs_for_aug.append((img_path, lbl_path, clean_stem))

                img_count += 1
                cls_counter.update(cids)

        split_stats[split] = {
            "folders": folders,
            "num_images": img_count,
            "num_instances": sum(cls_counter.values()),
            "per_class": {CLASS_NAMES[k]: cls_counter.get(k, 0) for k in range(4)},
        }

    # Generar variantes aumentadas (3x total = 1 original + 2 aumentadas) SOLO en dataset_yolo_aug/train
    augmenter = make_augmenter()
    aug_created = 0
    aug_cls_counter: Counter[int] = Counter()
    sample_vis_data = None

    for img_path, lbl_path, clean_stem in train_pairs_for_aug:
        data = np.fromfile(str(img_path), dtype=np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        bboxes, cids = read_yolo_labels(lbl_path)

        variants_for_fig = []
        for v in range(1, 3):  # 2 variantes por imagen original de train
            for _attempt in range(5):
                out = augmenter(image=rgb, bboxes=bboxes, class_labels=cids)
                if len(out["bboxes"]) >= max(1, int(len(bboxes) * 0.8)):
                    aug_rgb = out["image"]
                    aug_boxes = [list(b) for b in out["bboxes"]]
                    aug_cids = [int(c) for c in out["class_labels"]]
                    aug_bgr = cv2.cvtColor(aug_rgb, cv2.COLOR_RGB2BGR)
                    dst_img = DATASET_AUG_DIR / "images" / "train" / f"{clean_stem}_aug{v}.jpeg"
                    dst_lbl = DATASET_AUG_DIR / "labels" / "train" / f"{clean_stem}_aug{v}.txt"
                    cv2.imencode(".jpeg", aug_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(str(dst_img))
                    write_yolo_labels(dst_lbl, aug_boxes, aug_cids)
                    aug_created += 1
                    aug_cls_counter.update(aug_cids)
                    variants_for_fig.append((aug_rgb, aug_boxes, aug_cids))
                    break

        # Elegir una imagen rica de conjunto (ej. 28_10_10_5_2_1) para la figura ilustrativa
        if sample_vis_data is None and clean_stem.startswith("28_10_10_5_2_1__") and len(variants_for_fig) == 2:
            # Generar una 3ra solo para visualización (4 paneles: original + 3 variantes)
            out3 = augmenter(image=rgb, bboxes=bboxes, class_labels=cids)
            variants_for_fig.append((out3["image"], [list(b) for b in out3["bboxes"]], [int(c) for c in out3["class_labels"]]))
            sample_vis_data = (rgb, bboxes, cids, variants_for_fig)

    write_data_yaml(DATASET_RAW_DIR)
    write_data_yaml(DATASET_AUG_DIR)

    # Guardar figura ilustrativa del tratamiento de imagen (Data Augmentation)
    if sample_vis_data is not None:
        orig_rgb, orig_boxes, orig_cids, vars_list = sample_vis_data
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
        panels = [("Original (sin aumento)", orig_rgb, orig_boxes, orig_cids)] + [
            (f"Variante aumentada #{i + 1}", im, bx, cl) for i, (im, bx, cl) in enumerate(vars_list)
        ]
        for ax, (title, im, bx, cl) in zip(axes, panels):
            ax.imshow(draw_boxes_rgb(im, bx, cl))
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.axis("off")
        plt.suptitle(
            "Tratamiento de Imagen / Aumento de Datos aplicado SOLO al conjunto de entrenamiento (Train)",
            fontsize=13,
            fontweight="bold",
        )
        plt.tight_layout()
        fig.savefig(ENTREGABLES_DIR / "02_experimentos_y_tabla" / "ejemplo_aumento_datos.png", dpi=160)
        plt.close(fig)

    # Empaquetar dataset_yolo limpio (con data.yaml relativo para Colab) en entregables/01_notebook_colab/dataset_monedas_yolo.zip
    zip_path = ENTREGABLES_DIR / "01_notebook_colab" / "dataset_monedas_yolo.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(DATASET_RAW_DIR.rglob("*")):
            if file_path.is_file():
                rel = file_path.relative_to(DATASET_RAW_DIR).as_posix()
                if rel == "data.yaml":
                    colab_yaml = "\n".join(
                        [
                            "path: /content/dataset_monedas_yolo",
                            "train: images/train",
                            "val: images/val",
                            "test: images/test",
                            "names:",
                            "  0: 1_peso",
                            "  1: 2_pesos",
                            "  2: 5_pesos",
                            "  3: 10_pesos",
                            "",
                        ]
                    )
                    zf.writestr("dataset_monedas_yolo/data.yaml", colab_yaml)
                else:
                    zf.write(file_path, arcname=f"dataset_monedas_yolo/{rel}")

    resumen = {
        "split_strategy": "Separación estricta por sesión/carpeta (0 sesiones compartidas entre train, val y test)",
        "raw_splits": split_stats,
        "augmented_train_extra_images": aug_created,
        "augmented_train_total_images": split_stats["train"]["num_images"] + aug_created,
        "augmented_train_extra_instances": {CLASS_NAMES[k]: aug_cls_counter.get(k, 0) for k in range(4)},
        "colab_zip_mb": round(zip_path.stat().st_size / (1024 * 1024), 2),
    }
    (ENTREGABLES_DIR / "02_experimentos_y_tabla" / "resumen_split.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== SPLIT SIN FUGA PREPARADO EXITOSAMENTE ===")
    for sp, st in split_stats.items():
        print(f"  {sp:5s}: {st['num_images']:3d} imgs | {st['num_instances']:4d} monedas | {st['per_class']}")
    print(f"  train_aug: {resumen['augmented_train_total_images']} imgs (+{aug_created} variantes offline Albumentations)")
    print(f"  Colab ZIP: {zip_path} ({resumen['colab_zip_mb']} MB)")


if __name__ == "__main__":
    main()
