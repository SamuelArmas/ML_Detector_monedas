"""Paso 2: Ejecuta los 5 experimentos comparativos con Ultralytics YOLO26 (yolo26n)
en tu RTX 4060 bajo condiciones 100% comparables (misma semilla, misma partición
por sesión sin fuga, mismo imgsz=640, batch=16, 100 épocas).

Experimentos:
  1. exp1_desde_cero_sin_aug        : yolo26n.yaml (pesos aleatorios) sin aumento
  2. exp2_desde_cero_con_aug        : yolo26n.yaml (pesos aleatorios) con aumento
  3. exp3_preentrenado_sin_aug      : yolo26n.pt   (COCO) sin aumento
  4. exp4_transfer_congelado_con_aug: yolo26n.pt   (backbone congelado, freeze=10) con aumento
  5. exp5_ajuste_fino_con_aug       : yolo26n.pt   (ajuste fino completo) con aumento

Evalúa cada modelo en VALIDACIÓN y PRUEBA (mAP@50, mAP@50-95, Precision, Recall, F1)
y mide la exactitud real del contador de pesos (MAE en pesos y % de fotos con suma exacta),
calibrando el umbral de confianza en `val` y evaluando sin sesgo en `test`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_RAW_YAML = PROJECT_DIR / "dataset_yolo" / "data.yaml"
DATASET_AUG_YAML = PROJECT_DIR / "dataset_yolo_aug" / "data.yaml"
RUNS_DIR = PROJECT_DIR / "runs_experimentos"
OUT_DIR = PROJECT_DIR / "entregables" / "02_experimentos_y_tabla"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_VALUES = {0: 1, 1: 2, 2: 5, 3: 10}

NO_AUG_KWARGS: dict[str, Any] = {
    "hsv_h": 0.0,
    "hsv_s": 0.0,
    "hsv_v": 0.0,
    "degrees": 0.0,
    "translate": 0.0,
    "scale": 0.0,
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.0,
    "fliplr": 0.0,
    "bgr": 0.0,
    "mosaic": 0.0,
    "mixup": 0.0,
    "cutmix": 0.0,
    "copy_paste": 0.0,
    "erasing": 0.0,
    "auto_augment": None,
}

WITH_AUG_KWARGS: dict[str, Any] = {
    "hsv_h": 0.015,
    "hsv_s": 0.45,
    "hsv_v": 0.35,
    "degrees": 15.0,
    "translate": 0.08,
    "scale": 0.35,
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.5,
    "fliplr": 0.5,
    "mosaic": 0.8,
    "mixup": 0.0,
    "copy_paste": 0.0,
    "erasing": 0.1,
    "close_mosaic": 15,
}

EXPERIMENTS = [
    {
        "id": "exp1_desde_cero_sin_aug",
        "label": "YOLO26n desde cero (sin aumento)",
        "weights": "yolo26n.yaml",
        "data_yaml": DATASET_RAW_YAML,
        "pretrained_flag": False,
        "augmentation": False,
        "freeze": 0,
        "extra_kwargs": NO_AUG_KWARGS,
    },
    {
        "id": "exp2_desde_cero_con_aug",
        "label": "YOLO26n desde cero (con aumento)",
        "weights": "yolo26n.yaml",
        "data_yaml": DATASET_AUG_YAML,
        "pretrained_flag": False,
        "augmentation": True,
        "freeze": 0,
        "extra_kwargs": WITH_AUG_KWARGS,
    },
    {
        "id": "exp3_preentrenado_sin_aug",
        "label": "YOLO26n preentrenado COCO (sin aumento)",
        "weights": "yolo26n.pt",
        "data_yaml": DATASET_RAW_YAML,
        "pretrained_flag": True,
        "augmentation": False,
        "freeze": 0,
        "extra_kwargs": NO_AUG_KWARGS,
    },
    {
        "id": "exp4_transfer_congelado_con_aug",
        "label": "YOLO26n transferencia congelada (con aumento)",
        "weights": "yolo26n.pt",
        "data_yaml": DATASET_AUG_YAML,
        "pretrained_flag": True,
        "augmentation": True,
        "freeze": 10,
        "extra_kwargs": WITH_AUG_KWARGS,
    },
    {
        "id": "exp5_ajuste_fino_con_aug",
        "label": "YOLO26n ajuste fino completo (con aumento)",
        "weights": "yolo26n.pt",
        "data_yaml": DATASET_AUG_YAML,
        "pretrained_flag": True,
        "augmentation": True,
        "freeze": 0,
        "extra_kwargs": WITH_AUG_KWARGS,
    },
]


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
    """Asegura que una misma moneda física nunca se cuente dos veces con distinta clase."""
    if len(confs) == 0:
        return xyxy, cls_ids, confs
    order = np.argsort(-confs)
    keep: list[int] = []
    for idx in order:
        if all(iou_xyxy(xyxy[idx], xyxy[k]) < iou_thr for k in keep):
            keep.append(int(idx))
    return xyxy[keep], cls_ids[keep], confs[keep]


def eval_counting_on_split(
    model: YOLO, split: str, conf_thr: float, device: int | str
) -> dict[str, Any]:
    img_dir = PROJECT_DIR / "dataset_yolo" / "images" / split
    lbl_dir = PROJECT_DIR / "dataset_yolo" / "labels" / split
    img_paths = sorted(img_dir.glob("*.jpeg"))

    abs_errors: list[int] = []
    exact_matches = 0
    total_gt_coins = 0
    total_pred_coins = 0

    for img_path in img_paths:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        gt_cls = [
            int(float(line.split()[0]))
            for line in lbl_path.read_text(encoding="utf-8").splitlines()
            if len(line.split()) >= 5
        ]
        gt_pesos = sum(CLASS_VALUES[c] for c in gt_cls)
        total_gt_coins += len(gt_cls)

        preds = model.predict(
            source=str(img_path),
            imgsz=640,
            conf=conf_thr,
            iou=0.50,
            agnostic_nms=True,
            device=device,
            verbose=False,
        )
        pred_cls: list[int] = []
        if preds and preds[0].boxes is not None and len(preds[0].boxes) > 0:
            b = preds[0].boxes
            xyxy = b.xyxy.cpu().numpy()
            cids = b.cls.cpu().numpy().astype(int)
            confs = b.conf.cpu().numpy()
            _, cids, _ = dedupe_class_agnostic(xyxy, cids, confs, iou_thr=0.50)
            pred_cls = cids.tolist()

        pred_pesos = sum(CLASS_VALUES[c] for c in pred_cls)
        total_pred_coins += len(pred_cls)
        err = abs(pred_pesos - gt_pesos)
        abs_errors.append(err)
        if err == 0:
            exact_matches += 1

    n = len(img_paths)
    return {
        "conf_thr": conf_thr,
        "num_images": n,
        "exact_match_count": exact_matches,
        "exact_match_pct": round(100.0 * exact_matches / max(n, 1), 2),
        "mae_pesos": round(float(np.mean(abs_errors)) if abs_errors else 0.0, 3),
        "max_error_pesos": int(max(abs_errors)) if abs_errors else 0,
        "total_gt_coins": total_gt_coins,
        "total_pred_coins": total_pred_coins,
    }


def calibrate_conf_on_val(model: YOLO, device: int | str) -> float:
    """Busca el mejor umbral de confianza exclusivamente en `val` (sin tocar `test`)."""
    best_conf = 0.45
    best_score = (-1.0, -9999.0)
    for conf in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
        res = eval_counting_on_split(model, "val", conf, device)
        score = (res["exact_match_pct"], -res["mae_pesos"])
        if score > best_score:
            best_score = score
            best_conf = conf
    return best_conf


def extract_val_metrics(val_res: Any) -> dict[str, Any]:
    box = val_res.box
    p = float(box.mp)
    r = float(box.mr)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    per_class_ap50 = {}
    if hasattr(box, "ap50") and box.ap50 is not None:
        names = ["1_peso", "2_pesos", "5_pesos", "10_pesos"]
        for idx, ap in enumerate(box.ap50):
            if idx < len(names):
                per_class_ap50[names[idx]] = round(float(ap), 4)
    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "per_class_ap50": per_class_ap50,
    }


def main() -> None:
    device: int | str = 0 if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== ENTRENANDO 5 EXPERIMENTOS EN: {gpu_name} ===")

    EPOCHS = 100
    IMG_SIZE = 640
    BATCH = 16
    SEED = 42

    all_results: list[dict[str, Any]] = []

    for cfg in EXPERIMENTS:
        exp_id = cfg["id"]
        print(f"\n{'=' * 70}\n>>> Iniciando {exp_id}: {cfg['label']}\n{'=' * 70}")

        model = YOLO(cfg["weights"])
        t0 = time.perf_counter()
        train_res = model.train(
            data=str(cfg["data_yaml"]),
            epochs=EPOCHS,
            imgsz=IMG_SIZE,
            batch=BATCH,
            seed=SEED,
            deterministic=True,
            patience=0,  # 100 épocas exactas en todos para comparación justa
            device=device,
            workers=0,
            cache="ram",
            freeze=cfg["freeze"] if cfg["freeze"] > 0 else None,
            project=str(RUNS_DIR),
            name=exp_id,
            exist_ok=True,
            plots=True,
            verbose=False,
            **cfg["extra_kwargs"],
        )
        train_seconds = round(time.perf_counter() - t0, 1)

        save_dir = Path(train_res.save_dir)
        best_pt = save_dir / "weights" / "best.pt"
        if not best_pt.exists():
            best_pt = save_dir / "weights" / "last.pt"

        eval_model = YOLO(str(best_pt))

        # Evaluar SIEMPRE sobre el dataset limpio original (val y test intactos)
        val_res = eval_model.val(
            data=str(DATASET_RAW_YAML),
            split="val",
            imgsz=IMG_SIZE,
            batch=BATCH,
            device=device,
            workers=0,
            plots=True,
            project=str(RUNS_DIR / "eval_val"),
            name=exp_id,
            exist_ok=True,
            verbose=False,
        )
        test_res = eval_model.val(
            data=str(DATASET_RAW_YAML),
            split="test",
            imgsz=IMG_SIZE,
            batch=BATCH,
            device=device,
            workers=0,
            plots=True,
            project=str(RUNS_DIR / "eval_test"),
            name=exp_id,
            exist_ok=True,
            verbose=False,
        )

        best_conf = calibrate_conf_on_val(eval_model, device)
        counting_val = eval_counting_on_split(eval_model, "val", best_conf, device)
        counting_test = eval_counting_on_split(eval_model, "test", best_conf, device)

        val_m = extract_val_metrics(val_res)
        test_m = extract_val_metrics(test_res)

        record = {
            "id": exp_id,
            "label": cfg["label"],
            "architecture": "YOLO26n",
            "pretrained": cfg["pretrained_flag"],
            "freeze_layers": cfg["freeze"],
            "augmentation": cfg["augmentation"],
            "epochs": EPOCHS,
            "imgsz": IMG_SIZE,
            "batch": BATCH,
            "seed": SEED,
            "train_seconds": train_seconds,
            "best_weights": str(best_pt.relative_to(PROJECT_DIR).as_posix()),
            "results_csv": str((save_dir / "results.csv").relative_to(PROJECT_DIR).as_posix()),
            "val": val_m,
            "test": test_m,
            "calibrated_conf": best_conf,
            "counting_val": counting_val,
            "counting_test": counting_test,
        }
        all_results.append(record)

        print(
            f"[OK] {exp_id} ({train_seconds}s) | "
            f"VAL mAP50={val_m['map50']:.4f} | TEST mAP50={test_m['map50']:.4f} | "
            f"TEST Exacto={counting_test['exact_match_pct']:.1f}% (MAE=${counting_test['mae_pesos']:.2f})"
        )

        # Guardar progreso incremental tras cada experimento
        (OUT_DIR / "resultados_experimentos.json").write_text(
            json.dumps(
                {
                    "gpu": gpu_name,
                    "hyperparameters": {"epochs": EPOCHS, "imgsz": IMG_SIZE, "batch": BATCH, "seed": SEED},
                    "experiments": all_results,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    print("\n=== TODOS LOS EXPERIMENTOS TERMINADOS EXITOSAMENTE ===")


if __name__ == "__main__":
    main()
