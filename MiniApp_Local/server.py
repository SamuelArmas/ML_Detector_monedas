"""Backend FastAPI para la MiniApp Local de Etiquetado de Monedas Mexicanas.

Características:
- Lee las imágenes directamente desde ../monedas/ sin modificarlas.
- Interpreta automáticamente la nomenclatura de cada carpeta (ej. `1`, `10`,
  `28_10_10_5_2_1`) para validar en tiempo real cuántas monedas de cada
  denominación y qué total en pesos debe haber en cada foto.
- Guarda etiquetas en formato YOLO puro (.txt) en MiniApp_Local/labels/.
- Incluye:
  1. Sugeridor rápido OpenCV para fotos individuales (o detección de círculos).
  2. Auto-etiquetador inteligente con YOLO11n en tu RTX 4060: entrena rápido con
     las fotos ya verificadas y pre-etiqueta las pendientes para revisión.
"""

from __future__ import annotations

import json
import shutil
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
MONEDAS_DIR = PROJECT_DIR / "monedas"
LABELS_DIR = APP_DIR / "labels"
STATIC_DIR = APP_DIR / "static"
STATE_FILE = APP_DIR / "state.json"
AUTO_RUN_DIR = APP_DIR / "_autolabel_tmp"

LABELS_DIR.mkdir(parents=True, exist_ok=True)

EXTS_IMAGEN = {".jpeg", ".jpg", ".png", ".webp"}

CLASSES = [
    {"id": 0, "name": "1_peso", "value": 1, "label": "$1", "key": "1", "color": "#22d3ee"},
    {"id": 1, "name": "2_pesos", "value": 2, "label": "$2", "key": "2", "color": "#4ade80"},
    {"id": 2, "name": "5_pesos", "value": 5, "label": "$5", "key": "5", "color": "#fbbf24"},
    {"id": 3, "name": "10_pesos", "value": 10, "label": "$10", "key": "0", "color": "#e879f9"},
]
VALUE_TO_CLASS_ID = {c["value"]: c["id"] for c in CLASSES}
CLASS_ID_TO_VALUE = {c["id"]: c["value"] for c in CLASSES}

state_lock = threading.Lock()
autolabel_status: dict[str, Any] = {
    "running": False,
    "stage": "idle",
    "message": "",
    "progress": 0,
    "labeled_count": 0,
    "error": None,
}


def load_state() -> dict[str, Any]:
    with state_lock:
        if not STATE_FILE.exists():
            return {"images": {}}
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {"images": {}}


def save_state(data: dict[str, Any]) -> None:
    with state_lock:
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(STATE_FILE)


def parse_expected_from_folder(folder_name: str) -> dict[str, Any]:
    """Interpreta `1`, `2`, `5`, `10` o `28_10_10_5_2_1` en conteos esperados."""
    parts = folder_name.strip().split("_")
    nums: list[int] = []
    for p in parts:
        if p.isdigit():
            nums.append(int(p))
        else:
            return {"valid": False, "expected_total": None, "expected_counts": {}}

    if len(nums) == 1 and nums[0] in VALUE_TO_CLASS_ID:
        val = nums[0]
        return {
            "valid": True,
            "is_single": True,
            "expected_total": val,
            "expected_counts": {str(VALUE_TO_CLASS_ID[val]): 1},
            "expected_total_coins": 1,
        }

    if len(nums) >= 2:
        total = nums[0]
        coins = nums[1:]
        if all(c in VALUE_TO_CLASS_ID for c in coins):
            counts = Counter(str(VALUE_TO_CLASS_ID[c]) for c in coins)
            return {
                "valid": True,
                "is_single": False,
                "expected_total": total,
                "expected_counts": dict(counts),
                "expected_total_coins": len(coins),
            }

    return {"valid": False, "is_single": False, "expected_total": None, "expected_counts": {}, "expected_total_coins": 0}


def rel_to_image_path(rel_path: str) -> Path:
    safe = (MONEDAS_DIR / rel_path).resolve()
    if not str(safe).startswith(str(MONEDAS_DIR.resolve())) or not safe.is_file():
        raise HTTPException(status_code=404, detail="Imagen no encontrada")
    return safe


def rel_to_label_path(rel_path: str) -> Path:
    rel = Path(rel_path)
    return (LABELS_DIR / rel).with_suffix(".txt")


def read_yolo_boxes(label_path: Path) -> list[dict[str, Any]]:
    if not label_path.exists():
        return []
    boxes: list[dict[str, Any]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            cx, cy, w, h = map(float, parts[1:5])
            if cls_id in CLASS_ID_TO_VALUE and w > 0 and h > 0:
                boxes.append({"class_id": cls_id, "cx": cx, "cy": cy, "w": w, "h": h})
        except ValueError:
            continue
    return boxes


def write_yolo_boxes(label_path: Path, boxes: list[dict[str, Any]]) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{int(b['class_id'])} {b['cx']:.6f} {b['cy']:.6f} {b['w']:.6f} {b['h']:.6f}"
        for b in boxes
    ]
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def compute_match_status(
    boxes: list[dict[str, Any]],
    expected: dict[str, Any],
    meta: dict[str, Any],
) -> dict[str, Any]:
    actual_counts = Counter(str(b["class_id"]) for b in boxes)
    actual_total = sum(CLASS_ID_TO_VALUE[b["class_id"]] for b in boxes)
    verified = bool(meta.get("verified", False))
    source = meta.get("source", "none")

    matches_expected = False
    if expected.get("valid"):
        exp_counts = expected["expected_counts"]
        matches_expected = (
            all(actual_counts.get(str(cid), 0) == exp_counts.get(str(cid), 0) for cid in range(4))
            and actual_total == expected["expected_total"]
        )

    if len(boxes) == 0:
        status = "pendiente"
    elif source == "auto" and not verified:
        status = "auto_revisar"
    elif matches_expected and verified:
        status = "completa"
    elif matches_expected:
        status = "completa"
    else:
        status = "incompleta"

    return {
        "actual_counts": dict(actual_counts),
        "actual_total": actual_total,
        "box_count": len(boxes),
        "matches_expected": matches_expected,
        "verified": verified,
        "source": source,
        "status": status,
    }


def list_all_images() -> list[dict[str, Any]]:
    state = load_state()
    img_meta = state.get("images", {})
    items: list[dict[str, Any]] = []

    if not MONEDAS_DIR.exists():
        return items

    # Orden: primero carpetas individuales (1, 2, 5, 10), luego conjuntos ordenados
    folders = sorted(
        (d for d in MONEDAS_DIR.iterdir() if d.is_dir()),
        key=lambda d: (0 if d.name.isdigit() else 1, int(d.name) if d.name.isdigit() else 9999, d.name),
    )

    for folder in folders:
        expected = parse_expected_from_folder(folder.name)
        imgs = sorted(
            (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS_IMAGEN),
            key=lambda p: p.name.lower(),
        )
        for img_path in imgs:
            rel_path = img_path.relative_to(MONEDAS_DIR).as_posix()
            boxes = read_yolo_boxes(rel_to_label_path(rel_path))
            meta = img_meta.get(rel_path, {})
            summary = compute_match_status(boxes, expected, meta)
            items.append(
                {
                    "rel_path": rel_path,
                    "folder": folder.name,
                    "filename": img_path.name,
                    "expected": expected,
                    **summary,
                }
            )
    return items


class BoxItem(BaseModel):
    class_id: int = Field(ge=0, le=3)
    cx: float = Field(ge=0.0, le=1.0)
    cy: float = Field(ge=0.0, le=1.0)
    w: float = Field(gt=0.0, le=1.0)
    h: float = Field(gt=0.0, le=1.0)


class SaveLabelsRequest(BaseModel):
    boxes: list[BoxItem]
    verified: bool = True


class AutoLabelRequest(BaseModel):
    epochs: int = Field(default=35, ge=10, le=100)
    conf: float = Field(default=0.25, ge=0.05, le=0.9)


def propose_boxes_opencv(img_path: Path, expected: dict[str, Any]) -> list[dict[str, Any]]:
    """Propone cajas rápidas con OpenCV usando contraste contra el fondo + círculos."""
    data = np.fromfile(str(img_path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return []

    h_orig, w_orig = img.shape[:2]
    max_side = 800
    scale = min(1.0, max_side / max(h_orig, w_orig))
    small = cv2.resize(img, (int(w_orig * scale), int(h_orig * scale)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]

    # Estimar color de fondo en los bordes de la imagen (espacio Lab)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    border_pixels = np.concatenate(
        [lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]],
        axis=0,
    )
    bg_median = np.median(border_pixels, axis=0)
    dist = np.linalg.norm(lab - bg_median, axis=2)
    dist_u8 = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    blur = cv2.GaussianBlur(dist_u8, (9, 9), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = (sw * sh) * 0.004
    max_area = (sw * sh) * 0.75

    candidates: list[tuple[float, float, float, float, float]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = bw / max(bh, 1)
        if aspect < 0.65 or aspect > 1.55:
            continue
        # Puntaje por área y cercanía a cuadrado/círculo
        perim = cv2.arcLength(cnt, True)
        circ = (4 * np.pi * area) / max(perim * perim, 1e-5)
        score = area * min(circ, 1.0)
        pad_x = bw * 0.03
        pad_y = bh * 0.03
        x1 = max(0.0, x - pad_x)
        y1 = max(0.0, y - pad_y)
        x2 = min(float(sw), x + bw + pad_x)
        y2 = min(float(sh), y + bh + pad_y)
        cx = ((x1 + x2) / 2.0) / sw
        cy = ((y1 + y2) / 2.0) / sh
        nw = (x2 - x1) / sw
        nh = (y2 - y1) / sh
        candidates.append((score, cx, cy, nw, nh))

    candidates.sort(key=lambda t: t[0], reverse=True)

    # Si es foto individual, tomar la mejor candidata con su clase exacta
    if expected.get("is_single") and expected.get("expected_counts"):
        cls_id = int(next(iter(expected["expected_counts"].keys())))
        if candidates:
            _, cx, cy, nw, nh = candidates[0]
            return [{"class_id": cls_id, "cx": cx, "cy": cy, "w": nw, "h": nh}]
        return []

    # Si es conjunto, tomar hasta el número esperado de monedas y asignar clase por tamaño relativo
    exp_n = expected.get("expected_total_coins", 0) or len(candidates)
    selected = candidates[:exp_n]
    if not selected:
        return []

    # Expandir lista de clases esperadas ordenadas por tamaño aproximado ($1 < $2 < $5 < $10)
    expected_cls_list: list[int] = []
    for cid_str, cnt in sorted(expected.get("expected_counts", {}).items(), key=lambda kv: int(kv[0])):
        expected_cls_list.extend([int(cid_str)] * cnt)

    # Ordenar cajas por área ascendente para emparejar con denominaciones por tamaño
    selected_by_size = sorted(selected, key=lambda t: t[3] * t[4])
    results: list[dict[str, Any]] = []
    for i, (_, cx, cy, nw, nh) in enumerate(selected_by_size):
        cls_id = expected_cls_list[i] if i < len(expected_cls_list) else 0
        results.append({"class_id": cls_id, "cx": cx, "cy": cy, "w": nw, "h": nh})
    return results


def _run_autolabel_worker(epochs: int, conf: float) -> None:
    global autolabel_status
    try:
        import torch
        from ultralytics import YOLO

        autolabel_status.update(
            running=True,
            stage="preparing",
            message="Preparando imágenes verificadas para entrenar YOLO auxiliar...",
            progress=10,
            labeled_count=0,
            error=None,
        )

        items = list_all_images()
        verified_items = [it for it in items if it["verified"] and it["box_count"] > 0]
        target_items = [it for it in items if not it["verified"]]

        if len(verified_items) < 20:
            raise RuntimeError(
                f"Necesitas al menos 20 imágenes verificadas para auto-etiquetar (actualmente: {len(verified_items)})."
            )
        if not target_items:
            autolabel_status.update(
                running=False,
                stage="done",
                message="Todas las imágenes ya están verificadas.",
                progress=100,
                labeled_count=0,
            )
            return

        if AUTO_RUN_DIR.exists():
            shutil.rmtree(AUTO_RUN_DIR)

        train_img_dir = AUTO_RUN_DIR / "dataset" / "images" / "train"
        train_lbl_dir = AUTO_RUN_DIR / "dataset" / "labels" / "train"
        val_img_dir = AUTO_RUN_DIR / "dataset" / "images" / "val"
        val_lbl_dir = AUTO_RUN_DIR / "dataset" / "labels" / "val"
        for d in (train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir):
            d.mkdir(parents=True, exist_ok=True)

        # Usar todas en train y 15% también en val (solo es un modelo auxiliar para acelerar etiquetado)
        for idx, it in enumerate(verified_items):
            src_img = MONEDAS_DIR / it["rel_path"]
            src_lbl = rel_to_label_path(it["rel_path"])
            safe_stem = f"img_{idx:04d}"
            shutil.copy2(src_img, train_img_dir / f"{safe_stem}{src_img.suffix}")
            shutil.copy2(src_lbl, train_lbl_dir / f"{safe_stem}.txt")
            if idx % 6 == 0:
                shutil.copy2(src_img, val_img_dir / f"{safe_stem}{src_img.suffix}")
                shutil.copy2(src_lbl, val_lbl_dir / f"{safe_stem}.txt")

        yaml_path = AUTO_RUN_DIR / "dataset" / "data.yaml"
        yaml_path.write_text(
            "\n".join(
                [
                    f"path: {(AUTO_RUN_DIR / 'dataset').as_posix()}",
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
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        autolabel_status.update(
            stage="training",
            message=f"Entrenando YOLO11n auxiliar ({len(verified_items)} fotos, {epochs} épocas) en {gpu_name}...",
            progress=30,
        )

        model = YOLO("yolo11n.pt")
        results = model.train(
            data=str(yaml_path),
            epochs=epochs,
            imgsz=640,
            batch=16,
            device=device,
            project=str(AUTO_RUN_DIR / "runs"),
            name="helper",
            exist_ok=True,
            verbose=False,
            workers=0,
        )

        best_weights = Path(results.save_dir) / "weights" / "best.pt"
        if not best_weights.exists():
            best_weights = Path(results.save_dir) / "weights" / "last.pt"

        autolabel_status.update(
            stage="predicting",
            message=f"Pre-etiquetando {len(target_items)} imágenes restantes...",
            progress=75,
        )

        pred_model = YOLO(str(best_weights))
        state = load_state()
        img_meta = state.setdefault("images", {})

        labeled = 0
        for i, it in enumerate(target_items):
            src_img = MONEDAS_DIR / it["rel_path"]
            preds = pred_model.predict(
                source=str(src_img),
                imgsz=640,
                conf=conf,
                iou=0.55,
                device=device,
                verbose=False,
            )
            boxes_out: list[dict[str, Any]] = []
            if preds and preds[0].boxes is not None:
                b = preds[0].boxes
                xywhn = b.xywhn.cpu().numpy()
                clss = b.cls.cpu().numpy().astype(int)
                for (cx, cy, w, h), cls_id in zip(xywhn, clss):
                    boxes_out.append(
                        {
                            "class_id": int(cls_id),
                            "cx": float(np.clip(cx, 0.0, 1.0)),
                            "cy": float(np.clip(cy, 0.0, 1.0)),
                            "w": float(np.clip(w, 0.001, 1.0)),
                            "h": float(np.clip(h, 0.001, 1.0)),
                        }
                    )

            write_yolo_boxes(rel_to_label_path(it["rel_path"]), boxes_out)
            img_meta[it["rel_path"]] = {
                "verified": False,
                "source": "auto",
                "updated_at": time.time(),
            }
            labeled += 1
            autolabel_status["progress"] = 75 + int(24 * (i + 1) / len(target_items))
            autolabel_status["labeled_count"] = labeled

        save_state(state)
        autolabel_status.update(
            running=False,
            stage="done",
            message=f"¡Listo! Se pre-etiquetaron {labeled} imágenes. Ahora solo revísalas y presiona Enter.",
            progress=100,
            labeled_count=labeled,
        )
    except Exception as exc:
        autolabel_status.update(
            running=False,
            stage="error",
            message=f"Error en auto-etiquetado: {exc}",
            error=str(exc),
        )


app = FastAPI(title="MiniApp Local - Etiquetador de Monedas Mexicanas")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    cuda_ok = False
    gpu_name = "CPU"
    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        if cuda_ok:
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return {
        "classes": CLASSES,
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
    }


@app.get("/api/images")
def api_images() -> dict[str, Any]:
    items = list_all_images()
    stats = {
        "total": len(items),
        "completa": sum(1 for i in items if i["status"] == "completa"),
        "verified": sum(1 for i in items if i["verified"]),
        "auto_revisar": sum(1 for i in items if i["status"] == "auto_revisar"),
        "incompleta": sum(1 for i in items if i["status"] == "incompleta"),
        "pendiente": sum(1 for i in items if i["status"] == "pendiente"),
        "total_boxes": sum(i["box_count"] for i in items),
    }
    folders = sorted({i["folder"] for i in items})
    return {"stats": stats, "folders": folders, "images": items}


@app.get("/api/image/{rel_path:path}")
def api_get_image(rel_path: str) -> FileResponse:
    img_path = rel_to_image_path(rel_path)
    return FileResponse(img_path)


@app.get("/api/labels/{rel_path:path}")
def api_get_labels(rel_path: str) -> dict[str, Any]:
    rel_to_image_path(rel_path)
    folder = Path(rel_path).parts[0]
    expected = parse_expected_from_folder(folder)
    boxes = read_yolo_boxes(rel_to_label_path(rel_path))
    state = load_state()
    meta = state.get("images", {}).get(rel_path, {})
    return {
        "rel_path": rel_path,
        "boxes": boxes,
        "expected": expected,
        **compute_match_status(boxes, expected, meta),
    }


@app.post("/api/labels/{rel_path:path}")
def api_save_labels(rel_path: str, req: SaveLabelsRequest) -> dict[str, Any]:
    rel_to_image_path(rel_path)
    boxes_dicts = [b.model_dump() for b in req.boxes]
    write_yolo_boxes(rel_to_label_path(rel_path), boxes_dicts)

    state = load_state()
    state.setdefault("images", {})[rel_path] = {
        "verified": req.verified and len(boxes_dicts) > 0,
        "source": "manual" if len(boxes_dicts) > 0 else "none",
        "updated_at": time.time(),
    }
    save_state(state)

    folder = Path(rel_path).parts[0]
    expected = parse_expected_from_folder(folder)
    return {
        "ok": True,
        "rel_path": rel_path,
        **compute_match_status(boxes_dicts, expected, state["images"][rel_path]),
    }


@app.post("/api/propose/{rel_path:path}")
def api_propose(rel_path: str) -> dict[str, Any]:
    img_path = rel_to_image_path(rel_path)
    folder = Path(rel_path).parts[0]
    expected = parse_expected_from_folder(folder)
    boxes = propose_boxes_opencv(img_path, expected)
    return {"boxes": boxes}


@app.post("/api/propose_singles")
def api_propose_all_singles() -> dict[str, Any]:
    """Pre-etiqueta automáticamente todas las fotos individuales pendientes con OpenCV."""
    items = list_all_images()
    state = load_state()
    img_meta = state.setdefault("images", {})
    count = 0
    for it in items:
        if not it["expected"].get("is_single"):
            continue
        if it["verified"] or it["box_count"] > 0:
            continue
        boxes = propose_boxes_opencv(MONEDAS_DIR / it["rel_path"], it["expected"])
        if boxes:
            write_yolo_boxes(rel_to_label_path(it["rel_path"]), boxes)
            img_meta[it["rel_path"]] = {
                "verified": False,
                "source": "auto",
                "updated_at": time.time(),
            }
            count += 1
    save_state(state)
    return {"ok": True, "proposed_count": count}


@app.post("/api/autolabel/start")
def api_autolabel_start(req: AutoLabelRequest) -> dict[str, Any]:
    if autolabel_status["running"]:
        raise HTTPException(status_code=409, detail="Ya hay un auto-etiquetado en curso.")
    t = threading.Thread(target=_run_autolabel_worker, args=(req.epochs, req.conf), daemon=True)
    t.start()
    return {"ok": True, "status": autolabel_status}


@app.get("/api/autolabel/status")
def api_autolabel_status() -> dict[str, Any]:
    return autolabel_status


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
