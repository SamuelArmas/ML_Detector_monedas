"""Servidor en tiempo real (FastAPI + WebSockets) para la Demo Industrial
del Contador de Monedas Mexicanas con YOLO26n en RTX 4060.

Arquitectura:
- El teléfono abre `/camara` (local o desde GitHub Pages conectándose por WSS)
  y envía fotogramas JPEG ligeros por WebSocket `/ws/camera`.
  El teléfono recibe ÚNICAMENTE el JSON del resultado (total en pesos, conteo
  y desglose por denominación).
- La laptop abre `/monitor` (WebSocket `/ws/monitor`) y visualiza el video
  procesado en tiempo real con contornos/cajas, denominación, % de confianza,
  selector de modelo en vivo y controles de inferencia.
"""

from __future__ import annotations

import asyncio
import base64
import json
import threading
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from ultralytics import YOLO

DEMO_DIR = Path(__file__).resolve().parent
PROJECT_DIR = DEMO_DIR.parent
STATIC_DIR = DEMO_DIR / "static"

MODEL_REGISTRY: list[dict[str, Any]] = [
    {
        "id": "demo_100pct",
        "name": "Demo Produccion — 100% Dataset (Claro + Oscuro)",
        "path": DEMO_DIR / "modelos" / "modelo_demo_100pct.pt",
        "default_conf": 0.38,
    },
    {
        "id": "exp5_reporte",
        "name": "Exp. 5 Reporte — Ajuste Fino (Split Limpio)",
        "path": PROJECT_DIR / "entregables" / "02_experimentos_y_tabla" / "modelos_pesos" / "mejor_modelo_yolo26n.pt",
        "default_conf": 0.35,
    },
]

CLASS_META = {
    0: {"label": "$1", "name": "1_peso", "value": 1, "bgr": (248, 189, 56), "hex": "#38bdf8"},
    1: {"label": "$2", "name": "2_pesos", "value": 2, "bgr": (153, 211, 52), "hex": "#34d399"},
    2: {"label": "$5", "name": "5_pesos", "value": 5, "bgr": (36, 191, 251), "hex": "#fbbf24"},
    3: {"label": "$10", "name": "10_pesos", "value": 10, "bgr": (252, 132, 192), "hex": "#c084fc"},
}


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


class InferenceEngine:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.device: int | str = 0 if torch.cuda.is_available() else "cpu"
        self.gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        self.models_cache: dict[str, YOLO] = {}
        self.active_model_id: str | None = None
        self.conf_thr: float = 0.35
        self.smoothing_enabled: bool = True
        self.agnostic_nms: bool = True
        self.history: deque[tuple[int, int, int, int]] = deque(maxlen=5)
        self.tunnel_url: str = ""
        self.github_pages_url: str = ""
        self._load_best_available()

    def available_models(self) -> list[dict[str, Any]]:
        out = []
        for entry in MODEL_REGISTRY:
            exists = entry["path"].exists()
            out.append(
                {
                    "id": entry["id"],
                    "name": entry["name"],
                    "available": exists,
                    "active": entry["id"] == self.active_model_id,
                    "default_conf": entry["default_conf"],
                }
            )
        return out

    def _load_best_available(self) -> None:
        for entry in MODEL_REGISTRY:
            if entry["path"].exists():
                self.select_model(entry["id"])
                return

    def select_model(self, model_id: str) -> dict[str, Any]:
        entry = next((m for m in MODEL_REGISTRY if m["id"] == model_id), None)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Modelo no registrado: {model_id}")
        if not entry["path"].exists():
            raise HTTPException(status_code=400, detail=f"El modelo '{model_id}' aun no esta disponible en disco.")
        with self.lock:
            if model_id not in self.models_cache:
                m = YOLO(str(entry["path"]))
                # Warmup rapido en GPU
                dummy = np.zeros((320, 320, 3), dtype=np.uint8)
                m.predict(source=dummy, imgsz=640, conf=0.5, device=self.device, verbose=False)
                self.models_cache[model_id] = m
            self.active_model_id = model_id
            self.history.clear()
        return self.get_status()

    def get_status(self) -> dict[str, Any]:
        # Si ya termino de entrenarse el modelo 100% y estabamos sin modelo, cargarlo
        if self.active_model_id is None:
            self._load_best_available()
        return {
            "device": f"CUDA:{self.device}" if isinstance(self.device, int) else "CPU",
            "gpu_name": self.gpu_name,
            "active_model_id": self.active_model_id,
            "models": self.available_models(),
            "conf_thr": self.conf_thr,
            "smoothing_enabled": self.smoothing_enabled,
            "agnostic_nms": self.agnostic_nms,
            "tunnel_url": self.tunnel_url,
            "github_pages_url": self.github_pages_url,
        }

    def infer_bgr(self, bgr: np.ndarray, use_smoothing: bool = True) -> tuple[dict[str, Any], np.ndarray]:
        with self.lock:
            if self.active_model_id is None:
                self._load_best_available()
            if self.active_model_id is None:
                raise RuntimeError("No hay ningun modelo .pt disponible.")
            model = self.models_cache[self.active_model_id]
            conf = self.conf_thr
            agnostic = self.agnostic_nms
            smooth = self.smoothing_enabled and use_smoothing

            t0 = time.perf_counter()
            preds = model.predict(
                source=bgr,
                imgsz=640,
                conf=conf,
                iou=0.50,
                agnostic_nms=agnostic,
                device=self.device,
                verbose=False,
            )
            infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            detections: list[dict[str, Any]] = []
            raw_counts = Counter({0: 0, 1: 0, 2: 0, 3: 0})

            if preds and preds[0].boxes is not None and len(preds[0].boxes) > 0:
                b = preds[0].boxes
                xyxy = b.xyxy.cpu().numpy()
                cids = b.cls.cpu().numpy().astype(int)
                confs = b.conf.cpu().numpy()
                if agnostic:
                    xyxy, cids, confs = dedupe_class_agnostic(xyxy, cids, confs, iou_thr=0.50)

                for box, cid, score in zip(xyxy, cids, confs):
                    cid_int = int(cid)
                    if cid_int not in CLASS_META:
                        continue
                    raw_counts[cid_int] += 1
                    meta = CLASS_META[cid_int]
                    detections.append(
                        {
                            "class_id": cid_int,
                            "label": meta["label"],
                            "value": meta["value"],
                            "confidence": round(float(score), 4),
                            "box": [int(round(v)) for v in box.tolist()],
                        }
                    )

            # Ordenar detecciones por valor descendente y luego confianza
            detections.sort(key=lambda d: (-d["value"], -d["confidence"]))

            vec = (raw_counts[0], raw_counts[1], raw_counts[2], raw_counts[3])
            if smooth:
                self.history.append(vec)
                # Mediana por denominacion en la ventana reciente para estabilidad sin retraso
                arr = np.array(list(self.history), dtype=int)
                med = np.median(arr, axis=0).round().astype(int)
                final_counts = {0: int(med[0]), 1: int(med[1]), 2: int(med[2]), 3: int(med[3])}
            else:
                self.history.clear()
                final_counts = {0: vec[0], 1: vec[1], 2: vec[2], 3: vec[3]}

            total_pesos = sum(final_counts[k] * CLASS_META[k]["value"] for k in range(4))
            total_coins = sum(final_counts.values())

            annotated = self._annotate_industrial(bgr, detections, total_pesos, total_coins, infer_ms)

            payload = {
                "timestamp": time.time(),
                "model_id": self.active_model_id,
                "infer_ms": infer_ms,
                "total_pesos": total_pesos,
                "total_coins": total_coins,
                "smoothed": smooth,
                "breakdown": {
                    "1": {"count": final_counts[0], "subtotal": final_counts[0] * 1},
                    "2": {"count": final_counts[1], "subtotal": final_counts[1] * 2},
                    "5": {"count": final_counts[2], "subtotal": final_counts[2] * 5},
                    "10": {"count": final_counts[3], "subtotal": final_counts[3] * 10},
                },
                "detections": detections,
            }
            return payload, annotated

    def _annotate_industrial(
        self,
        bgr: np.ndarray,
        detections: list[dict[str, Any]],
        total_pesos: int,
        total_coins: int,
        infer_ms: float,
    ) -> np.ndarray:
        vis = bgr.copy()
        h, w = vis.shape[:2]
        thick = max(2, int(round(min(w, h) / 360)))
        font = cv2.FONT_HERSHEY_SIMPLEX
        fscale = max(0.48, min(w, h) / 1150.0)

        for det in detections:
            x1, y1, x2, y2 = det["box"]
            meta = CLASS_META[det["class_id"]]
            color = meta["bgr"]

            # Marco fino principal + esquinas tecnicas reforzadas + centro circular sutil
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, max(1, thick - 1), cv2.LINE_AA)
            corner = max(10, int(min(x2 - x1, y2 - y1) * 0.22))
            ct = thick + 1
            for cx, cy, dx, dy in [
                (x1, y1, 1, 1),
                (x2, y1, -1, 1),
                (x1, y2, 1, -1),
                (x2, y2, -1, -1),
            ]:
                cv2.line(vis, (cx, cy), (cx + dx * corner, cy), color, ct, cv2.LINE_AA)
                cv2.line(vis, (cx, cy), (cx, cy + dy * corner), color, ct, cv2.LINE_AA)

            # Contorno eliptico suave interior para resaltar forma de la moneda
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            axes = (max(4, (x2 - x1) // 2), max(4, (y2 - y1) // 2))
            cv2.ellipse(vis, center, axes, 0, 0, 360, color, 1, cv2.LINE_AA)

            tag = f"{meta['label']}  {det['confidence'] * 100:.0f}%"
            (tw, th), _ = cv2.getTextSize(tag, font, fscale, 1)
            ty = y1 - 6 if y1 - th - 10 > 0 else y2 + th + 10
            cv2.rectangle(vis, (x1, ty - th - 6), (x1 + tw + 10, ty + 2), (12, 15, 22), -1)
            cv2.rectangle(vis, (x1, ty - th - 6), (x1 + tw + 10, ty + 2), color, 1)
            cv2.putText(vis, tag, (x1 + 5, ty - 2), font, fscale, color, 1, cv2.LINE_AA)

        # HUD discreto en la esquina superior izquierda del frame procesado
        hud = f"TOTAL: ${total_pesos} MXN  |  MONEDAS: {total_coins}  |  {infer_ms:.1f} ms"
        (hw, hh), _ = cv2.getTextSize(hud, font, max(0.55, fscale * 1.05), 2)
        cv2.rectangle(vis, (10, 10), (24 + hw, 24 + hh), (10, 12, 16), -1)
        cv2.rectangle(vis, (10, 10), (24 + hw, 24 + hh), (56, 189, 248), 1)
        cv2.putText(vis, hud, (17, 17 + hh), font, max(0.55, fscale * 1.05), (235, 242, 250), 2, cv2.LINE_AA)
        return vis


engine = InferenceEngine()

app = FastAPI(title="Visor MXN — Contador de Monedas YOLO26n")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ConnectionManager:
    def __init__(self) -> None:
        self.monitors: set[WebSocket] = set()
        self.camera_connected: bool = False
        self.last_frame_b64: str | None = None
        self.last_result: dict[str, Any] | None = None

    async def connect_monitor(self, ws: WebSocket) -> None:
        await ws.accept()
        self.monitors.add(ws)
        await ws.send_json(
            {
                "type": "status",
                "camera_connected": self.camera_connected,
                "engine": engine.get_status(),
            }
        )
        if self.last_result and self.last_frame_b64:
            await ws.send_json(
                {
                    "type": "frame",
                    "result": self.last_result,
                    "annotated_jpg": self.last_frame_b64,
                }
            )

    def disconnect_monitor(self, ws: WebSocket) -> None:
        self.monitors.discard(ws)

    async def broadcast(self, message: dict[str, Any]) -> None:
        dead = []
        for ws in list(self.monitors):
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.monitors.discard(ws)


manager = ConnectionManager()


class SettingsPayload(BaseModel):
    model_id: str | None = None
    conf_thr: float | None = Field(default=None, ge=0.1, le=0.95)
    smoothing_enabled: bool | None = None
    agnostic_nms: bool | None = None
    tunnel_url: str | None = None
    github_pages_url: str | None = None


@app.get("/")
def root_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "monitor.html")


@app.get("/monitor")
def monitor_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "monitor.html")


@app.get("/camara")
def camara_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "camara.html")


@app.get("/industrial.css")
def css_compat() -> FileResponse:
    return FileResponse(STATIC_DIR / "industrial.css")


@app.get("/camara.js")
def camara_js_compat() -> FileResponse:
    return FileResponse(STATIC_DIR / "camara.js")


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    return {
        "ok": True,
        "camera_connected": manager.camera_connected,
        "engine": engine.get_status(),
    }


@app.post("/api/settings")
async def api_settings(payload: SettingsPayload) -> dict[str, Any]:
    if payload.model_id is not None:
        engine.select_model(payload.model_id)
    if payload.conf_thr is not None:
        engine.conf_thr = float(payload.conf_thr)
    if payload.smoothing_enabled is not None:
        engine.smoothing_enabled = bool(payload.smoothing_enabled)
        if not engine.smoothing_enabled:
            engine.history.clear()
    if payload.agnostic_nms is not None:
        engine.agnostic_nms = bool(payload.agnostic_nms)
    if payload.tunnel_url is not None:
        engine.tunnel_url = payload.tunnel_url.strip().rstrip("/")
    if payload.github_pages_url is not None:
        engine.github_pages_url = payload.github_pages_url.strip().rstrip("/")

    status = engine.get_status()
    await manager.broadcast({"type": "status", "camera_connected": manager.camera_connected, "engine": status})
    return {"ok": True, "engine": status}


@app.post("/api/predict_image")
async def api_predict_image(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail="Imagen invalida.")

    # Redimensionar solo si es gigantesca para vista fluida en el monitor
    h, w = bgr.shape[:2]
    if max(h, w) > 1280:
        s = 1280.0 / max(h, w)
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)

    result, annotated = await asyncio.to_thread(engine.infer_bgr, bgr, False)
    ok, enc = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
    frame_b64 = base64.b64encode(enc.tobytes()).decode("ascii") if ok else ""

    manager.last_result = result
    manager.last_frame_b64 = frame_b64
    await manager.broadcast({"type": "frame", "result": result, "annotated_jpg": frame_b64})
    return {"ok": True, "result": result, "annotated_jpg": frame_b64}


@app.websocket("/ws/monitor")
async def ws_monitor(ws: WebSocket) -> None:
    await manager.connect_monitor(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        manager.disconnect_monitor(ws)


@app.websocket("/ws/camera")
async def ws_camera(ws: WebSocket) -> None:
    await ws.accept()
    manager.camera_connected = True
    engine.history.clear()
    await manager.broadcast({"type": "status", "camera_connected": True, "engine": engine.get_status()})

    try:
        while True:
            raw_msg = await ws.receive()
            frame_bytes: bytes | None = None
            if raw_msg.get("bytes") is not None:
                frame_bytes = raw_msg["bytes"]
            elif raw_msg.get("text") is not None:
                txt = raw_msg["text"]
                if txt == "ping":
                    await ws.send_json({"type": "pong"})
                    continue
                if "," in txt:
                    txt = txt.split(",", 1)[1]
                frame_bytes = base64.b64decode(txt)

            if not frame_bytes:
                continue

            arr = np.frombuffer(frame_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                continue

            result, annotated = await asyncio.to_thread(engine.infer_bgr, bgr, True)

            # Al telefono se le envia UNICAMENTE el resultado (sin imagen procesada)
            await ws.send_json(
                {
                    "type": "result",
                    "total_pesos": result["total_pesos"],
                    "total_coins": result["total_coins"],
                    "breakdown": result["breakdown"],
                    "infer_ms": result["infer_ms"],
                    "model_id": result["model_id"],
                }
            )

            # Al monitor de la PC se le envia el frame anotado + detecciones con confianzas
            ok, enc = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                frame_b64 = base64.b64encode(enc.tobytes()).decode("ascii")
                manager.last_result = result
                manager.last_frame_b64 = frame_b64
                await manager.broadcast({"type": "frame", "result": result, "annotated_jpg": frame_b64})
    except WebSocketDisconnect:
        pass
    finally:
        manager.camera_connected = False
        await manager.broadcast({"type": "status", "camera_connected": False, "engine": engine.get_status()})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8090)
