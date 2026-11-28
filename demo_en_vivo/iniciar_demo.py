"""Lanzador todo-en-uno para la Demo en Vivo (PC RTX 4060 + Tunel HTTPS Cloudflare).

Que hace:
1. Inicia el servidor FastAPI en http://127.0.0.1:8090
2. Inicia cloudflared tunnel --url http://127.0.0.1:8090 y captura la URL HTTPS
3. Registra automaticamente la URL del tunel en /api/settings para que aparezca
   el codigo QR en tu monitor de PC (http://127.0.0.1:8090/monitor)
4. Abre el monitor automaticamente en tu navegador.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
PROJECT_DIR = DEMO_DIR.parent
CONFIG_FILE = DEMO_DIR / "demo_config.json"
PORT = 8090

CLOUDFLARED_CANDIDATES = [
    shutil.which("cloudflared"),
    r"C:\Program Files (x86)\cloudflared\cloudflared.exe",
    r"C:\Program Files\cloudflared\cloudflared.exe",
]

URL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")


def find_cloudflared() -> str | None:
    for c in CLOUDFLARED_CANDIDATES:
        if c and Path(c).exists():
            return str(c)
    return None


def post_json(url: str, data: dict) -> None:
    body = json.dumps(data).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=5):
        pass


def wait_server_ready(timeout: float = 25.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/status", timeout=2):
                return True
        except Exception:
            time.sleep(0.5)
    return False


def main() -> None:
    gh_pages = ""
    if CONFIG_FILE.exists():
        try:
            gh_pages = json.loads(CONFIG_FILE.read_text(encoding="utf-8")).get("github_pages_url", "")
        except Exception:
            pass

    py_exe = PROJECT_DIR / ".venv" / "Scripts" / "python.exe"
    if not py_exe.exists():
        py_exe = Path(sys.executable)

    print(f"[1/3] Iniciando servidor de inferencia en http://127.0.0.1:{PORT} ...")
    srv_proc = subprocess.Popen(
        [str(py_exe), "-m", "uvicorn", "demo_en_vivo.server:app", "--host", "0.0.0.0", "--port", str(PORT)],
        cwd=str(PROJECT_DIR),
    )

    if not wait_server_ready():
        print("Error: el servidor no respondio a tiempo.")
        srv_proc.terminate()
        raise SystemExit(1)

    cf_exe = find_cloudflared()
    cf_proc = None
    tunnel_url = ""

    if cf_exe:
        print("[2/3] Abriendo tunel HTTPS seguro con Cloudflare...")
        cf_proc = subprocess.Popen(
            [cf_exe, "tunnel", "--url", f"http://127.0.0.1:{PORT}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        def read_cf() -> None:
            nonlocal tunnel_url
            assert cf_proc and cf_proc.stdout
            for line in cf_proc.stdout:
                m = URL_RE.search(line)
                if m and not tunnel_url:
                    tunnel_url = m.group(0)
                    print(f"\n  TUNEL HTTPS ACTIVO : {tunnel_url}")
                    print(f"  CAMARA (directo)   : {tunnel_url}/camara")
                    if gh_pages:
                        print(f"  GITHUB PAGES       : {gh_pages}/?server={tunnel_url}")
                    print(f"  MONITOR (laptop)   : http://127.0.0.1:{PORT}/monitor\n")
                    try:
                        post_json(
                            f"http://127.0.0.1:{PORT}/api/settings",
                            {"tunnel_url": tunnel_url, "github_pages_url": gh_pages},
                        )
                    except Exception:
                        pass

        threading.Thread(target=read_cf, daemon=True).start()
        for _ in range(30):
            if tunnel_url:
                break
            time.sleep(0.4)
    else:
        print("[AVISO] No se encontro cloudflared. Solo disponible en red local.")

    print(f"[3/3] Abriendo monitor en http://127.0.0.1:{PORT}/monitor ...")
    webbrowser.open(f"http://127.0.0.1:{PORT}/monitor")
    print("Presiona Ctrl+C en esta ventana para cerrar el servidor y el tunel.")

    try:
        srv_proc.wait()
    except KeyboardInterrupt:
        print("\nCerrando servidor y tunel...")
    finally:
        if cf_proc:
            cf_proc.terminate()
        srv_proc.terminate()


if __name__ == "__main__":
    main()
