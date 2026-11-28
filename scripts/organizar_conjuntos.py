"""Agrupa imágenes de `monedas/conjuntos` en subcarpetas dentro de `monedas/`
según el nombre base de cada archivo (quitando sufijos como ` (2)` o `(2)`).

También normaliza los nombres dentro de cada nueva carpeta al formato
`<base>.jpeg`, `<base>(2).jpeg`, `<base>(3).jpeg`, ...

Uso:
    python scripts/organizar_conjuntos.py
"""

from __future__ import annotations

import re
import shutil
import uuid
from collections import defaultdict
from pathlib import Path

EXTS_IMAGEN = {".jpeg", ".jpg", ".png", ".webp"}
PATRON_SUFIJO = re.compile(r"\s*\(\d+\)$")


def nombre_base_imagen(archivo: Path) -> str:
    return PATRON_SUFIJO.sub("", archivo.stem).strip()


def organizar_conjuntos(raiz: Path = Path("monedas"), origen_rel: str = "conjuntos") -> None:
    origen = raiz / origen_rel
    if not origen.exists():
        raise SystemExit(f"No se encontró la carpeta: {origen}")

    grupos: dict[str, list[Path]] = defaultdict(list)
    for archivo in sorted(origen.iterdir(), key=lambda p: p.name.lower()):
        if archivo.is_file() and archivo.suffix.lower() in EXTS_IMAGEN:
            base = nombre_base_imagen(archivo)
            grupos[base].append(archivo)

    if not grupos:
        print(f"No hay imágenes para organizar en '{origen}'.")
        return

    total_movidas = 0
    for base, archivos in sorted(grupos.items()):
        destino_dir = raiz / base
        destino_dir.mkdir(parents=True, exist_ok=True)

        # Mover a temporales primero para no colisionar si la carpeta ya existía
        token = uuid.uuid4().hex[:8]
        existentes = sorted(
            (p for p in destino_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTS_IMAGEN),
            key=lambda p: p.name.lower(),
        )
        todos = existentes + archivos

        temporales: list[tuple[Path, str]] = []
        for idx, src in enumerate(todos, start=1):
            ext = ".jpeg" if src.suffix.lower() in {".jpeg", ".jpg"} else src.suffix.lower()
            tmp = destino_dir / f"__tmp_{token}_{idx:04d}{ext}"
            shutil.move(str(src), str(tmp))
            temporales.append((tmp, ext))

        for idx, (tmp, ext) in enumerate(temporales, start=1):
            nombre_final = f"{base}{ext}" if idx == 1 else f"{base}({idx}){ext}"
            tmp.rename(destino_dir / nombre_final)

        total_movidas += len(archivos)
        ejemplo = f"{base}.jpeg" if len(todos) == 1 else f"{base}.jpeg .. {base}({len(todos)}).jpeg"
        print(f"[OK] monedas/{base}/ <- {len(archivos)} imagen(es) ({ejemplo})")

    # Si `conjuntos` quedó vacía, la eliminamos para mantener limpio `monedas/`
    if not any(origen.iterdir()):
        origen.rmdir()
        print(f"\nCarpeta vacía '{origen}' eliminada.")

    print(f"Total organizadas: {total_movidas} imagen(es) en {len(grupos)} carpeta(s).")


if __name__ == "__main__":
    organizar_conjuntos()
