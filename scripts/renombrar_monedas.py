"""Renombra imágenes dentro de las subcarpetas organizadas de `monedas/`.

Reglas:
- Carpetas individuales (`1 peso`, `2 pesos`, `5 pesos`, `10 pesos`, ...):
    base = número de la denominación -> `1.jpeg`, `1(2).jpeg`, `1(3).jpeg`, ...
- Carpetas de conjuntos (`10_1_1_1_2_5`, `28_10_10_5_2_1`, ...):
    base = nombre exacto de la carpeta -> `10_1_1_1_2_5.jpeg`, `10_1_1_1_2_5(2).jpeg`, ...
- Omite `conjuntos` y `todas juntas` (y cualquier otra carpeta que no siga las reglas).

Uso:
    python scripts/renombrar_monedas.py
    python scripts/renombrar_monedas.py --carpeta monedas
"""

from __future__ import annotations

import argparse
import re
import uuid
from pathlib import Path

EXTS_IMAGEN = {".jpeg", ".jpg", ".png", ".webp"}
CARPETAS_OMITIDAS = {"conjuntos", "todas juntas"}

PATRON_INDIVIDUAL = re.compile(r"^(\d+)\s+pesos?$", re.IGNORECASE)
PATRON_CONJUNTO = re.compile(r"^\d+(_\d+)+$")


def obtener_nombre_base(nombre_carpeta: str) -> str | None:
    if nombre_carpeta.lower() in CARPETAS_OMITIDAS:
        return None
    m_ind = PATRON_INDIVIDUAL.match(nombre_carpeta.strip())
    if m_ind:
        return m_ind.group(1)
    if PATRON_CONJUNTO.match(nombre_carpeta.strip()):
        return nombre_carpeta.strip()
    return None


def renombrar_carpeta(carpeta: Path, base: str) -> int:
    archivos = sorted(
        (p for p in carpeta.iterdir() if p.is_file() and p.suffix.lower() in EXTS_IMAGEN),
        key=lambda p: p.name.lower(),
    )
    if not archivos:
        return 0

    # Fase 1: renombrar a nombres temporales únicos para evitar colisiones
    temporales: list[tuple[Path, str]] = []
    token = uuid.uuid4().hex[:8]
    for idx, src in enumerate(archivos, start=1):
        ext = ".jpeg" if src.suffix.lower() in {".jpeg", ".jpg"} else src.suffix.lower()
        tmp = carpeta / f"__tmp_{token}_{idx:04d}{ext}"
        src.rename(tmp)
        temporales.append((tmp, ext))

    # Fase 2: asignar nombres finales: <base>.jpeg, <base>(2).jpeg, <base>(3).jpeg, ...
    for idx, (tmp, ext) in enumerate(temporales, start=1):
        nombre_final = f"{base}{ext}" if idx == 1 else f"{base}({idx}){ext}"
        destino = carpeta / nombre_final
        tmp.rename(destino)

    return len(archivos)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Renombra imágenes de monedas según la nomenclatura de cada subcarpeta."
    )
    parser.add_argument(
        "--carpeta",
        type=Path,
        default=Path("monedas"),
        help="Carpeta raíz del dataset (default: monedas).",
    )
    args = parser.parse_args()

    if not args.carpeta.exists():
        raise SystemExit(f"No existe la carpeta: {args.carpeta}")

    total_renombradas = 0
    for sub in sorted(args.carpeta.iterdir(), key=lambda p: p.name.lower()):
        if not sub.is_dir():
            continue
        base = obtener_nombre_base(sub.name)
        if base is None:
            print(f"[OMITIDA] {sub.name}")
            continue
        cantidad = renombrar_carpeta(sub, base)
        total_renombradas += cantidad
        ejemplo_fin = f"{base}.jpeg" if cantidad == 1 else f"{base}.jpeg .. {base}({cantidad}).jpeg"
        print(f"[OK] {sub.name} -> {cantidad} imágenes ({ejemplo_fin})")

    print(f"\nTotal de imágenes renombradas: {total_renombradas}")


if __name__ == "__main__":
    main()
