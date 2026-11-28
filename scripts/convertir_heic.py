"""Convierte recursivamente todas las imágenes .HEIC/.heic de una carpeta a .jpeg.

Respeta la orientación EXIF (muy importante en fotos de iPhone) y guarda cada
.jpeg en la misma subcarpeta que el archivo original, manteniendo tu organización.

Uso:
    python scripts/convertir_heic.py
    python scripts/convertir_heic.py --carpeta monedas --calidad 95
    python scripts/convertir_heic.py --mover-originales respaldo_heic
    python scripts/convertir_heic.py --eliminar-originales
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

try:
    from PIL import Image, ImageOps
    import pillow_heif
except ImportError as exc:
    print(
        "Falta instalar dependencias. Ejecuta:\n"
        "    pip install pillow pillow-heif",
        file=sys.stderr,
    )
    raise SystemExit(1) from exc

pillow_heif.register_heif_opener()


def convertir_directorio(
    carpeta: Path,
    calidad: int = 95,
    eliminar_originales: bool = False,
    mover_originales: Path | None = None,
) -> None:
    if not carpeta.exists():
        print(f"No se encontró la carpeta: {carpeta}", file=sys.stderr)
        raise SystemExit(1)

    archivos_heic = sorted(
        p for p in carpeta.rglob("*") if p.is_file() and p.suffix.lower() in {".heic", ".heif"}
    )

    if not archivos_heic:
        print(f"No se encontraron archivos .HEIC/.HEIF en '{carpeta}'.")
        return

    print(f"Encontrados {len(archivos_heic)} archivo(s) HEIC en '{carpeta}'.")

    convertidos = 0
    errores = 0

    for origen in archivos_heic:
        destino = origen.with_suffix(".jpeg")
        try:
            with Image.open(origen) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                img.save(destino, format="JPEG", quality=calidad, subsampling=0)
            convertidos += 1
            print(f"[OK] {origen.relative_to(carpeta)} -> {destino.name}")

            if mover_originales is not None:
                respaldo = mover_originales / origen.relative_to(carpeta)
                respaldo.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(origen), str(respaldo))
            elif eliminar_originales:
                origen.unlink()
        except Exception as err:
            errores += 1
            print(f"[ERROR] {origen.relative_to(carpeta)}: {err}", file=sys.stderr)

    print(f"\nResumen: {convertidos} convertidos, {errores} errores.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convierte imágenes .HEIC a .jpeg conservando subcarpetas y orientación EXIF."
    )
    parser.add_argument(
        "--carpeta",
        type=Path,
        default=Path("monedas"),
        help="Carpeta raíz donde buscar archivos .HEIC (default: monedas).",
    )
    parser.add_argument(
        "--calidad",
        type=int,
        default=95,
        help="Calidad JPEG de 1 a 100 (default: 95).",
    )
    grupo = parser.add_mutually_exclusive_group()
    grupo.add_argument(
        "--eliminar-originales",
        action="store_true",
        help="Elimina los .HEIC originales después de convertirlos exitosamente.",
    )
    grupo.add_argument(
        "--mover-originales",
        type=Path,
        default=None,
        help="Mueve los .HEIC originales a una carpeta de respaldo en lugar de borrarlos.",
    )
    args = parser.parse_args()

    convertir_directorio(
        carpeta=args.carpeta,
        calidad=args.calidad,
        eliminar_originales=args.eliminar_originales,
        mover_originales=args.mover_originales,
    )


if __name__ == "__main__":
    main()
