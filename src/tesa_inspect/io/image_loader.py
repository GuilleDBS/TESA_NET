"""Carga determinista de imágenes en resolución nativa, transposición EXIF, SHA-256 y QA."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageOps

from tesa_inspect.schemas import ImageQAMetrics

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
IGNORED_DIR_NAMES = {"__MACOSX", ".git", ".venv", "__pycache__"}


@dataclass(frozen=True)
class LoadedImage:
    """Fotografía cargada en memoria con identidad única y métricas QA."""

    image_id: str
    filename: str
    relative_path: str
    source_path: Path
    sha256: str
    rgb: np.ndarray  # (H, W, 3) uint8 en resolución nativa (EXIF transpuesto)
    qa: ImageQAMetrics


def compute_file_sha256(path: Path) -> str:
    """Calcula el hash SHA-256 del archivo binario original para trazabilidad forense."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_image_qa(
    rgb: np.ndarray,
    orig_size: tuple[int, int] | None = None,
) -> ImageQAMetrics:
    """Calcula indicadores básicos de calidad fotográfica (brillo, contraste y nitidez)."""
    h, w = rgb.shape[:2]
    orig_w, orig_h = orig_size if orig_size is not None else (w, h)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    brightness_mean = float(np.mean(gray))
    contrast_std = float(np.std(gray))

    # Evaluar nitidez sobre escala normalizada (~1024 px máx.) para evitar dependencia extrema con megapíxeles
    scale_qa = min(1.0, 1024.0 / float(max(h, w)))
    if scale_qa < 1.0:
        gray_qa = cv2.resize(
            gray,
            (max(1, int(round(w * scale_qa))), max(1, int(round(h * scale_qa)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        gray_qa = gray

    lap = cv2.Laplacian(gray_qa, cv2.CV_64F)
    sharpness = float(lap.var())

    flags: list[str] = []
    if brightness_mean < 55.0:
        flags.append("Subexpuesta (brillo medio bajo; riesgo de perder contraste en fisura).")
    elif brightness_mean > 220.0:
        flags.append("Sobreexpuesta (brillo medio alto; posible lavado de bordes).")

    if contrast_std < 20.0:
        flags.append("Bajo contraste global; verificar iluminación en obra.")

    if sharpness < 35.0:
        flags.append("Posible desenfoque (varianza Laplaciana baja); validar medición en campo.")

    if min(w, h) < 200:
        flags.append("Resolución muy baja (< 200 px en el lado menor).")

    return ImageQAMetrics(
        width_orig=orig_w,
        height_orig=orig_h,
        width_analyzed=w,
        height_analyzed=h,
        brightness_mean=round(brightness_mean, 2),
        contrast_std=round(contrast_std, 2),
        sharpness_laplacian=round(sharpness, 2),
        flags=flags,
    )


def discover_images(inputs: Iterable[str | Path]) -> list[Path]:
    """Descubre imágenes válidas en orden determinista, ignorando carpetas auxiliares."""
    found: list[Path] = []
    seen: set[Path] = set()

    for raw in inputs:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Ruta de entrada no encontrada: {p}")
        if p.is_file():
            if p.suffix.lower() in SUPPORTED_EXTENSIONS:
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    found.append(rp)
        elif p.is_dir():
            for candidate in sorted(p.rglob("*")):
                if any(part in IGNORED_DIR_NAMES for part in candidate.parts):
                    continue
                if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_EXTENSIONS:
                    rp = candidate.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        found.append(rp)

    found.sort(key=lambda x: str(x).lower())
    return found


def load_image(
    path: str | Path,
    *,
    base_dir: Path | None = None,
    index: int = 1,
) -> LoadedImage:
    """Carga una fotografía en resolución nativa con transposición EXIF y ID único sin colisiones."""
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"No existe el archivo de imagen: {p}")

    sha = compute_file_sha256(p)
    with Image.open(p) as im:
        im_t = ImageOps.exif_transpose(im)
        rgb_pil = im_t.convert("RGB")
        rgb = np.asarray(rgb_pil, dtype=np.uint8)

    h, w = rgb.shape[:2]
    qa = compute_image_qa(rgb, orig_size=(w, h))

    if base_dir is not None:
        try:
            rel = str(p.relative_to(base_dir.resolve())).replace("\\", "/")
        except ValueError:
            rel = p.name
    else:
        rel = p.name

    image_id = f"IMG-{index:03d}_{sha[:8]}"
    return LoadedImage(
        image_id=image_id,
        filename=p.name,
        relative_path=rel,
        source_path=p,
        sha256=sha,
        rgb=rgb,
        qa=qa,
    )
