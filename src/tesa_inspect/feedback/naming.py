"""Construcción determinista y segura de nombres de archivo para feedback_dataset/ (compatible con Windows)."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Callable, Sequence

from tesa_inspect.feedback.schemas import VerificationDecision

WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}

_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9_-]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")
_VALID_EXT_RE = re.compile(r"^\.[a-z0-9]{1,8}$")


def sanitize_token(text: str, *, fallback: str = "imagen") -> str:
    """Normaliza acentos/ñ y elimina caracteres problemáticos para rutas en Windows y pipelines ML."""
    normalized = unicodedata.normalize("NFKD", str(text))
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
    replaced = _SAFE_TOKEN_RE.sub("_", ascii_only)
    collapsed = _MULTI_UNDERSCORE_RE.sub("_", replaced).strip("._-")
    if not collapsed:
        collapsed = fallback
    if collapsed.upper() in WINDOWS_RESERVED_NAMES:
        collapsed = f"img_{collapsed}"
    return collapsed


def sanitize_extension(filename_or_ext: str, *, fallback: str = ".png") -> str:
    """Devuelve una extensión segura en minúsculas (por ejemplo '.jpg', '.png')."""
    raw = str(filename_or_ext).strip()
    ext = Path(raw).suffix.lower() if "." in raw and not raw.startswith(".") else raw.lower()
    if not ext.startswith("."):
        ext = f".{ext}" if ext else fallback
    if _VALID_EXT_RE.match(ext):
        return ext
    return fallback


def _fit_stem(stem: str, collision_tag: str, max_len: int, sha256: str) -> str:
    """Ajusta el stem (y el sufijo de desambiguación si aplica) dentro de max_len."""
    if max_len <= 0:
        return ""
    if collision_tag:
        tag_part = f"_{collision_tag}"
        if len(stem) + len(tag_part) <= max_len:
            return f"{stem}{tag_part}"
        stem_room = max_len - len(tag_part)
        if stem_room >= 3:
            trimmed = stem[:stem_room].rstrip("._-") or "img"
            return f"{trimmed}{tag_part}"
        if len(collision_tag) <= max_len:
            return collision_tag
        # Preservar el sufijo numérico/desambiguador al final cuando max_len es muy ajustado
        if "_" in collision_tag:
            head, tail = collision_tag.rsplit("_", 1)
            suffix = f"_{tail}"
            if len(suffix) < max_len:
                return f"{head[: max_len - len(suffix)]}{suffix}"
        return collision_tag[-max_len:]

    if len(stem) <= max_len:
        return stem
    # Al truncar un stem muy largo, incluir hash corto para preservar unicidad
    short_h = sha256[:6]
    room = max_len - len(short_h) - 1
    if room >= 4:
        trimmed = stem[:room].rstrip("._-") or "img"
        return f"{trimmed}_{short_h}"
    return stem[:max_len].rstrip("._-") or short_h[:max_len]


def _assemble_candidate_name(
    *,
    clean_stem: str,
    collision_tag: str,
    verifica: VerificationDecision,
    clean_pathologies: list[str],
    ext: str,
    sha256: str,
    budget: int,
) -> str:
    if verifica == VerificationDecision.NO:
        suffix = "_sin_patologia"
        avail_stem = budget - len(suffix) - len(ext)
        if avail_stem >= 3:
            fitted_stem = _fit_stem(clean_stem, collision_tag, avail_stem, sha256)
            return f"{fitted_stem}{suffix}{ext}"
        # Presupuesto extremadamente pequeño: usar etiqueta compacta
        compact = "_no"
        avail_compact = max(1, budget - len(compact) - len(ext))
        fitted = _fit_stem(clean_stem, collision_tag or sha256[:6], avail_compact, sha256)
        return f"{fitted}{compact}{ext}"

    # verifica == VerificationDecision.SI
    connector = "_con_"
    full_pats = "__".join(clean_pathologies)
    base_stem = f"{clean_stem}_{collision_tag}" if collision_tag else clean_stem
    direct = f"{base_stem}{connector}{full_pats}{ext}"
    if len(direct) <= budget:
        return direct

    # 1. Intentar acortar primero el stem si es muy largo manteniendo todas las patologías
    min_preferred_stem = min(len(base_stem), 24 if not collision_tag else 16 + len(collision_tag) + 1)
    avail_for_stem_full = budget - len(connector) - len(full_pats) - len(ext)
    if avail_for_stem_full >= max(12, min_preferred_stem):
        fitted_stem = _fit_stem(clean_stem, collision_tag, avail_for_stem_full, sha256)
        candidate = f"{fitted_stem}{connector}{full_pats}{ext}"
        if len(candidate) <= budget:
            return candidate

    # 2. Acortar stem a un tamaño razonable y resumir la lista de patologías sin perder determinismo
    stem_cap = min(len(base_stem), max(14, min(28, (budget - len(connector) - len(ext)) // 3)))
    if collision_tag and stem_cap < len(collision_tag) + 5:
        stem_cap = min(budget - len(connector) - len(ext) - 10, len(collision_tag) + 6)
    stem_cap = max(4, stem_cap)
    fitted_stem = _fit_stem(clean_stem, collision_tag, stem_cap, sha256)

    avail_pats = budget - len(fitted_stem) - len(connector) - len(ext)
    pats_hash = hashlib.sha256(";".join(clean_pathologies).encode("utf-8")).hexdigest()[:6]

    # Seleccionar tantas patologías completas como quepan junto al resumen __yNmas_<hash6>
    kept: list[str] = []
    for idx, pat in enumerate(clean_pathologies):
        remaining = len(clean_pathologies) - (idx + 1)
        tail = f"__y{remaining}mas_{pats_hash}" if remaining > 0 else ""
        trial = "__".join([*kept, pat]) + tail
        if len(trial) <= avail_pats:
            kept.append(pat)
        else:
            break

    if kept:
        remaining = len(clean_pathologies) - len(kept)
        pat_segment = "__".join(kept) + (f"__y{remaining}mas_{pats_hash}" if remaining > 0 else "")
    else:
        # Ni la primera patología completa cabe con __yNmas_<hash6>: truncar con hash determinista
        n_total = len(clean_pathologies)
        tag = f"_{n_total}pat_{pats_hash}"
        first_room = avail_pats - len(tag)
        if first_room >= 4:
            pat_segment = f"{clean_pathologies[0][:first_room].rstrip('._-')}{tag}"
        elif avail_pats >= len(pats_hash) + 2:
            pat_segment = f"p_{pats_hash}"[:avail_pats]
        else:
            pat_segment = pats_hash[: max(1, avail_pats)]

    candidate = f"{fitted_stem}{connector}{pat_segment}{ext}"
    if len(candidate) > budget:
        # Salvaguarda final estricta para nunca exceder budget preservando collision_tag si existe
        hard_room = budget - len(ext) - len(pats_hash) - len(connector)
        if hard_room >= 1:
            short_stem = _fit_stem(clean_stem, collision_tag, hard_room, sha256) or "img"
            candidate = f"{short_stem}{connector}{pats_hash}{ext}"
        if len(candidate) > budget:
            stem_only_room = max(1, budget - len(ext))
            fallback_token = collision_tag if collision_tag else sha256
            if len(fallback_token) <= stem_only_room:
                stem_only = fallback_token
            elif "_" in fallback_token:
                head, tail = fallback_token.rsplit("_", 1)
                suf = f"_{tail}"
                stem_only = f"{head[: max(0, stem_only_room - len(suf))]}{suf}"[-stem_only_room:]
            else:
                stem_only = fallback_token[-stem_only_room:]
            candidate = f"{stem_only}{ext}"
    return candidate


def build_feedback_filename(
    original_filename: str,
    verifica: VerificationDecision,
    pathologies: Sequence[str],
    *,
    sha256: str,
    target_dir: Path | None = None,
    owner_sha256_lookup: Callable[[str], str | None] | None = None,
    max_path_length: int = 240,
    max_filename_length: int = 140,
) -> str:
    """Genera el nombre exportado:
    - SI:  nombreImagen_con_<Patologia1__Patologia2>.<ext>
    - NO:  nombreImagen_sin_patologia.<ext>
    Sanitiza caracteres problemáticos, evita colisiones entre distintos sha256 y respeta MAX_PATH de Windows.
    """
    if verifica == VerificationDecision.OMITIR:
        raise ValueError("No se genera nombre de imagen exportada cuando Verifica = OMITIR.")

    clean_pathologies = [sanitize_token(p, fallback="Patologia") for p in pathologies if str(p).strip()]
    if verifica == VerificationDecision.SI and not clean_pathologies:
        raise ValueError("Cuando Verifica = SI debe indicarse al menos una patología para generar el nombre.")

    p = Path(original_filename)
    clean_stem = sanitize_token(p.stem, fallback=f"imagen_{sha256[:8]}")
    ext = sanitize_extension(p.suffix or ".png")

    budget = max_filename_length
    if target_dir is not None:
        dir_str = str(Path(target_dir).resolve())
        remaining = max_path_length - (len(dir_str) + 1)
        if remaining < 20:
            raise ValueError(
                f"La carpeta destino '{dir_str}' es demasiado larga para mantener rutas seguras en Windows "
                f"(longitud actual {len(dir_str)}, límite seguro {max_path_length}). "
                "Elija una carpeta más corta para feedback_dataset."
            )
        budget = min(budget, remaining)

    # Intento 1: sin desambiguación de hash
    candidate = _assemble_candidate_name(
        clean_stem=clean_stem,
        collision_tag="",
        verifica=verifica,
        clean_pathologies=clean_pathologies,
        ext=ext,
        sha256=sha256,
        budget=budget,
    )

    if owner_sha256_lookup is None:
        return candidate

    owner = owner_sha256_lookup(candidate)
    if owner is None or owner == sha256:
        return candidate

    seen_candidates: set[str] = {candidate}

    # Colisión con otra fotografía diferente (distinto sha256): añadir sha256[:8]
    for tag in (sha256[:8], sha256[:12], sha256[:16]):
        candidate = _assemble_candidate_name(
            clean_stem=clean_stem,
            collision_tag=tag,
            verifica=verifica,
            clean_pathologies=clean_pathologies,
            ext=ext,
            sha256=sha256,
            budget=budget,
        )
        if candidate in seen_candidates:
            continue
        seen_candidates.add(candidate)
        owner = owner_sha256_lookup(candidate)
        if owner is None or owner == sha256:
            return candidate

    # Fallback determinista acotado (sin posibilidad de bucle infinito ante presupuestos muy cortos)
    max_attempts = 10_000
    stagnant = 0
    for counter in range(2, max_attempts + 2):
        produced_new = False
        for tag in (f"{sha256[:8]}_{counter}", f"c{counter}"):
            candidate = _assemble_candidate_name(
                clean_stem=clean_stem,
                collision_tag=tag,
                verifica=verifica,
                clean_pathologies=clean_pathologies,
                ext=ext,
                sha256=sha256,
                budget=budget,
            )
            if candidate in seen_candidates:
                continue
            seen_candidates.add(candidate)
            produced_new = True
            owner = owner_sha256_lookup(candidate)
            if owner is None or owner == sha256:
                return candidate
        if produced_new:
            stagnant = 0
        else:
            stagnant += 1
            if stagnant >= 5:
                break

    raise ValueError(
        f"No se pudo generar un nombre de archivo libre de colisiones para '{original_filename}' "
        f"dentro del presupuesto de longitud ({budget} caracteres)."
    )
