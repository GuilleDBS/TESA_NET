"""Carga determinista de datasets con split agrupado por fotografía origen (sin fuga de parches)."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Sequence

import numpy as np


def require_kaggle_credentials_from_env() -> tuple[str, str]:
    """Lee credenciales Kaggle exclusivamente desde variables de entorno (nunca hardcodeadas)."""
    user = os.environ.get("KAGGLE_USERNAME", "").strip()
    key = os.environ.get("KAGGLE_KEY", "").strip()
    if not user or not key:
        raise EnvironmentError(
            "Faltan credenciales de Kaggle en variables de entorno (KAGGLE_USERNAME y KAGGLE_KEY). "
            "No incrustar tokens en código fuente ni notebooks."
        )
    return user, key


def infer_source_group_id(filename: str) -> str:
    """Agrupa parches procedentes de la misma fotografía origen (ej. '00123_1.jpg' -> '00123')."""
    stem = Path(filename).stem
    # Patrón común en datasets parcheados (METU / SDNET / Özgenel): prefijo antes de '_' o '-'
    match = re.match(r"^([A-Za-z0-9]+?)(?:[_-]\d+)+$", stem)
    if match:
        return match.group(1)
    return stem


def grouped_train_val_test_split(
    paths: Sequence[Path],
    labels: Sequence[int],
    *,
    groups: Sequence[str] | None = None,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[int], list[int], list[int]]:
    """Divide índices en train/val/test garantizando que ningún grupo (foto origen) cruce splits."""
    if len(paths) != len(labels):
        raise ValueError("paths y labels deben tener la misma longitud.")
    if val_ratio <= 0 or test_ratio <= 0 or (val_ratio + test_ratio) >= 0.9:
        raise ValueError("Proporciones val_ratio y test_ratio inválidas.")

    grp_ids = list(groups) if groups is not None else [infer_source_group_id(p.name) for p in paths]
    unique_groups = sorted(set(grp_ids))
    rng = np.random.default_rng(seed)
    shuffled = list(rng.permutation(unique_groups))

    n_total = len(shuffled)
    if n_total >= 3:
        n_test = max(1, int(round(n_total * test_ratio)))
        n_val = max(1, int(round(n_total * val_ratio)))
        while n_test + n_val >= n_total:
            if n_val >= n_test and n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break
    else:
        n_test = 0
        n_val = 0

    test_groups = set(shuffled[:n_test])
    val_groups = set(shuffled[n_test : n_test + n_val])
    train_groups = set(shuffled[n_test + n_val :])

    train_idx = [i for i, g in enumerate(grp_ids) if g in train_groups]
    val_idx = [i for i, g in enumerate(grp_ids) if g in val_groups]
    test_idx = [i for i, g in enumerate(grp_ids) if g in test_groups]
    return train_idx, val_idx, test_idx
