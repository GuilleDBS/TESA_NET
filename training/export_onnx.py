"""Calibración de probabilidad (Temperature Scaling), emisión de Model Bundle ONNX y verificación de paridad."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.optimize import minimize_scalar

from tesa_inspect.schemas import ModelCard


def fit_temperature_scaling(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Optimiza la temperatura escalar T > 0 minimizando la entropía cruzada binaria (NLL) en validación."""
    logits = np.asarray(val_logits, dtype=np.float64).reshape(-1)
    y = np.asarray(val_labels, dtype=np.float64).reshape(-1)

    def nll(temp: float) -> float:
        scaled = np.clip(logits / temp, -50.0, 50.0)
        p = 1.0 / (1.0 + np.exp(-scaled))
        p = np.clip(p, 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x) if res.success else 1.0


def select_high_recall_threshold(
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    *,
    min_recall: float = 0.98,
) -> float:
    """Selecciona el umbral más alto que garantiza Recall >= min_recall para minimizar falsos negativos."""
    probs = np.asarray(val_probs, dtype=np.float64).reshape(-1)
    y = np.asarray(val_labels, dtype=np.int32).reshape(-1)
    pos_mask = y == 1
    if not np.any(pos_mask):
        return 0.50

    best_thr = 0.10
    for thr in np.linspace(0.05, 0.95, 181):
        recall = float(np.mean(probs[pos_mask] >= thr))
        if recall >= min_recall:
            best_thr = float(thr)
    return round(best_thr, 3)


def verify_onnx_parity(
    onnx_path: str | Path,
    sample_input: np.ndarray,
    reference_output: np.ndarray,
    *,
    atol: float = 1e-5,
) -> float:
    """Comprueba paridad numérica entre framework de entrenamiento y onnxruntime en CPU."""
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name
    ort_out = np.asarray(session.run([out_name], {in_name: sample_input.astype(np.float32)})[0], dtype=np.float32)
    max_diff = float(np.max(np.abs(ort_out - np.asarray(reference_output, dtype=np.float32))))
    if max_diff > atol:
        raise AssertionError(f"Paridad ONNX excedida: max_abs_diff={max_diff:.2e} > {atol:.2e}")
    return max_diff


def write_model_bundle_card(
    onnx_path: str | Path,
    *,
    model_name: str,
    model_type: str,
    input_size: tuple[int, int],
    temperature: float,
    threshold: float,
    trained_datasets: list[str],
    test_metrics: dict[str, float],
) -> Path:
    """Emite model_card.json con SHA-256 inmutable junto al archivo model.onnx."""
    p = Path(onnx_path).resolve()
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    card = ModelCard(
        model_name=model_name,
        model_type=model_type,  # type: ignore[arg-type]
        input_size=input_size,
        temperature=round(temperature, 4),
        threshold=round(threshold, 4),
        sha256=h,
        onnx_filename=p.name,
        trained_datasets=trained_datasets,
        test_metrics=test_metrics,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
    )
    card_path = p.with_name("model_card.json")
    card_path.write_text(json.dumps(card.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8")
    return card_path
