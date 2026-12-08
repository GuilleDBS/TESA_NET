"""Motor de inferencia determinista ONNX Runtime (tiling solapado y segmentación nativa) sin TensorFlow."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from tesa_inspect.schemas import MLPrediction, ModelCard
from tesa_inspect.vision.segmentation_classic import segment_cracks_classic
from tesa_inspect.vision.segmentation_native import decode_probability_mask


@dataclass
class VisionOutput:
    """Salida unificada del motor de visión (ONNX o clásico offline)."""

    ml_prediction: MLPrediction
    binary_mask: np.ndarray        # bool (H, W)
    prob_map: np.ndarray           # float32 (H, W) en [0, 1]
    use_prob_for_width: bool       # True solo para segmentación semántica nativa


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _generate_tile_coords(length: int, tile_size: int, overlap: float) -> list[int]:
    """Genera coordenadas de inicio de ventanas deslizantes cubriendo el 100 % del eje."""
    if length <= tile_size:
        return [0]
    stride = max(1, int(round(tile_size * (1.0 - overlap))))
    coords = list(range(0, length - tile_size + 1, stride))
    if coords[-1] != length - tile_size:
        coords.append(length - tile_size)
    return coords


class OnnxInspectionEngine:
    """Carga un Model Bundle ONNX (model.onnx + model_card.json) y ejecuta inferencia por tiling en CPU."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        verify_sha256: bool = True,
        certainty_threshold: float = 0.80,
    ) -> None:
        p = Path(model_path).resolve()
        if p.is_dir():
            card_path = p / "model_card.json"
            if card_path.is_file():
                card_data = json.loads(card_path.read_text(encoding="utf-8"))
                self.model_card = ModelCard.model_validate(card_data)
                onnx_name = self.model_card.onnx_filename or "model.onnx"
                onnx_path = p / onnx_name
            else:
                onnx_candidates = sorted(p.glob("*.onnx"))
                if not onnx_candidates:
                    raise FileNotFoundError(f"No se encontró ningún archivo .onnx en {p}")
                onnx_path = onnx_candidates[0]
                self.model_card = ModelCard(
                    model_name=onnx_path.stem,
                    model_type="classifier_tiling",
                    onnx_filename=onnx_path.name,
                )
        else:
            onnx_path = p
            card_path = onnx_path.with_name("model_card.json")
            if card_path.is_file():
                self.model_card = ModelCard.model_validate(json.loads(card_path.read_text(encoding="utf-8")))
            else:
                self.model_card = ModelCard(
                    model_name=onnx_path.stem,
                    model_type="classifier_tiling",
                    onnx_filename=onnx_path.name,
                )

        if not onnx_path.is_file():
            raise FileNotFoundError(f"Archivo ONNX no encontrado: {onnx_path}")

        actual_sha = _sha256_file(onnx_path)
        if verify_sha256 and self.model_card.sha256 and self.model_card.sha256.lower() != actual_sha.lower():
            raise ValueError(
                f"Fallo de integridad SHA-256 en {onnx_path.name}: esperado {self.model_card.sha256}, "
                f"calculado {actual_sha}."
            )
        self.model_sha256 = actual_sha
        if self.model_card.sha256 is None:
            self.model_card.sha256 = actual_sha

        self.certainty_threshold = float(certainty_threshold)
        self.onnx_path = onnx_path
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_meta = self.session.get_inputs()[0]
        self.input_name = self.input_meta.name
        self.output_name = self.session.get_outputs()[0].name
        self.is_nchw = self._detect_nchw(self.input_meta.shape)
        self.tile_h, self.tile_w = self._resolve_tile_size(self.input_meta.shape, self.model_card.input_size)
        raw_bs = self.input_meta.shape[0] if self.input_meta.shape else None
        self.fixed_batch_size: int | None = int(raw_bs) if isinstance(raw_bs, int) and raw_bs > 0 else None

    @staticmethod
    def _detect_nchw(shape: list[object]) -> bool:
        if len(shape) == 4:
            if shape[1] == 3 and shape[3] != 3:
                return True
            if shape[3] == 3 and shape[1] != 3:
                return False
        return False

    @staticmethod
    def _resolve_tile_size(shape: list[object], fallback: tuple[int, int]) -> tuple[int, int]:
        if len(shape) == 4:
            if shape[1] == 3:
                h_val, w_val = shape[2], shape[3]
            else:
                h_val, w_val = shape[1], shape[2]
            if isinstance(h_val, int) and isinstance(w_val, int) and h_val > 0 and w_val > 0:
                return int(h_val), int(w_val)
        return int(fallback[0]), int(fallback[1])

    def _prepare_batch(self, tiles_rgb: list[np.ndarray]) -> np.ndarray:
        batch = np.stack(tiles_rgb, axis=0).astype(np.float32) / 255.0
        if self.is_nchw:
            batch = np.transpose(batch, (0, 3, 1, 2))
        return np.ascontiguousarray(batch, dtype=np.float32)

    def _run_in_batches(self, tiles_rgb: list[np.ndarray], max_batch_size: int = 16) -> np.ndarray:
        """Ejecuta inferencia en mini-lotes acotados respetando batch estático (evita OOM y errores bs=1)."""
        if not tiles_rgb:
            raise ValueError("tiles_rgb no puede estar vacío en _run_in_batches.")
        chunk_size = self.fixed_batch_size if self.fixed_batch_size is not None else max(1, int(max_batch_size))
        outputs: list[np.ndarray] = []
        n_total = len(tiles_rgb)
        for start in range(0, n_total, chunk_size):
            chunk_tiles = tiles_rgb[start : start + chunk_size]
            actual_len = len(chunk_tiles)
            batch = self._prepare_batch(chunk_tiles)
            if self.fixed_batch_size is not None and actual_len < self.fixed_batch_size:
                pad_shape = (self.fixed_batch_size - actual_len,) + batch.shape[1:]
                batch = np.concatenate([batch, np.zeros(pad_shape, dtype=np.float32)], axis=0)
            raw_chunk = np.asarray(
                self.session.run([self.output_name], {self.input_name: batch})[0],
                dtype=np.float32,
            )
            outputs.append(raw_chunk[:actual_len])
        return np.concatenate(outputs, axis=0)

    def _infer_logits_to_probs(self, raw_out: np.ndarray) -> np.ndarray:
        temp = float(self.model_card.temperature)
        arr = np.asarray(raw_out, dtype=np.float32)
        # Clasificación binaria con 2 canales de clase (softmax binario): logit_pos - logit_neg
        if arr.ndim == 2 and arr.shape[1] == 2:
            logits = (arr[:, 1] - arr[:, 0]) / temp
            return _sigmoid(logits)
        return _sigmoid(arr / temp)

    def _extract_segmentation_probs(self, raw_out: np.ndarray) -> np.ndarray:
        """Convierte salidas de segmentación (1 o 2 canales, NCHW o NHWC) en probabilidades (N, H, W)."""
        temp = float(self.model_card.temperature)
        arr = np.asarray(raw_out, dtype=np.float32)
        if arr.ndim == 3:
            return _sigmoid(arr / temp)
        if arr.ndim != 4:
            raise ValueError(f"Forma de salida de segmentación ONNX no soportada: {arr.shape}")

        c_first = arr.shape[1] in (1, 2) and (arr.shape[3] not in (1, 2) or self.is_nchw)
        if c_first:
            if arr.shape[1] == 2:
                logits = (arr[:, 1, :, :] - arr[:, 0, :, :]) / temp
            else:
                logits = arr[:, 0, :, :] / temp
        else:
            if arr.shape[3] == 2:
                logits = (arr[:, :, :, 1] - arr[:, :, :, 0]) / temp
            else:
                logits = arr[:, :, :, 0] / temp
        return _sigmoid(logits)

    def predict(
        self,
        rgb: np.ndarray,
        *,
        roi_mask: np.ndarray | None = None,
        tile_overlap: float = 0.50,
        roi_prob_threshold: float = 0.35,
        min_area_px: int = 15,
        max_batch_size: int = 16,
    ) -> VisionOutput:
        """Ejecuta inferencia por ventanas deslizantes sobre la resolución nativa sin deformación global."""
        h, w = rgb.shape[:2]
        roi = None
        if roi_mask is not None:
            roi = roi_mask.astype(bool)
            if roi.shape != (h, w):
                roi = cv2.resize(roi.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)

        ys = _generate_tile_coords(h, self.tile_h, tile_overlap)
        xs = _generate_tile_coords(w, self.tile_w, tile_overlap)

        tiles: list[np.ndarray] = []
        boxes: list[tuple[int, int, int, int]] = []
        for y0 in ys:
            for x0 in xs:
                y1 = min(h, y0 + self.tile_h)
                x1 = min(w, x0 + self.tile_w)
                if roi is not None and not np.any(roi[y0:y1, x0:x1]):
                    continue
                crop = rgb[y0:y1, x0:x1]
                if crop.shape[0] != self.tile_h or crop.shape[1] != self.tile_w:
                    interp = cv2.INTER_AREA if (crop.shape[0] > self.tile_h or crop.shape[1] > self.tile_w) else cv2.INTER_LINEAR
                    crop_resized = cv2.resize(crop, (self.tile_w, self.tile_h), interpolation=interp)
                else:
                    crop_resized = crop
                tiles.append(crop_resized)
                boxes.append((y0, x0, y1, x1))

        if not tiles:
            output_shape = self.session.get_outputs()[0].shape
            is_segmentation = (self.model_card.model_type == "segmentation") or (
                isinstance(output_shape, (list, tuple)) and len(output_shape) == 4
            )
            prob_map = np.zeros((h, w), dtype=np.float32)
            binary_mask = np.zeros((h, w), dtype=bool)
            global_prob = 0.0
            backend_name = "onnx_segmentation" if is_segmentation else "onnx_classifier_tiling"
            use_prob_for_width = is_segmentation
        else:
            raw_out = self._run_in_batches(tiles, max_batch_size=max_batch_size)

            prob_acc = np.zeros((h, w), dtype=np.float32)
            weight_acc = np.zeros((h, w), dtype=np.float32)
            tile_probs: list[float] = []

            is_segmentation = (self.model_card.model_type == "segmentation") or (raw_out.ndim == 4)

            if is_segmentation:
                probs_batch = self._extract_segmentation_probs(raw_out)
                for idx, (y0, x0, y1, x1) in enumerate(boxes):
                    pm = probs_batch[idx]
                    if pm.shape != (y1 - y0, x1 - x0):
                        pm = cv2.resize(pm.astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
                    prob_acc[y0:y1, x0:x1] += pm
                    weight_acc[y0:y1, x0:x1] += 1.0
                    tile_probs.append(float(np.max(pm)))

                prob_map = np.divide(prob_acc, np.maximum(weight_acc, 1e-6))
                if roi is not None:
                    prob_map = np.where(roi, prob_map, 0.0)
                binary_mask = decode_probability_mask(
                    prob_map,
                    threshold=self.model_card.threshold,
                    min_area_px=min_area_px,
                )
                if roi is not None:
                    binary_mask = binary_mask & roi
                    global_prob = float(np.max(prob_map[roi])) if np.any(roi) else 0.0
                else:
                    global_prob = float(np.max(prob_map)) if prob_map.size else 0.0
                backend_name = "onnx_segmentation"
                use_prob_for_width = True
            else:
                probs_1d = self._infer_logits_to_probs(raw_out).reshape(-1)
                for idx, (y0, x0, y1, x1) in enumerate(boxes):
                    p_val = float(probs_1d[idx])
                    tile_probs.append(p_val)
                    prob_acc[y0:y1, x0:x1] += p_val
                    weight_acc[y0:y1, x0:x1] += 1.0

                prob_map = np.divide(prob_acc, np.maximum(weight_acc, 1e-6))
                if roi is not None:
                    prob_map = np.where(roi, prob_map, 0.0)
                global_prob = float(max(tile_probs)) if tile_probs else 0.0
                predicted_pos = global_prob >= self.model_card.threshold
                effective_roi = prob_map >= min(roi_prob_threshold, self.model_card.threshold)
                if roi is not None:
                    effective_roi = effective_roi & roi

                if predicted_pos and np.any(effective_roi):
                    binary_mask, _ = segment_cracks_classic(
                        rgb,
                        roi_mask=effective_roi,
                        min_area_px=min_area_px,
                    )
                else:
                    binary_mask = np.zeros((h, w), dtype=bool)
                backend_name = "onnx_classifier_tiling"
                use_prob_for_width = False

        certainty = max(global_prob, 1.0 - global_prob)
        is_uncertain = certainty < self.certainty_threshold
        predicted_positive = global_prob >= self.model_card.threshold

        ml_pred = MLPrediction(
            backend=backend_name,  # type: ignore[arg-type]
            model_name=self.model_card.model_name,
            model_sha256=self.model_sha256,
            probability_crack=round(global_prob, 4),
            certainty=round(certainty, 4),
            is_uncertain=is_uncertain,
            predicted_positive=predicted_positive,
            tile_grid=(len(ys), len(xs)),
            threshold_used=self.model_card.threshold,
            temperature_used=self.model_card.temperature,
        )
        return VisionOutput(
            ml_prediction=ml_pred,
            binary_mask=binary_mask,
            prob_map=prob_map.astype(np.float32),
            use_prob_for_width=use_prob_for_width,
        )


def run_classic_vision_fallback(
    rgb: np.ndarray,
    *,
    roi_mask: np.ndarray | None = None,
    min_area_px: int = 15,
    contrast_floor: float = 14.0,
) -> VisionOutput:
    """Ejecuta segmentación clásica multiescala offline cuando no hay Model Bundle ONNX cargado."""
    binary_mask, prob_map = segment_cracks_classic(
        rgb,
        roi_mask=roi_mask,
        contrast_floor=contrast_floor,
        min_area_px=min_area_px,
    )
    has_crack = bool(np.any(binary_mask))
    # En modo clásico puro, probabilidad refleja evidencia de contraste detectada
    prob = float(np.clip(np.percentile(prob_map[binary_mask], 90), 0.75, 0.99)) if has_crack else 0.05
    certainty = max(prob, 1.0 - prob)

    ml_pred = MLPrediction(
        backend="classic_offline",
        model_name="classic_multiscale_offline",
        model_sha256=None,
        probability_crack=round(prob, 4),
        certainty=round(certainty, 4),
        is_uncertain=False,
        predicted_positive=has_crack,
        tile_grid=None,
        threshold_used=0.50,
        temperature_used=1.0,
    )
    return VisionOutput(
        ml_prediction=ml_pred,
        binary_mask=binary_mask,
        prob_map=prob_map,
        use_prob_for_width=False,
    )
