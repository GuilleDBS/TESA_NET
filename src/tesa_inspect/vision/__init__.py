"""Motor de visión e inferencia ONNX (sin TensorFlow en el ejecutable) + segmentación clásica multiescala."""

from tesa_inspect.vision.inference_onnx import OnnxInspectionEngine, VisionOutput, run_classic_vision_fallback
from tesa_inspect.vision.segmentation_classic import segment_cracks_classic
from tesa_inspect.vision.segmentation_native import decode_probability_mask

__all__ = [
    "OnnxInspectionEngine",
    "VisionOutput",
    "decode_probability_mask",
    "run_classic_vision_fallback",
    "segment_cracks_classic",
]
