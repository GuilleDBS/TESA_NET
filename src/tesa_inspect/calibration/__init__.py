"""Calibración espacial por fotografía y presupuesto de incertidumbre GUM."""

from tesa_inspect.calibration.aruco_board import (
    detect_and_rectify_aruco_frame,
    generate_aruco_frame_board,
)
from tesa_inspect.calibration.manual_scale import (
    calibrate_two_points,
    rescale_px_per_mm,
)
from tesa_inspect.calibration.uncertainty import (
    U_QUANT_PX,
    compute_uncertainty_budget,
    evaluate_resolution_validity,
    optical_feasibility_advice,
)

__all__ = [
    "U_QUANT_PX",
    "calibrate_two_points",
    "compute_uncertainty_budget",
    "detect_and_rectify_aruco_frame",
    "evaluate_resolution_validity",
    "generate_aruco_frame_board",
    "optical_feasibility_advice",
    "rescale_px_per_mm",
]
