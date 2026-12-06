"""Aplicación de escritorio 100 % offline para Windows (PySide6 / Qt 6) — Flujo UX en 5 pasos."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsEllipseItem,
    QGraphicsLineItem,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from tesa_inspect import __version__
from tesa_inspect.calibration.aruco_board import (
    detect_and_rectify_aruco_frame,
    generate_aruco_frame_board,
)
from tesa_inspect.calibration.manual_scale import calibrate_two_points
from tesa_inspect.calibration.uncertainty import (
    evaluate_resolution_validity,
    optical_feasibility_advice,
)
from tesa_inspect.io.image_loader import LoadedImage, discover_images, load_image
from tesa_inspect.pipeline import BatchRunOutput, InspectionPipeline, SingleImageArtifacts
from tesa_inspect.reporting.overlays import render_inspection_overlay
from tesa_inspect.resources import get_logo_path
from tesa_inspect.schemas import (
    CalibrationMode,
    CalibrationResult,
    ConcreteType,
    CrackActivity,
    ImageMetadata,
    LoadState,
    NormativeContext,
    ProjectInfo,
    ReviewStatus,
    StandardId,
    StructuralElementType,
    TightnessClass,
)
from tesa_inspect.standards.guidance import compute_image_governing_priority
from tesa_inspect.standards.registry import StandardRegistry
from tesa_inspect.ui.feedback_tab import FeedbackVerificationWidget
from tesa_inspect.vision.inference_onnx import OnnxInspectionEngine

# Hoja de estilos sobria unificada (morado/borgoña oscuro + gris carbón + fondo blanco, sin azul ni naranja)
APP_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #FAFAFA;
    color: #1F2937;
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 10pt;
}
QTabWidget::pane {
    border: 1px solid #D1D5DB;
    background: #FFFFFF;
}
QTabBar::tab {
    background: #F3F4F6;
    color: #374151;
    padding: 8px 16px;
    border: 1px solid #D1D5DB;
    border-bottom: none;
    margin-right: 2px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background: #4A1D34;
    color: #FFFFFF;
}
QGroupBox {
    font-weight: 600;
    color: #4A1D34;
    border: 1px solid #D1D5DB;
    border-radius: 4px;
    margin-top: 10px;
    padding-top: 10px;
    background: #FFFFFF;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QPushButton {
    background-color: #4A1D34;
    color: #FFFFFF;
    border: none;
    border-radius: 4px;
    padding: 7px 14px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #632846;
}
QPushButton:disabled {
    background-color: #9CA3AF;
}
QPushButton[secondary="true"] {
    background-color: #E5E7EB;
    color: #1F2937;
}
QPushButton[secondary="true"]:hover {
    background-color: #D1D5DB;
}
QTableWidget {
    background: #FFFFFF;
    gridline-color: #E5E7EB;
    selection-background-color: #F3E8EE;
    selection-color: #1F2937;
}
QHeaderView::section {
    background-color: #F5EEF2;
    color: #4A1D34;
    font-weight: 600;
    padding: 5px;
    border: none;
    border-bottom: 1px solid #4A1D34;
}
"""


def numpy_rgb_to_qpixmap(rgb: np.ndarray) -> QPixmap:
    """Convierte un arreglo NumPy RGB uint8 en QPixmap seguro."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, ch = arr.shape
    bytes_per_line = ch * w
    qimg = QImage(arr.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def numpy_gray_to_qpixmap(gray_f32: np.ndarray) -> QPixmap:
    """Convierte un mapa continuo [0, 1] a RGB visualizable en escala borgoña-crema."""
    g = np.clip(gray_f32 * 255.0, 0, 255).astype(np.uint8)
    # Mapa de intensidad sobrio (fondo oscuro carbón -> morado -> crema brillante en p=1)
    r = np.clip(g.astype(np.float32) * 1.05, 0, 255).astype(np.uint8)
    gr = np.clip(g.astype(np.float32) * 0.55, 0, 255).astype(np.uint8)
    b = np.clip(g.astype(np.float32) * 0.85, 0, 255).astype(np.uint8)
    rgb = np.stack([r, gr, b], axis=-1)
    return numpy_rgb_to_qpixmap(rgb)


@dataclass
class BatchItemState:
    """Estado mutable por fotografía dentro de la sesión interactiva de escritorio."""

    path: Path
    loaded: LoadedImage
    metadata: ImageMetadata = field(default_factory=ImageMetadata)
    calibration: CalibrationResult = field(
        default_factory=lambda: CalibrationResult(mode=CalibrationMode.UNSCALED)
    )
    rectified_preview_rgb: np.ndarray | None = None
    try_aruco_on_run: bool = False
    aruco_frame_mm: float = 250.0
    aruco_marker_mm: float = 30.0


class InteractiveImageCanvas(QGraphicsView):
    """Visor QGraphicsView con zoom suave con rueda y selección interactiva de 2 puntos para calibración."""

    points_changed = Signal(list)  # list[tuple[float, float]]

    def __init__(self, *, allow_point_picking: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)

        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._allow_picking = allow_point_picking
        self._picking_active = False
        self._points: list[tuple[float, float]] = []
        self._overlay_items: list[object] = []

    def set_picking_active(self, active: bool) -> None:
        self._picking_active = active and self._allow_picking
        self.setDragMode(
            QGraphicsView.DragMode.NoDrag if self._picking_active else QGraphicsView.DragMode.ScrollHandDrag
        )
        self.setCursor(Qt.CursorShape.CrossCursor if self._picking_active else Qt.CursorShape.OpenHandCursor)

    def set_pixmap(self, pixmap: QPixmap, *, reset_view: bool = True) -> None:
        self._scene.clear()
        self._overlay_items.clear()
        self._points.clear()
        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._scene.setSceneRect(pixmap.rect())
        if reset_view:
            self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)

    def clear_points(self) -> None:
        for item in self._overlay_items:
            self._scene.removeItem(item)  # type: ignore[arg-type]
        self._overlay_items.clear()
        self._points.clear()
        self.points_changed.emit([])

    def clear_canvas(self) -> None:
        self._scene.clear()
        self._overlay_items.clear()
        self._points.clear()
        self._pixmap_item = None

    def get_points(self) -> list[tuple[float, float]]:
        return list(self._points)

    def _redraw_points(self) -> None:
        for item in self._overlay_items:
            self._scene.removeItem(item)  # type: ignore[arg-type]
        self._overlay_items.clear()

        pen_pt = QPen(QColor("#991B1B"), 2.0)
        pen_line = QPen(QColor("#6B21A8"), 2.2, Qt.PenStyle.DashLine)
        for px, py in self._points:
            ell = QGraphicsEllipseItem(px - 5.0, py - 5.0, 10.0, 10.0)
            ell.setPen(pen_pt)
            ell.setBrush(QColor(255, 255, 255, 190))
            self._scene.addItem(ell)
            self._overlay_items.append(ell)

        if len(self._points) == 2:
            (x1, y1), (x2, y2) = self._points
            line = QGraphicsLineItem(x1, y1, x2, y2)
            line.setPen(pen_line)
            self._scene.addItem(line)
            self._overlay_items.append(line)

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if self._picking_active and event.button() == Qt.MouseButton.LeftButton and self._pixmap_item is not None:
            scene_pos: QPointF = self.mapToScene(event.position().toPoint())
            rect = self._pixmap_item.boundingRect()
            if rect.contains(scene_pos):
                if len(self._points) >= 2:
                    self._points.clear()
                self._points.append((float(scene_pos.x()), float(scene_pos.y())))
                self._redraw_points()
                self.points_changed.emit(list(self._points))
                return
        super().mousePressEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:  # type: ignore[override]
        factor = 1.18 if event.angleDelta().y() > 0 else (1.0 / 1.18)
        self.scale(factor, factor)


class InspectionWorker(QThread):
    """Hilo en segundo plano para ejecutar el pipeline de inspección sin congelar la interfaz."""

    progress = Signal(int, int, str)
    finished_ok = Signal(list)
    failed = Signal(str)

    def __init__(
        self,
        pipeline: InspectionPipeline,
        items: list[BatchItemState],
        normative_context: NormativeContext,
    ) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.items = items
        self.normative_context = normative_context

    def run(self) -> None:
        try:
            results: list[SingleImageArtifacts] = []
            total = len(self.items)
            for idx, item in enumerate(self.items, start=1):
                self.progress.emit(idx, total, item.loaded.filename)
                if item.try_aruco_on_run:
                    # Ejecutar rectificación real ArUco en pipeline (nunca bloquearla con calibration_override)
                    cal_override = None
                else:
                    cal_override = item.calibration if item.calibration.mode != CalibrationMode.UNSCALED else None
                art = self.pipeline.inspect_single_image(
                    item.path,
                    self.normative_context,
                    metadata=item.metadata,
                    calibration_override=cal_override,
                    try_aruco=item.try_aruco_on_run,
                    aruco_frame_mm=item.aruco_frame_mm,
                    aruco_marker_mm=item.aruco_marker_mm,
                    index=idx,
                )
                results.append(art)
            self.finished_ok.emit(results)
        except Exception as exc:
            self.failed.emit(str(exc))


class TesaDesktopWindow(QMainWindow):
    """Ventana principal de TESA_NET Desktop (6 pasos: Proyecto -> Lote -> Calibración -> Revisión -> Exportar -> Retroalimentación)."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"TESA_NET — Inspección Estructural de Fisuras v{__version__} (Offline)")
        self.resize(1320, 840)

        self.registry = StandardRegistry()
        self.batch_items: list[BatchItemState] = []
        self.artifacts: list[SingleImageArtifacts] = []
        self.onnx_model_path: Path | None = None
        self.last_export: BatchRunOutput | None = None
        self._worker: InspectionWorker | None = None

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        self._build_step1_project_tab()
        self._build_step2_batch_tab()
        self._build_step3_calibration_tab()
        self._build_step4_review_tab()
        self._build_step5_export_tab()
        self._build_step6_feedback_tab()

        self._refresh_normative_controls()

    # ------------------------------------------------------------------
    # PASO 1: PROYECTO Y MARCO NORMATIVO
    # ------------------------------------------------------------------
    def _build_step1_project_tab(self) -> None:
        page = QWidget()
        root = QVBoxLayout(page)

        # Cabecera con logo
        hdr = QHBoxLayout()
        title_lbl = QLabel("Paso 1. Datos del Proyecto y Marco Normativo")
        title_font = QFont("Segoe UI", 13, QFont.Weight.Bold)
        title_lbl.setFont(title_font)
        title_lbl.setStyleSheet("color: #4A1D34;")
        hdr.addWidget(title_lbl)
        hdr.addStretch(1)

        logo_path = get_logo_path()
        if logo_path is not None:
            logo_lbl = QLabel()
            pix = QPixmap(str(logo_path)).scaledToHeight(56, Qt.TransformationMode.SmoothTransformation)
            logo_lbl.setPixmap(pix)
            hdr.addWidget(logo_lbl)
        root.addLayout(hdr)

        cols = QHBoxLayout()

        # Columna izquierda: Proyecto + Modelo ONNX
        left_col = QVBoxLayout()
        grp_proj = QGroupBox("Información general de la inspección")
        form_p = QFormLayout(grp_proj)
        self.ed_project = QLineEdit("Inspección de Hormigón Estructural")
        self.ed_structure = QLineEdit()
        self.ed_client = QLineEdit()
        self.ed_inspector = QLineEdit()
        self.ed_location = QLineEdit()
        form_p.addRow("Nombre del proyecto:", self.ed_project)
        form_p.addRow("Estructura / Elemento:", self.ed_structure)
        form_p.addRow("Cliente / Propietario:", self.ed_client)
        form_p.addRow("Inspector responsable:", self.ed_inspector)
        form_p.addRow("Ubicación:", self.ed_location)
        left_col.addWidget(grp_proj)

        grp_ml = QGroupBox("Motor de visión offline (ONNX Runtime o Clásico Multiescala)")
        ml_lay = QVBoxLayout(grp_ml)
        self.lbl_model = QLabel("Modo actual: Segmentación clásica multiescala offline (sin archivo .onnx)")
        self.lbl_model.setWordWrap(True)
        btn_row = QHBoxLayout()
        btn_sel_model = QPushButton("Cargar Model Bundle (.onnx)")
        btn_sel_model.clicked.connect(self._select_onnx_model)
        btn_clear_model = QPushButton("Usar modo clásico")
        btn_clear_model.setProperty("secondary", True)
        btn_clear_model.clicked.connect(self._clear_onnx_model)
        btn_row.addWidget(btn_sel_model)
        btn_row.addWidget(btn_clear_model)
        ml_lay.addWidget(self.lbl_model)
        ml_lay.addLayout(btn_row)
        left_col.addWidget(grp_ml)
        left_col.addStretch(1)
        cols.addLayout(left_col, 1)

        # Columna derecha: Marco Normativo Reactivo
        right_col = QVBoxLayout()
        grp_norm = QGroupBox("Selección normativa (ACI 224R-01 / Eurocódigo 2)")
        form_n = QFormLayout(grp_norm)

        self.cmb_primary_std = QComboBox()
        for item in self.registry.list_standards():
            self.cmb_primary_std.addItem(item["name"], item["id"])
        self.cmb_primary_std.currentIndexChanged.connect(self._refresh_normative_controls)

        self.chk_dual = QCheckBox("Activar evaluación Dual (comparar dos normas simultáneamente)")
        self.chk_dual.stateChanged.connect(self._refresh_normative_controls)

        self.cmb_secondary_std = QComboBox()
        for item in self.registry.list_standards():
            self.cmb_secondary_std.addItem(item["name"], item["id"])
        self.cmb_secondary_std.setCurrentIndex(1)
        self.cmb_secondary_std.currentIndexChanged.connect(self._refresh_normative_controls)

        self.cmb_aci_exp = QComboBox()
        for key, label, lim in self.registry.list_aci_exposures():
            self.cmb_aci_exp.addItem(f"{label} ({lim:.2f} mm)", key)
        self.cmb_aci_exp.setCurrentIndex(1)
        self.cmb_aci_exp.currentIndexChanged.connect(self._update_normative_preview)

        self.cmb_ec2_exp = QComboBox()
        for key, label in self.registry.list_ec2_exposures():
            self.cmb_ec2_exp.addItem(label, key)
        self.cmb_ec2_exp.setCurrentIndex(3)  # XC3
        self.cmb_ec2_exp.currentIndexChanged.connect(self._update_normative_preview)

        self.cmb_concrete = QComboBox()
        self.cmb_concrete.addItem("Hormigón armado (HA)", ConcreteType.ARMADO.value)
        self.cmb_concrete.addItem("Pretensado con tendones no adherentes", ConcreteType.PRETENSADO_NO_ADHERENTE.value)
        self.cmb_concrete.addItem("Pretensado con tendones adherentes", ConcreteType.PRETENSADO_ADHERENTE.value)
        self.cmb_concrete.currentIndexChanged.connect(self._update_normative_preview)

        self.cmb_tightness = QComboBox()
        for key, label in self.registry.list_ec2_part3_classes():
            self.cmb_tightness.addItem(label, key)
        self.cmb_tightness.setCurrentIndex(1)  # clase_1
        self.cmb_tightness.currentIndexChanged.connect(self._update_normative_preview)

        self.spn_hd_h = QDoubleSpinBox()
        self.spn_hd_h.setRange(0.5, 100.0)
        self.spn_hd_h.setSingleStep(1.0)
        self.spn_hd_h.setValue(10.0)
        self.spn_hd_h.valueChanged.connect(self._update_normative_preview)

        self.cmb_load_state = QComboBox()
        for ls in LoadState:
            self.cmb_load_state.addItem(ls.value, ls.value)

        self.cmb_activity = QComboBox()
        for act in CrackActivity:
            self.cmb_activity.addItem(act.value, act.value)

        self.cmb_gov_metric = QComboBox()
        self.cmb_gov_metric.addItem("Percentil 98 (p98 — recomendado)", "p98")
        self.cmb_gov_metric.addItem("Percentil 95 (p95)", "p95")
        self.cmb_gov_metric.addItem("Máximo sin cruces T/X", "max_no_junctions")

        form_n.addRow("Norma principal:", self.cmb_primary_std)
        form_n.addRow("", self.chk_dual)
        form_n.addRow("Norma secundaria:", self.cmb_secondary_std)
        form_n.addRow("Exposición ACI 224R-01:", self.cmb_aci_exp)
        form_n.addRow("Clase EN 206 (EC2:2004):", self.cmb_ec2_exp)
        form_n.addRow("Tipo de hormigón:", self.cmb_concrete)
        form_n.addRow("Estanqueidad (EN 1992-3):", self.cmb_tightness)
        form_n.addRow("Gradiente hidráulico h_D/h:", self.spn_hd_h)
        form_n.addRow("Estado de carga en inspección:", self.cmb_load_state)
        form_n.addRow("Actividad de fisura por defecto:", self.cmb_activity)
        form_n.addRow("Métrica de ancho gobernante:", self.cmb_gov_metric)
        right_col.addWidget(grp_norm)

        self.txt_norm_preview = QPlainTextEdit()
        self.txt_norm_preview.setReadOnly(True)
        self.txt_norm_preview.setMaximumHeight(165)
        right_col.addWidget(self.txt_norm_preview)
        cols.addLayout(right_col, 1)

        root.addLayout(cols)

        nav = QHBoxLayout()
        nav.addStretch(1)
        btn_next = QPushButton("Continuar al Paso 2 (Cargar imágenes) ->")
        btn_next.clicked.connect(lambda: self.tabs.setCurrentIndex(1))
        nav.addWidget(btn_next)
        root.addLayout(nav)

        self.tabs.addTab(page, "1. Proyecto y Norma")

    def _select_onnx_model(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar modelo ONNX", "", "Modelos ONNX (*.onnx)"
        )
        if path_str:
            self.onnx_model_path = Path(path_str)
            self.lbl_model.setText(f"Model Bundle ONNX seleccionado: {self.onnx_model_path.name}")

    def _clear_onnx_model(self) -> None:
        self.onnx_model_path = None
        self.lbl_model.setText("Modo actual: Segmentación clásica multiescala offline (sin archivo .onnx)")

    def _build_normative_context(self) -> NormativeContext:
        p_std = StandardId(self.cmb_primary_std.currentData())
        s_std = StandardId(self.cmb_secondary_std.currentData()) if self.chk_dual.isChecked() else None
        if s_std == p_std:
            s_std = None
        return NormativeContext(
            primary_standard=p_std,
            secondary_standard=s_std,
            aci_exposure=str(self.cmb_aci_exp.currentData()),
            ec2_exposure=str(self.cmb_ec2_exp.currentData()),
            concrete_type=ConcreteType(self.cmb_concrete.currentData()),
            tightness_class=TightnessClass(self.cmb_tightness.currentData()),
            ratio_hD_h=float(self.spn_hd_h.value()),
            load_state=LoadState(self.cmb_load_state.currentData()),
            crack_activity=CrackActivity(self.cmb_activity.currentData()),
            governing_width_metric=str(self.cmb_gov_metric.currentData()),  # type: ignore[arg-type]
        )

    def _refresh_normative_controls(self) -> None:
        self.cmb_secondary_std.setEnabled(self.chk_dual.isChecked())
        active = {StandardId(self.cmb_primary_std.currentData())}
        if self.chk_dual.isChecked():
            active.add(StandardId(self.cmb_secondary_std.currentData()))

        self.cmb_aci_exp.setEnabled(StandardId.ACI_224R_01 in active)
        self.cmb_ec2_exp.setEnabled(StandardId.EC2_2004 in active)
        self.cmb_tightness.setEnabled(StandardId.EC2_PART3 in active)
        self.spn_hd_h.setEnabled(
            StandardId.EC2_PART3 in active
            and TightnessClass(self.cmb_tightness.currentData()) == TightnessClass.CLASE_1
        )
        self._update_normative_preview()

    def _update_normative_preview(self) -> None:
        try:
            ctx = self._build_normative_context()
            self.spn_hd_h.setEnabled(
                (StandardId.EC2_PART3 in {ctx.primary_standard, ctx.secondary_standard})
                and ctx.tightness_class == TightnessClass.CLASE_1
            )
            lines: list[str] = []
            targets = [ctx.primary_standard]
            if ctx.secondary_standard is not None:
                targets.append(ctx.secondary_standard)
            for sid in targets:
                res = self.registry.resolve_limit(sid, ctx)
                lim_txt = f"{res.limit_mm:.3f} mm" if res.limit_mm is not None else "No numérico / N/A"
                lines.append(f"[{res.standard_name}] {res.exposure_or_class} -> Límite guía: {lim_txt}")
                lines.append("  " + optical_feasibility_advice(res.limit_mm, None))
                for note in res.notes[:2]:
                    lines.append(f"  Nota: {note}")
            self.txt_norm_preview.setPlainText("\n".join(lines))
        except Exception as exc:
            self.txt_norm_preview.setPlainText(f"Configuración normativa pendiente: {exc}")

    # ------------------------------------------------------------------
    # PASO 2: LOTE DE IMÁGENES Y METADATOS
    # ------------------------------------------------------------------
    def _build_step2_batch_tab(self) -> None:
        page = QWidget()
        root = QVBoxLayout(page)

        top = QHBoxLayout()
        btn_add_files = QPushButton("Agregar fotografías...")
        btn_add_files.clicked.connect(self._add_image_files)
        btn_add_folder = QPushButton("Agregar carpeta...")
        btn_add_folder.clicked.connect(self._add_image_folder)
        btn_clear = QPushButton("Vaciar lote")
        btn_clear.setProperty("secondary", True)
        btn_clear.clicked.connect(self._clear_batch)
        top.addWidget(btn_add_files)
        top.addWidget(btn_add_folder)
        top.addWidget(btn_clear)
        top.addStretch(1)
        root.addLayout(top)

        self.tbl_batch = QTableWidget(0, 7)
        self.tbl_batch.setHorizontalHeaderLabels(
            ["ID", "Archivo", "Resolución nativa", "QA", "Elemento estructural", "Ubicación", "Calibración"]
        )
        self.tbl_batch.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        root.addWidget(self.tbl_batch)

        nav = QHBoxLayout()
        nav.addStretch(1)
        btn_next = QPushButton("Continuar al Paso 3 (Calibración espacial) ->")
        btn_next.clicked.connect(self._go_to_calibration_tab)
        nav.addWidget(btn_next)
        root.addLayout(nav)

        self.tabs.addTab(page, "2. Lote y Metadatos")

    def _add_paths(self, paths: list[Path]) -> None:
        existing = {item.path.resolve() for item in self.batch_items}
        failed_files: list[str] = []
        for p in paths:
            rp = p.resolve()
            if rp in existing:
                continue
            try:
                loaded = load_image(rp, index=len(self.batch_items) + 1)
            except Exception as exc:
                failed_files.append(f"{p.name}: {exc}")
                continue
            self.batch_items.append(BatchItemState(path=rp, loaded=loaded))
            existing.add(rp)
        self._refresh_batch_table()
        self._refresh_calibration_selector()
        if failed_files:
            QMessageBox.warning(
                self,
                "Imágenes omitidas",
                "No se pudieron cargar algunos archivos:\n" + "\n".join(failed_files[:10]),
            )

    def _add_image_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Seleccionar fotografías de inspección",
            "",
            "Imágenes (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp)",
        )
        if files:
            self._add_paths([Path(f) for f in files])

    def _add_image_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Seleccionar carpeta de fotografías")
        if folder:
            found = discover_images([Path(folder)])
            self._add_paths(found)

    def _clear_batch(self) -> None:
        self.batch_items.clear()
        self.artifacts.clear()
        self._refresh_batch_table()
        self._refresh_calibration_selector()
        self.cal_canvas.clear_canvas()
        self.lbl_cal_status.clear()
        self.lst_results.clear()
        self.tbl_cracks.setRowCount(0)
        self.review_canvas.clear_canvas()
        self.ed_review_notes.clear()

    def _refresh_batch_table(self) -> None:
        self.tbl_batch.setRowCount(len(self.batch_items))
        for row, item in enumerate(self.batch_items):
            self.tbl_batch.setItem(row, 0, QTableWidgetItem(item.loaded.image_id))
            self.tbl_batch.setItem(row, 1, QTableWidgetItem(item.loaded.filename))
            self.tbl_batch.setItem(
                row, 2, QTableWidgetItem(f"{item.loaded.qa.width_orig}×{item.loaded.qa.height_orig} px")
            )
            qa_txt = "OK" if not item.loaded.qa.flags else f"{len(item.loaded.qa.flags)} alerta(s)"
            self.tbl_batch.setItem(row, 3, QTableWidgetItem(qa_txt))

            cmb_elem = QComboBox()
            for el in StructuralElementType:
                cmb_elem.addItem(el.value, el.value)
            idx_el = cmb_elem.findData(item.metadata.element_type.value)
            if idx_el >= 0:
                cmb_elem.setCurrentIndex(idx_el)
            cmb_elem.currentIndexChanged.connect(
                lambda _i, r=row, c=cmb_elem: self._on_element_changed(r, str(c.currentData()))
            )
            self.tbl_batch.setCellWidget(row, 4, cmb_elem)

            ed_loc = QLineEdit(item.metadata.location)
            ed_loc.textChanged.connect(lambda txt, r=row: self._on_location_changed(r, txt))
            self.tbl_batch.setCellWidget(row, 5, ed_loc)

            cal_s = (
                f"{item.calibration.px_per_mm_effective:.2f} px/mm ({item.calibration.mode.value})"
                if item.calibration.px_per_mm_effective
                else "Sin escala"
            )
            self.tbl_batch.setItem(row, 6, QTableWidgetItem(cal_s))

    def _on_element_changed(self, row: int, val: str) -> None:
        if 0 <= row < len(self.batch_items):
            self.batch_items[row].metadata.element_type = StructuralElementType(val)

    def _on_location_changed(self, row: int, val: str) -> None:
        if 0 <= row < len(self.batch_items):
            self.batch_items[row].metadata.location = val

    def _go_to_calibration_tab(self) -> None:
        self._refresh_calibration_selector()
        self.tabs.setCurrentIndex(2)

    # ------------------------------------------------------------------
    # PASO 3: CALIBRACIÓN ESPACIAL INTERACTIVA POR FOTO
    # ------------------------------------------------------------------
    def _build_step3_calibration_tab(self) -> None:
        page = QWidget()
        root = QVBoxLayout(page)

        top = QHBoxLayout()
        top.addWidget(QLabel("Fotografía a calibrar:"))
        self.cmb_cal_img = QComboBox()
        self.cmb_cal_img.currentIndexChanged.connect(self._load_selected_cal_image)
        top.addWidget(self.cmb_cal_img, 1)

        btn_gen_aruco = QPushButton("Generar lámina ArUco imprimible...")
        btn_gen_aruco.setProperty("secondary", True)
        btn_gen_aruco.clicked.connect(self._export_printable_aruco)
        top.addWidget(btn_gen_aruco)
        root.addLayout(top)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Izquierda: visor interactivo
        self.cal_canvas = InteractiveImageCanvas(allow_point_picking=True)
        self.cal_canvas.points_changed.connect(self._on_two_points_picked)
        splitter.addWidget(self.cal_canvas)

        # Derecha: herramientas de calibración
        panel = QWidget()
        p_lay = QVBoxLayout(panel)

        grp_2pt = QGroupBox("Modo B — Regla interactiva de 2 puntos")
        f2 = QFormLayout(grp_2pt)
        self.chk_pick_mode = QCheckBox("Activar selección de 2 puntos sobre la imagen")
        self.chk_pick_mode.toggled.connect(self.cal_canvas.set_picking_active)
        self.spn_ref_mm = QDoubleSpinBox()
        self.spn_ref_mm.setRange(0.5, 5000.0)
        self.spn_ref_mm.setValue(50.0)
        self.spn_ref_mm.setSuffix(" mm")
        self.lbl_pts_dist = QLabel("Seleccione 2 puntos sobre una regla o fisurómetro visible.")
        self.lbl_pts_dist.setWordWrap(True)
        btn_apply_2pt = QPushButton("Aplicar escala 2-puntos")
        btn_apply_2pt.clicked.connect(self._apply_two_point_calibration)
        f2.addRow(self.chk_pick_mode)
        f2.addRow("Longitud conocida:", self.spn_ref_mm)
        f2.addRow(self.lbl_pts_dist)
        f2.addRow(btn_apply_2pt)
        p_lay.addWidget(grp_2pt)

        grp_aruco = QGroupBox("Modo A — Bastidor ArUco 4 marcadores (rectificación)")
        fa = QFormLayout(grp_aruco)
        self.spn_aruco_frame = QDoubleSpinBox()
        self.spn_aruco_frame.setRange(60.0, 1000.0)
        self.spn_aruco_frame.setValue(250.0)
        self.spn_aruco_frame.setSuffix(" mm")
        self.spn_aruco_marker = QDoubleSpinBox()
        self.spn_aruco_marker.setRange(10.0, 200.0)
        self.spn_aruco_marker.setValue(30.0)
        self.spn_aruco_marker.setSuffix(" mm")
        btn_detect_aruco = QPushButton("Detectar y rectificar ArUco ahora")
        btn_detect_aruco.clicked.connect(self._run_aruco_on_current)
        fa.addRow("Tamaño bastidor:", self.spn_aruco_frame)
        fa.addRow("Lado marcador:", self.spn_aruco_marker)
        fa.addRow(btn_detect_aruco)
        p_lay.addWidget(grp_aruco)

        btn_unscaled = QPushButton("Modo C — Dejar sin escala (solo píxeles)")
        btn_unscaled.setProperty("secondary", True)
        btn_unscaled.clicked.connect(self._set_current_unscaled)
        p_lay.addWidget(btn_unscaled)

        self.lbl_cal_status = QPlainTextEdit()
        self.lbl_cal_status.setReadOnly(True)
        self.lbl_cal_status.setMaximumHeight(160)
        p_lay.addWidget(self.lbl_cal_status)
        p_lay.addStretch(1)

        splitter.addWidget(panel)
        splitter.setSizes([860, 420])
        root.addWidget(splitter, 1)

        nav = QHBoxLayout()
        nav.addStretch(1)
        btn_next = QPushButton("Continuar al Paso 4 (Inspección y Revisión) ->")
        btn_next.clicked.connect(lambda: self.tabs.setCurrentIndex(3))
        nav.addWidget(btn_next)
        root.addLayout(nav)

        self.tabs.addTab(page, "3. Calibración Espacial")

    def _refresh_calibration_selector(self) -> None:
        self.cmb_cal_img.blockSignals(True)
        self.cmb_cal_img.clear()
        for item in self.batch_items:
            self.cmb_cal_img.addItem(f"{item.loaded.image_id} — {item.loaded.filename}")
        self.cmb_cal_img.blockSignals(False)
        if self.batch_items:
            self._load_selected_cal_image(0)

    def _current_cal_item(self) -> BatchItemState | None:
        idx = self.cmb_cal_img.currentIndex()
        if 0 <= idx < len(self.batch_items):
            return self.batch_items[idx]
        return None

    def _load_selected_cal_image(self, idx: int) -> None:
        if not (0 <= idx < len(self.batch_items)):
            return
        item = self.batch_items[idx]
        rgb = item.rectified_preview_rgb if item.rectified_preview_rgb is not None else item.loaded.rgb
        self.cal_canvas.set_pixmap(numpy_rgb_to_qpixmap(rgb), reset_view=True)
        self._update_cal_status_text(item)

    def _on_two_points_picked(self, pts: list[tuple[float, float]]) -> None:
        if len(pts) == 1:
            self.lbl_pts_dist.setText(f"Punto 1: ({pts[0][0]:.1f}, {pts[0][1]:.1f}) px. Clic en el segundo punto.")
        elif len(pts) == 2:
            d = float(np.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]))
            self.lbl_pts_dist.setText(f"Distancia medida: {d:.2f} px. Pulse 'Aplicar escala 2-puntos'.")
        else:
            self.lbl_pts_dist.setText("Seleccione 2 puntos sobre una regla o fisurómetro visible.")

    def _apply_two_point_calibration(self) -> None:
        item = self._current_cal_item()
        if item is None:
            return
        pts = self.cal_canvas.get_points()
        if len(pts) != 2:
            QMessageBox.warning(self, "Calibración 2-puntos", "Marque exactamente 2 puntos sobre la fotografía.")
            return
        try:
            cal = calibrate_two_points(pts[0], pts[1], float(self.spn_ref_mm.value()))
        except ValueError as exc:
            QMessageBox.warning(self, "Calibración 2-puntos inválida", str(exc))
            return
        item.calibration = cal
        item.rectified_preview_rgb = None
        item.try_aruco_on_run = False
        self._refresh_batch_table()
        self._update_cal_status_text(item)

    def _run_aruco_on_current(self) -> None:
        item = self._current_cal_item()
        if item is None:
            return
        frame_mm = float(self.spn_aruco_frame.value())
        marker_mm = float(self.spn_aruco_marker.value())
        try:
            rect_rgb, cal = detect_and_rectify_aruco_frame(
                item.loaded.rgb,
                frame_size_mm=frame_mm,
                marker_size_mm=marker_mm,
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Parámetros ArUco inválidos", str(exc))
            return
        item.calibration = cal
        item.aruco_frame_mm = frame_mm
        item.aruco_marker_mm = marker_mm
        if cal.rectified_perspective:
            item.rectified_preview_rgb = rect_rgb
            item.try_aruco_on_run = True
            self.cal_canvas.set_pixmap(numpy_rgb_to_qpixmap(rect_rgb), reset_view=True)
        else:
            item.rectified_preview_rgb = None
            item.try_aruco_on_run = False
        self._refresh_batch_table()
        self._update_cal_status_text(item)

    def _set_current_unscaled(self) -> None:
        item = self._current_cal_item()
        if item is None:
            return
        item.calibration = CalibrationResult(mode=CalibrationMode.UNSCALED)
        item.rectified_preview_rgb = None
        item.try_aruco_on_run = False
        self.cal_canvas.set_pixmap(numpy_rgb_to_qpixmap(item.loaded.rgb), reset_view=True)
        self._refresh_batch_table()
        self._update_cal_status_text(item)

    def _update_cal_status_text(self, item: BatchItemState) -> None:
        cal = item.calibration
        lines = [
            f"Modo: {cal.mode.value}",
            f"Escala efectiva: {cal.px_per_mm_effective:.3f} px/mm" if cal.px_per_mm_effective else "Escala: Sin calibrar",
            f"Rectificación proyectiva: {'Sí' if cal.rectified_perspective else 'No'}",
        ]
        if cal.tilt_deg is not None:
            lines.append(f"Inclinación estimada: {cal.tilt_deg:.1f}°")
        try:
            ctx = self._build_normative_context()
            res = self.registry.resolve_limit(ctx.primary_standard, ctx)
            px_lim, val, warns = evaluate_resolution_validity(cal.px_per_mm_effective, res.limit_mm)
            lines.append(f"Validez frente a {res.standard_id.value} (límite {res.limit_mm} mm): {val.value}")
            if px_lim is not None:
                lines.append(f"Píxeles sobre límite objetivo: {px_lim:.2f} px")
            lines.extend(warns)
        except Exception:
            pass
        lines.extend(cal.warnings)
        self.lbl_cal_status.setPlainText("\n".join(lines))

    def _export_printable_aruco(self) -> None:
        out_str, _ = QFileDialog.getSaveFileName(
            self, "Guardar bastidor ArUco PNG", "bastidor_aruco_250mm.png", "PNG (*.png)"
        )
        if not out_str:
            return
        from PIL import Image

        try:
            img, _ = generate_aruco_frame_board(
                frame_size_mm=float(self.spn_aruco_frame.value()),
                marker_size_mm=float(self.spn_aruco_marker.value()),
                px_per_mm=4.0,
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Parámetros ArUco inválidos", str(exc))
            return
        Image.fromarray(img).save(out_str)
        QMessageBox.information(self, "Bastidor ArUco", f"Lámina imprimible guardada en:\n{out_str}")

    # ------------------------------------------------------------------
    # PASO 4: INSPECCIÓN Y REVISIÓN HUMANA (HUMAN-IN-THE-LOOP)
    # ------------------------------------------------------------------
    def _build_step4_review_tab(self) -> None:
        page = QWidget()
        root = QVBoxLayout(page)

        ctrl = QHBoxLayout()
        self.btn_run = QPushButton("Ejecutar inspección completa del lote")
        self.btn_run.clicked.connect(self._run_inspection_async)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.lbl_progress = QLabel("Listo para ejecutar.")
        ctrl.addWidget(self.btn_run)
        ctrl.addWidget(self.progress_bar, 1)
        ctrl.addWidget(self.lbl_progress)
        root.addLayout(ctrl)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Lista de imágenes procesadas
        self.lst_results = QListWidget()
        self.lst_results.currentRowChanged.connect(self._on_result_selected)
        splitter.addWidget(self.lst_results)

        # Visor sincronizado
        center = QWidget()
        c_lay = QVBoxLayout(center)
        mode_row = QHBoxLayout()
        self.rb_overlay = QRadioButton("Overlay anotado")
        self.rb_orig = QRadioButton("Original / Rectificada")
        self.rb_prob = QRadioButton("Mapa de probabilidad")
        self.rb_overlay.setChecked(True)
        self.rb_overlay.toggled.connect(self._refresh_review_canvas)
        self.rb_orig.toggled.connect(self._refresh_review_canvas)
        self.rb_prob.toggled.connect(self._refresh_review_canvas)
        mode_row.addWidget(self.rb_overlay)
        mode_row.addWidget(self.rb_orig)
        mode_row.addWidget(self.rb_prob)
        mode_row.addStretch(1)
        c_lay.addLayout(mode_row)

        self.review_canvas = InteractiveImageCanvas(allow_point_picking=False)
        c_lay.addWidget(self.review_canvas, 1)
        splitter.addWidget(center)

        # Panel derecho: tabla de fisuras + validación humana
        right = QWidget()
        r_lay = QVBoxLayout(right)
        r_lay.addWidget(QLabel("Instancias detectadas y dictamen ISO 14253-1:"))
        self.tbl_cracks = QTableWidget(0, 5)
        self.tbl_cracks.setHorizontalHeaderLabels(["ID", "Ancho p98 ± U", "Longitud", "Dictamen", "Prioridad"])
        self.tbl_cracks.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        r_lay.addWidget(self.tbl_cracks, 1)

        grp_hitl = QGroupBox("Validación humana (Human-in-the-Loop)")
        fh = QFormLayout(grp_hitl)
        self.cmb_review_status = QComboBox()
        for rs in ReviewStatus:
            self.cmb_review_status.addItem(rs.value.upper(), rs.value)
        self.ed_review_notes = QPlainTextEdit()
        self.ed_review_notes.setMaximumHeight(90)
        btn_save_review = QPushButton("Guardar validación de esta foto")
        btn_save_review.clicked.connect(self._save_current_review)
        fh.addRow("Estado de revisión:", self.cmb_review_status)
        fh.addRow("Notas del inspector:", self.ed_review_notes)
        fh.addRow(btn_save_review)
        r_lay.addWidget(grp_hitl)

        splitter.addWidget(right)
        splitter.setSizes([230, 580, 470])
        root.addWidget(splitter, 1)

        nav = QHBoxLayout()
        nav.addStretch(1)
        btn_next = QPushButton("Continuar al Paso 5 (Exportación limpia) ->")
        btn_next.clicked.connect(lambda: self.tabs.setCurrentIndex(4))
        nav.addWidget(btn_next)
        root.addLayout(nav)

        self.tabs.addTab(page, "4. Inspección y Revisión")

    def _run_inspection_async(self) -> None:
        if not self.batch_items:
            QMessageBox.warning(self, "Lote vacío", "Agregue al menos una fotografía en el Paso 2.")
            return
        try:
            ctx = self._build_normative_context()
            onnx_engine = OnnxInspectionEngine(self.onnx_model_path) if self.onnx_model_path else None
            self.pipeline = InspectionPipeline(registry=self.registry, onnx_engine=onnx_engine)
        except Exception as exc:
            QMessageBox.critical(self, "Error de configuración", str(exc))
            return

        self.btn_run.setEnabled(False)
        self.progress_bar.setValue(0)
        self._worker = InspectionWorker(self.pipeline, list(self.batch_items), ctx)
        self._worker.progress.connect(self._on_worker_progress)
        self._worker.finished_ok.connect(self._on_worker_finished)
        self._worker.failed.connect(self._on_worker_failed)
        self._worker.start()

    def _on_worker_progress(self, idx: int, total: int, name: str) -> None:
        pct = int(round((idx / max(total, 1)) * 100))
        self.progress_bar.setValue(pct)
        self.lbl_progress.setText(f"Procesando {idx}/{total}: {name}")

    def _on_worker_finished(self, artifacts: list[SingleImageArtifacts]) -> None:
        self.btn_run.setEnabled(True)
        self.artifacts = artifacts
        self.progress_bar.setValue(100)
        self.lbl_progress.setText(f"Inspección completada ({len(artifacts)} fotografías).")

        self.lst_results.clear()
        for art in artifacts:
            r = art.result
            item = QListWidgetItem(f"{r.filename}\n[{r.governing_priority.label}] ({len(r.cracks)} fisuras)")
            self.lst_results.addItem(item)
        if artifacts:
            self.lst_results.setCurrentRow(0)
            self.feedback_tab.set_inspector_name(self.ed_inspector.text().strip())
            self.feedback_tab.load_from_artifacts(artifacts, run_id="sesion_activa")

    def _on_worker_failed(self, err: str) -> None:
        self.btn_run.setEnabled(True)
        self.lbl_progress.setText("Error durante la inspección.")
        QMessageBox.critical(self, "Error de inspección", err)

    def _current_artifact(self) -> SingleImageArtifacts | None:
        row = self.lst_results.currentRow()
        if 0 <= row < len(self.artifacts):
            return self.artifacts[row]
        return None

    def _on_result_selected(self, row: int) -> None:
        art = self._current_artifact()
        if art is None:
            return
        self._refresh_review_canvas()

        r = art.result
        self.tbl_cracks.setRowCount(len(r.cracks))
        for i, c in enumerate(r.cracks):
            if c.metrics_mm is not None and c.uncertainty_budget is not None:
                w_txt = f"{c.metrics_mm.governing_width_mm:.2f} ± {c.uncertainty_budget.U_k2_mm:.2f} mm"
                l_txt = f"{c.metrics_mm.length_mm:.1f} mm"
            else:
                w_txt = f"{c.metrics_px.width_p98_px:.1f} px"
                l_txt = f"{c.metrics_px.length_px:.1f} px"
            verdicts = "; ".join(f"{a.standard_id.value}: {a.verdict.value}" for a in c.assessments)
            self.tbl_cracks.setItem(i, 0, QTableWidgetItem(c.crack_id))
            self.tbl_cracks.setItem(i, 1, QTableWidgetItem(w_txt))
            self.tbl_cracks.setItem(i, 2, QTableWidgetItem(l_txt))
            self.tbl_cracks.setItem(i, 3, QTableWidgetItem(verdicts))
            self.tbl_cracks.setItem(i, 4, QTableWidgetItem(c.priority.label))

        idx_st = self.cmb_review_status.findData(r.review_status.value)
        if idx_st >= 0:
            self.cmb_review_status.setCurrentIndex(idx_st)
        self.ed_review_notes.setPlainText(r.inspector_notes)

    def _refresh_review_canvas(self) -> None:
        art = self._current_artifact()
        if art is None:
            return
        if self.rb_overlay.isChecked():
            pix = numpy_rgb_to_qpixmap(art.overlay_rgb)
        elif self.rb_orig.isChecked():
            pix = numpy_rgb_to_qpixmap(art.analyzed_rgb)
        else:
            pix = numpy_gray_to_qpixmap(art.prob_map)
        self.review_canvas.set_pixmap(pix, reset_view=True)

    def _save_current_review(self) -> None:
        art = self._current_artifact()
        if art is None:
            return
        st = ReviewStatus(self.cmb_review_status.currentData())
        notes = self.ed_review_notes.toPlainText().strip()
        art.result.review_status = st
        art.result.inspector_notes = notes
        for c in art.result.cracks:
            c.review_status = st

        # Recalcular prioridad global y overlay de inmediato al confirmar/descartar (Human-in-the-Loop reactivo)
        art.result.governing_priority = compute_image_governing_priority(
            art.result.cracks,
            art.result.ml_prediction,
            review_status=st,
        )
        art.overlay_rgb = render_inspection_overlay(
            art.analyzed_rgb,
            art.raw_instances,
            art.result.cracks,
            art.result.calibration,
        )

        row = self.lst_results.currentRow()
        if 0 <= row < self.lst_results.count():
            active_n = 0 if st == ReviewStatus.DESCARTADA else sum(
                1 for c in art.result.cracks if c.review_status != ReviewStatus.DESCARTADA
            )
            self.lst_results.item(row).setText(
                f"{art.result.filename}\n[{art.result.governing_priority.label}] ({active_n} fisuras) [{st.value}]"
            )
        self._refresh_review_canvas()
        QMessageBox.information(
            self,
            "Revisión guardada",
            f"Estado '{st.value}' guardado para {art.result.filename} (Prioridad: {art.result.governing_priority.label}).",
        )

    # ------------------------------------------------------------------
    # PASO 5: EXPORTACIÓN LIMPIA E INMUTABLE
    # ------------------------------------------------------------------
    def _build_step5_export_tab(self) -> None:
        page = QWidget()
        root = QVBoxLayout(page)

        grp = QGroupBox("Carpeta destino de corridas inmutables (runs/<run_id>/)")
        row = QHBoxLayout(grp)
        self.ed_output_dir = QLineEdit(str((Path.cwd() / "runs").resolve()))
        btn_browse = QPushButton("Elegir carpeta...")
        btn_browse.setProperty("secondary", True)
        btn_browse.clicked.connect(self._browse_output_dir)
        row.addWidget(self.ed_output_dir, 1)
        row.addWidget(btn_browse)
        root.addWidget(grp)

        btn_export = QPushButton("Exportar informe completo (PDF ReportLab + XLSX + CSV + manifest.json + ZIP)")
        btn_export.clicked.connect(self._export_current_run)
        root.addWidget(btn_export)

        self.txt_export_log = QPlainTextEdit()
        self.txt_export_log.setReadOnly(True)
        root.addWidget(self.txt_export_log, 1)

        actions = QHBoxLayout()
        self.btn_open_folder = QPushButton("Abrir carpeta de resultados")
        self.btn_open_folder.setProperty("secondary", True)
        self.btn_open_folder.setEnabled(False)
        self.btn_open_folder.clicked.connect(self._open_export_folder)
        self.btn_open_pdf = QPushButton("Abrir informe PDF")
        self.btn_open_pdf.setEnabled(False)
        self.btn_open_pdf.clicked.connect(self._open_export_pdf)
        actions.addWidget(self.btn_open_folder)
        actions.addWidget(self.btn_open_pdf)
        actions.addStretch(1)
        btn_go_feedback = QPushButton("Continuar al Paso 6 (Retroalimentación) ->")
        btn_go_feedback.clicked.connect(lambda: self.tabs.setCurrentIndex(5))
        actions.addWidget(btn_go_feedback)
        root.addLayout(actions)

        self.tabs.addTab(page, "5. Exportación")

    # ------------------------------------------------------------------
    # PASO 6: RETROALIMENTACIÓN Y CURADO DE DATASET
    # ------------------------------------------------------------------
    def _build_step6_feedback_tab(self) -> None:
        self.feedback_tab = FeedbackVerificationWidget(parent=self)
        self.tabs.addTab(self.feedback_tab, "6. Retroalimentación")

    def _browse_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Seleccionar carpeta raíz de salida")
        if folder:
            self.ed_output_dir.setText(folder)

    def _export_current_run(self) -> None:
        if self.batch_items and not self.artifacts:
            QMessageBox.warning(
                self,
                "Inspección pendiente",
                "Hay fotografías cargadas en el Paso 2 que aún no se han inspeccionado. "
                "Ejecute primero la inspección en el Paso 4.",
            )
            return
        if not hasattr(self, "pipeline"):
            self.pipeline = InspectionPipeline(registry=self.registry)
        out_text = self.ed_output_dir.text().strip()
        out_root = Path(out_text) if out_text else (Path.cwd() / "runs").resolve()
        project = ProjectInfo(
            project_name=self.ed_project.text().strip() or "Inspección de Hormigón Estructural",
            structure_name=self.ed_structure.text().strip(),
            client_name=self.ed_client.text().strip(),
            inspector_name=self.ed_inspector.text().strip(),
            location=self.ed_location.text().strip(),
            normative_context=self._build_normative_context(),
        )
        try:
            out = self.pipeline.export_run(self.artifacts, project, output_root=out_root)
            self.last_export = out
            self.btn_open_folder.setEnabled(True)
            self.btn_open_pdf.setEnabled(True)
            self.feedback_tab.set_inspector_name(self.ed_inspector.text().strip())
            if self.artifacts:
                self.feedback_tab.load_from_artifacts(
                    self.artifacts,
                    run_id=out.manifest.run_id,
                    run_dir=out.run_store.run_dir,
                )
            else:
                self.feedback_tab.load_from_run(out.run_store.run_dir)
            self.txt_export_log.setPlainText(
                f"Exportación completada sin errores.\n\n"
                f"Corrida inmutable: {out.run_store.run_dir.resolve()}\n"
                f"Informe PDF:       {out.pdf_path.name}\n"
                f"Resumen Excel:     {out.xlsx_path.name}\n"
                f"Detalle CSV:       {out.csv_path.name}\n"
                f"Manifiesto JSON:   {out.manifest_path.name}\n"
                f"Paquete ZIP:       {out.zip_path.name}\n"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Error de exportación", str(exc))

    def _open_export_folder(self) -> None:
        if self.last_export is not None and sys.platform == "win32":
            os.startfile(str(self.last_export.run_store.run_dir.resolve()))

    def _open_export_pdf(self) -> None:
        if self.last_export is not None and sys.platform == "win32":
            os.startfile(str(self.last_export.pdf_path.resolve()))


def main() -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(APP_STYLESHEET)
    window = TesaDesktopWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
