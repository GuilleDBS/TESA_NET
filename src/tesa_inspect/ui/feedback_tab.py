"""Pestaña PySide6 (Paso 6) para verificación humana y retroalimentación hacia feedback_dataset/."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageOps
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QImage, QPainter, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from tesa_inspect.feedback import (
    FeedbackCandidate,
    FeedbackDecisionInput,
    FeedbackSession,
    PathologyCategory,
    PathologyTaxonomy,
    VerificationDecision,
)
from tesa_inspect.pipeline import SingleImageArtifacts


def _rgb_array_to_qpixmap(rgb: np.ndarray) -> QPixmap:
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, ch = arr.shape
    qimg = QImage(arr.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def _load_path_to_qpixmap(path: Path) -> QPixmap | None:
    if not path.is_file():
        return None
    try:
        with Image.open(path) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
    except Exception:
        return None
    return _rgb_array_to_qpixmap(rgb)


class _ZoomImageViewer(QGraphicsView):
    """Visor con zoom suave con rueda y arrastre para comparar overlay vs imagen original limpia."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self._pixmap_item: QGraphicsPixmapItem | None = None

    def set_pixmap(self, pixmap: QPixmap | None) -> None:
        self._scene.clear()
        self._pixmap_item = None
        if pixmap is None or pixmap.isNull():
            return
        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._scene.setSceneRect(pixmap.rect())
        self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event: QWheelEvent) -> None:  # type: ignore[override]
        factor = 1.18 if event.angleDelta().y() > 0 else (1.0 / 1.18)
        self.scale(factor, factor)


class FeedbackVerificationWidget(QWidget):
    """Módulo gráfico offline de verificación humana (SI / NO / OMITIR + patologías multi-etiqueta)."""

    def __init__(
        self,
        *,
        taxonomy: PathologyTaxonomy | None = None,
        default_dataset_dir: str | Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.taxonomy = taxonomy or PathologyTaxonomy()
        self.session: FeedbackSession | None = None
        self._live_overlays_by_sha: dict[str, np.ndarray] = {}
        self._live_originals_by_sha: dict[str, np.ndarray] = {}
        self._positive_checkboxes: dict[str, QCheckBox] = {}
        self._negative_checkboxes: dict[str, QCheckBox] = {}

        default_ds = (
            Path(default_dataset_dir).resolve()
            if default_dataset_dir is not None
            else (Path.cwd() / "feedback_dataset").resolve()
        )
        self._build_ui(default_ds)
        self._on_verifica_changed()

    def _build_ui(self, default_ds: Path) -> None:
        root = QVBoxLayout(self)

        title = QLabel("Paso 6. Retroalimentación y Curado de Dataset (feedback_dataset/)")
        title.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
        title.setStyleSheet("color: #4A1D34;")
        root.addWidget(title)

        # Barra de origen y destino
        io_grp = QGroupBox("Origen de resultados y carpeta destino de retroalimentación")
        io_lay = QVBoxLayout(io_grp)

        row_src = QHBoxLayout()
        self.lbl_source_info = QLabel("Sin corrida cargada. Ejecute una inspección o cargue un manifest.json.")
        self.lbl_source_info.setWordWrap(True)
        btn_load_run = QPushButton("Cargar corrida (manifest.json)...")
        btn_load_run.setProperty("secondary", True)
        btn_load_run.clicked.connect(self._browse_load_run)
        btn_source_dir = QPushButton("Ubicar carpeta de originales...")
        btn_source_dir.setProperty("secondary", True)
        btn_source_dir.clicked.connect(self._browse_source_dir)
        row_src.addWidget(self.lbl_source_info, 1)
        row_src.addWidget(btn_load_run)
        row_src.addWidget(btn_source_dir)
        io_lay.addLayout(row_src)

        row_dst = QHBoxLayout()
        row_dst.addWidget(QLabel("Carpeta feedback_dataset:"))
        self.ed_dataset_dir = QLineEdit(str(default_ds))
        self.ed_dataset_dir.editingFinished.connect(self._on_dataset_dir_changed)
        btn_browse_ds = QPushButton("Elegir destino...")
        btn_browse_ds.setProperty("secondary", True)
        btn_browse_ds.clicked.connect(self._browse_dataset_dir)
        row_dst.addWidget(self.ed_dataset_dir, 1)
        row_dst.addWidget(btn_browse_ds)
        io_lay.addLayout(row_dst)

        root.addWidget(io_grp)

        # Splitter principal: lista de imágenes | visor Overlay/Original | formulario Verifica + Patologías
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Izquierda: lista de candidatos
        left_w = QWidget()
        left_lay = QVBoxLayout(left_w)
        left_lay.setContentsMargins(0, 0, 0, 0)
        left_lay.addWidget(QLabel("Fotografías de la corrida:"))
        self.lst_candidates = QListWidget()
        self.lst_candidates.currentRowChanged.connect(self._on_candidate_selected)
        left_lay.addWidget(self.lst_candidates, 1)

        tpl_row = QHBoxLayout()
        btn_export_tpl = QPushButton("Plantilla CSV...")
        btn_export_tpl.setProperty("secondary", True)
        btn_export_tpl.clicked.connect(self._export_template_csv)
        btn_import_csv = QPushButton("Importar CSV...")
        btn_import_csv.setProperty("secondary", True)
        btn_import_csv.clicked.connect(self._import_answers_csv)
        tpl_row.addWidget(btn_export_tpl)
        tpl_row.addWidget(btn_import_csv)
        left_lay.addLayout(tpl_row)
        splitter.addWidget(left_w)

        # Centro: visor de imagen (Overlay de referencia vs Original limpia exportable)
        center_w = QWidget()
        center_lay = QVBoxLayout(center_w)
        center_lay.setContentsMargins(0, 0, 0, 0)
        mode_row = QHBoxLayout()
        self.rb_view_overlay = QRadioButton("Overlay de inspección (solo referencia)")
        self.rb_view_clean = QRadioButton("Original limpia (la que se exporta)")
        self.rb_view_overlay.setChecked(True)
        self.rb_view_overlay.toggled.connect(lambda _checked: self._refresh_viewer())
        mode_row.addWidget(self.rb_view_overlay)
        mode_row.addWidget(self.rb_view_clean)
        mode_row.addStretch(1)
        center_lay.addLayout(mode_row)

        self.viewer = _ZoomImageViewer()
        center_lay.addWidget(self.viewer, 1)

        self.lbl_model_meta = QLabel("Seleccione una fotografía para verificar.")
        self.lbl_model_meta.setWordWrap(True)
        center_lay.addWidget(self.lbl_model_meta)
        splitter.addWidget(center_w)

        # Derecha: formulario de verificación humana
        right_w = QWidget()
        right_lay = QVBoxLayout(right_w)
        right_lay.setContentsMargins(0, 0, 0, 0)

        grp_dec = QGroupBox("Verificación de la imagen")
        dec_lay = QHBoxLayout(grp_dec)
        self.btn_grp_verifica = QButtonGroup(self)
        self.rb_si = QRadioButton("Verifica: SI")
        self.rb_no = QRadioButton("Verifica: NO")
        self.rb_omitir = QRadioButton("OMITIR (dudosa/borrosa)")
        self.rb_si.setChecked(True)
        for rb in (self.rb_si, self.rb_no, self.rb_omitir):
            self.btn_grp_verifica.addButton(rb)
            dec_lay.addWidget(rb)
        self.btn_grp_verifica.buttonToggled.connect(
            lambda _btn, checked: self._on_verifica_changed() if checked else None
        )
        right_lay.addWidget(grp_dec)

        # Taxonomía multi-etiqueta con scroll
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        tax_container = QWidget()
        tax_lay = QVBoxLayout(tax_container)

        grouped = self.taxonomy.list_by_category()
        self._positive_groups: list[QGroupBox] = []
        self._negative_groups: list[QGroupBox] = []

        for cat in (
            PathologyCategory.FISURACION,
            PathologyCategory.DETERIORO_SUPERFICIAL_ARMADURAS,
            PathologyCategory.HUMEDAD_QUIMICO_BIOLOGICO,
            PathologyCategory.FALSO_POSITIVO_SIN_PATOLOGIA,
        ):
            items = grouped.get(cat, [])
            if not items:
                continue
            grp = QGroupBox(items[0].category_title)
            g_lay = QVBoxLayout(grp)
            for item in items:
                cb = QCheckBox(f"{item.code} — {item.label}")
                cb.setToolTip(item.description)
                cb.stateChanged.connect(self._update_filename_preview)
                g_lay.addWidget(cb)
                if item.applicable_when == "SI":
                    self._positive_checkboxes[item.code] = cb
                else:
                    self._negative_checkboxes[item.code] = cb
            tax_lay.addWidget(grp)
            if cat == PathologyCategory.FALSO_POSITIVO_SIN_PATOLOGIA:
                self._negative_groups.append(grp)
            else:
                self._positive_groups.append(grp)

        tax_lay.addStretch(1)
        scroll.setWidget(tax_container)
        right_lay.addWidget(scroll, 1)

        # Metadatos y vista previa de nombre exportado
        meta_form = QFormLayout()
        self.ed_inspector = QLineEdit()
        self.ed_notes = QPlainTextEdit()
        self.ed_notes.setMaximumHeight(64)
        self.chk_update_duplicate = QCheckBox("Actualizar registro si esta imagen (SHA-256) ya existe")
        self.chk_update_duplicate.setChecked(True)
        self.lbl_filename_preview = QLabel("Nombre exportado: (seleccione una imagen)")
        self.lbl_filename_preview.setWordWrap(True)
        self.lbl_filename_preview.setStyleSheet("font-weight: 600; color: #4A1D34;")
        meta_form.addRow("Verificador:", self.ed_inspector)
        meta_form.addRow("Notas:", self.ed_notes)
        meta_form.addRow("", self.chk_update_duplicate)
        meta_form.addRow("Salida limpia:", self.lbl_filename_preview)
        right_lay.addLayout(meta_form)

        act_row = QHBoxLayout()
        self.btn_save = QPushButton("Guardar verificación")
        self.btn_save.clicked.connect(lambda: self._save_current(advance=False))
        self.btn_save_next = QPushButton("Guardar y siguiente ->")
        self.btn_save_next.clicked.connect(lambda: self._save_current(advance=True))
        act_row.addWidget(self.btn_save)
        act_row.addWidget(self.btn_save_next)
        right_lay.addLayout(act_row)

        splitter.addWidget(right_w)
        splitter.setSizes([250, 500, 480])
        root.addWidget(splitter, 1)

        self.lbl_stats = QLabel("Resumen feedback_dataset: sin datos cargados.")
        self.lbl_stats.setStyleSheet("color: #374151; font-weight: 600;")
        root.addWidget(self.lbl_stats)

        self._last_run_path: Path | None = None
        self._extra_source_dirs: list[Path] = []

    # ------------------------------------------------------------------
    # API pública para integración desde TesaDesktopWindow o tests
    # ------------------------------------------------------------------
    def set_inspector_name(self, name: str) -> None:
        if name.strip() and not self.ed_inspector.text().strip():
            self.ed_inspector.setText(name.strip())

    def load_from_artifacts(
        self,
        artifacts: Sequence[SingleImageArtifacts],
        *,
        run_id: str = "sesion_activa",
        run_dir: str | Path | None = None,
    ) -> None:
        self._last_run_path = Path(run_dir).resolve() if run_dir is not None else None
        self._live_overlays_by_sha.clear()
        self._live_originals_by_sha.clear()
        for art in artifacts:
            sha = art.result.sha256.lower()
            self._live_overlays_by_sha[sha] = art.overlay_rgb
            self._live_originals_by_sha[sha] = art.analyzed_rgb

        ds_dir = self._current_dataset_dir()
        self.session = FeedbackSession.from_artifacts(
            artifacts,
            dataset_dir=ds_dir,
            run_id=run_id,
            run_dir=run_dir,
            taxonomy=self.taxonomy,
        )
        self.lbl_source_info.setText(
            f"Corrida activa '{self.session.run_id}': {len(self.session.candidates)} fotografía(s) listas para verificar."
        )
        self._populate_candidate_list()

    def load_from_run(
        self,
        run_or_manifest_path: str | Path,
        *,
        source_dirs: Sequence[str | Path] | None = None,
    ) -> None:
        self._last_run_path = Path(run_or_manifest_path).resolve()
        self._live_overlays_by_sha.clear()
        self._live_originals_by_sha.clear()
        if source_dirs is not None:
            self._extra_source_dirs = [Path(d).resolve() for d in source_dirs]

        ds_dir = self._current_dataset_dir()
        self.session = FeedbackSession.from_run(
            self._last_run_path,
            dataset_dir=ds_dir,
            source_dirs=self._extra_source_dirs,
            taxonomy=self.taxonomy,
        )
        missing_clean = sum(1 for c in self.session.candidates if c.source_image_path is None)
        warn = (
            f" ({missing_clean} sin imagen original localizada: use 'Ubicar carpeta de originales...')"
            if missing_clean
            else ""
        )
        self.lbl_source_info.setText(
            f"Corrida cargada '{self.session.run_id}': {len(self.session.candidates)} fotografía(s).{warn}"
        )
        self._populate_candidate_list()

    # ------------------------------------------------------------------
    # Handlers internos
    # ------------------------------------------------------------------
    def _current_dataset_dir(self) -> Path:
        raw = self.ed_dataset_dir.text().strip()
        return Path(raw).resolve() if raw else (Path.cwd() / "feedback_dataset").resolve()

    def _sync_store_dir_if_needed(self) -> None:
        if self.session is None:
            return
        desired = self._current_dataset_dir()
        if self.session.store.dataset_dir != desired:
            from tesa_inspect.feedback.store import FeedbackDatasetStore

            self.session.store = FeedbackDatasetStore(
                dataset_dir=desired,
                taxonomy=self.taxonomy,
            )

    def _on_dataset_dir_changed(self) -> None:
        if self.session is None:
            return
        self._sync_store_dir_if_needed()
        self._refresh_list_labels()
        self._sync_form_to_current_candidate()
        self._update_stats_bar()

    def _browse_dataset_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Seleccionar carpeta destino feedback_dataset")
        if folder:
            self.ed_dataset_dir.setText(folder)
            self._on_dataset_dir_changed()

    def _browse_load_run(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar manifest.json de una corrida", "", "Manifiesto JSON (manifest.json *.json)"
        )
        if not path_str:
            return
        try:
            self.load_from_run(Path(path_str))
        except Exception as exc:
            QMessageBox.critical(self, "Error al cargar corrida", str(exc))

    def _browse_source_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Seleccionar carpeta con fotografías originales limpias")
        if not folder:
            return
        p = Path(folder).resolve()
        if p not in self._extra_source_dirs:
            self._extra_source_dirs.append(p)
        if self._last_run_path is not None and (
            self._last_run_path.is_file() or (self._last_run_path / "manifest.json").is_file()
        ):
            try:
                self.load_from_run(self._last_run_path, source_dirs=self._extra_source_dirs)
            except Exception as exc:
                QMessageBox.warning(self, "Aviso", str(exc))

    def _current_candidate(self) -> FeedbackCandidate | None:
        if self.session is None:
            return None
        row = self.lst_candidates.currentRow()
        if 0 <= row < len(self.session.candidates):
            return self.session.candidates[row]
        return None

    def _selected_verifica(self) -> VerificationDecision:
        if self.rb_si.isChecked():
            return VerificationDecision.SI
        if self.rb_no.isChecked():
            return VerificationDecision.NO
        return VerificationDecision.OMITIR

    def _selected_positive_codes(self) -> list[str]:
        return [code for code, cb in self._positive_checkboxes.items() if cb.isChecked()]

    def _selected_negative_codes(self) -> list[str]:
        return [code for code, cb in self._negative_checkboxes.items() if cb.isChecked()]

    def _clear_all_checkboxes(self) -> None:
        for cb in (*self._positive_checkboxes.values(), *self._negative_checkboxes.values()):
            cb.blockSignals(True)
            cb.setChecked(False)
            cb.blockSignals(False)

    def _populate_candidate_list(self) -> None:
        self.lst_candidates.clear()
        if self.session is None:
            self.viewer.set_pixmap(None)
            self._update_stats_bar()
            return
        for cand in self.session.candidates:
            self.lst_candidates.addItem(QListWidgetItem(self._format_candidate_item(cand)))
        if self.session.candidates:
            self.lst_candidates.setCurrentRow(0)
        self._update_stats_bar()

    def _format_candidate_item(self, cand: FeedbackCandidate) -> str:
        rec = self.session.store.get_record(cand.sha256) if self.session is not None else None
        if rec is None:
            status_txt = "PENDIENTE"
        elif rec.verifica == VerificationDecision.SI:
            status_txt = f"SI: {rec.pathologies_csv}"
        elif rec.verifica == VerificationDecision.NO:
            status_txt = f"NO: {rec.false_positive_tags_csv or 'Sin_Patologia'}"
        else:
            status_txt = "OMITIR"
        return f"{cand.filename}\n[{status_txt}] | Modelo: {'SI' if cand.predicted_positive else 'NO'} ({cand.cracks_count} fis.)"

    def _refresh_list_labels(self) -> None:
        if self.session is None:
            return
        for idx, cand in enumerate(self.session.candidates):
            item = self.lst_candidates.item(idx)
            if item is not None:
                item.setText(self._format_candidate_item(cand))

    def _sync_form_to_current_candidate(self) -> None:
        """Sincroniza radio buttons, checkboxes, notas y vista previa con el registro actual en store."""
        cand = self._current_candidate()
        if cand is None or self.session is None:
            self._update_filename_preview()
            return

        existing = self.session.store.get_record(cand.sha256)
        self._clear_all_checkboxes()
        self.btn_grp_verifica.blockSignals(True)
        try:
            if existing is not None:
                if existing.verifica == VerificationDecision.SI:
                    self.rb_si.setChecked(True)
                    for code in existing.pathologies:
                        cb = self._positive_checkboxes.get(code)
                        if cb is not None:
                            cb.blockSignals(True)
                            cb.setChecked(True)
                            cb.blockSignals(False)
                elif existing.verifica == VerificationDecision.NO:
                    self.rb_no.setChecked(True)
                    for code in existing.false_positive_tags:
                        cb = self._negative_checkboxes.get(code)
                        if cb is not None:
                            cb.blockSignals(True)
                            cb.setChecked(True)
                            cb.blockSignals(False)
                else:
                    self.rb_omitir.setChecked(True)
                self.ed_notes.setPlainText(existing.notes)
            else:
                if cand.predicted_positive or cand.cracks_count > 0:
                    self.rb_si.setChecked(True)
                else:
                    self.rb_no.setChecked(True)
                self.ed_notes.setPlainText(cand.existing_notes)
        finally:
            self.btn_grp_verifica.blockSignals(False)

        self._on_verifica_changed()

    def _on_candidate_selected(self, row: int) -> None:
        cand = self._current_candidate()
        if cand is None or self.session is None:
            self.viewer.set_pixmap(None)
            self.lbl_model_meta.setText("Seleccione una fotografía para verificar.")
            self._update_filename_preview()
            return

        prob_txt = f"{cand.probability_crack:.1%}" if cand.probability_crack is not None else "N/A"
        clean_txt = str(cand.source_image_path) if cand.source_image_path else "NO LOCALIZADA"
        self.lbl_model_meta.setText(
            f"ID: {cand.image_id} | SHA-256: {cand.sha256[:12]}... | "
            f"Modelo: {'SI' if cand.predicted_positive else 'NO'} (p={prob_txt}, fisuras={cand.cracks_count}, {cand.governing_priority or 'N/A'})\n"
            f"Original limpia: {clean_txt}"
        )

        self._sync_form_to_current_candidate()
        self._refresh_viewer()

    def _on_verifica_changed(self) -> None:
        verifica = self._selected_verifica()
        pos_enabled = verifica == VerificationDecision.SI
        neg_enabled = verifica == VerificationDecision.NO
        for grp in self._positive_groups:
            grp.setEnabled(pos_enabled)
        for grp in self._negative_groups:
            grp.setEnabled(neg_enabled)
        self._update_filename_preview()

    def _refresh_viewer(self) -> None:
        cand = self._current_candidate()
        if cand is None:
            self.viewer.set_pixmap(None)
            return

        pix: QPixmap | None = None
        if self.rb_view_overlay.isChecked():
            if cand.sha256 in self._live_overlays_by_sha:
                pix = _rgb_array_to_qpixmap(self._live_overlays_by_sha[cand.sha256])
            elif cand.overlay_path is not None and cand.overlay_path.is_file():
                pix = _load_path_to_qpixmap(cand.overlay_path)
            elif cand.source_image_path is not None and cand.source_image_path.is_file():
                pix = _load_path_to_qpixmap(cand.source_image_path)
        else:
            if cand.source_image_path is not None and cand.source_image_path.is_file():
                pix = _load_path_to_qpixmap(cand.source_image_path)
            elif cand.sha256 in self._live_originals_by_sha:
                pix = _rgb_array_to_qpixmap(self._live_originals_by_sha[cand.sha256])

        self.viewer.set_pixmap(pix)

    def _update_filename_preview(self) -> None:
        cand = self._current_candidate()
        if cand is None or self.session is None:
            self.lbl_filename_preview.setText("Nombre exportado: (seleccione una imagen)")
            return

        verifica = self._selected_verifica()
        if verifica == VerificationDecision.OMITIR:
            self.lbl_filename_preview.setText("OMITIR: se registra en CSV/JSONL sin exportar imagen a Positive/Negative.")
            return

        if verifica == VerificationDecision.SI:
            pats = self._selected_positive_codes()
            if not pats:
                self.lbl_filename_preview.setText("Seleccione al menos una patología (grupos A, B o C).")
                return
            try:
                fname = self.session.store.preview_export_filename(cand, verifica, pats)
                self.lbl_filename_preview.setText(f"images/Positive/{fname}")
            except Exception as exc:
                self.lbl_filename_preview.setText(f"Aviso de ruta: {exc}")
            return

        # Verifica == NO
        try:
            fname = self.session.store.preview_export_filename(cand, verifica, [])
            self.lbl_filename_preview.setText(f"images/Negative/{fname}")
        except Exception as exc:
            self.lbl_filename_preview.setText(f"Aviso de ruta: {exc}")

    def _save_current(self, *, advance: bool) -> bool:
        cand = self._current_candidate()
        if cand is None or self.session is None:
            QMessageBox.warning(self, "Sin imagen", "Cargue una corrida y seleccione una fotografía.")
            return False
        self._sync_store_dir_if_needed()

        verifica = self._selected_verifica()
        pats = self._selected_positive_codes() if verifica == VerificationDecision.SI else []
        fp_tags = self._selected_negative_codes() if verifica == VerificationDecision.NO else []
        decision = FeedbackDecisionInput(
            verifica=verifica,
            pathologies=pats,
            false_positive_tags=fp_tags,
            inspector_name=self.ed_inspector.text().strip(),
            notes=self.ed_notes.toPlainText().strip(),
        )
        policy = "update" if self.chk_update_duplicate.isChecked() else "skip"
        try:
            res = self.session.verify_candidate(cand, decision, on_duplicate=policy)
        except Exception as exc:
            QMessageBox.warning(self, "Validación de retroalimentación", str(exc))
            return False

        self._refresh_list_labels()
        self._update_stats_bar()
        self._update_filename_preview()

        if advance:
            next_row = self.lst_candidates.currentRow() + 1
            if next_row < self.lst_candidates.count():
                self.lst_candidates.setCurrentRow(next_row)
        else:
            dest_txt = res.record.exported_relpath or "(omitida, sin copia de imagen)"
            QMessageBox.information(
                self,
                "Verificación guardada",
                f"Estado: {res.action}\nVerifica: {res.record.verifica.value}\nSalida: {dest_txt}",
            )
        return True

    def _export_template_csv(self) -> None:
        if self.session is None:
            QMessageBox.warning(self, "Sin corrida", "Cargue primero una corrida para generar la plantilla CSV.")
            return
        self._sync_store_dir_if_needed()
        out_str, _ = QFileDialog.getSaveFileName(
            self, "Guardar plantilla CSV de verificación", "verificacion_lote.csv", "CSV (*.csv)"
        )
        if not out_str:
            return
        try:
            out_path = self.session.export_verification_template_csv(out_str)
            QMessageBox.information(self, "Plantilla exportada", f"Plantilla CSV guardada en:\n{out_path}")
        except Exception as exc:
            QMessageBox.critical(self, "Error", str(exc))

    def _import_answers_csv(self) -> None:
        if self.session is None:
            QMessageBox.warning(self, "Sin corrida", "Cargue primero una corrida antes de importar respuestas.")
            return
        self._sync_store_dir_if_needed()
        in_str, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar archivo CSV de respuestas", "", "CSV (*.csv);;JSON (*.json)"
        )
        if not in_str:
            return
        in_path = Path(in_str)
        policy = "update" if self.chk_update_duplicate.isChecked() else "skip"
        try:
            if in_path.suffix.lower() == ".json":
                summary = self.session.apply_answers_from_json(
                    in_path,
                    inspector_name=self.ed_inspector.text().strip(),
                    on_duplicate=policy,
                )
            else:
                summary = self.session.apply_answers_from_csv(
                    in_path,
                    inspector_name=self.ed_inspector.text().strip(),
                    on_duplicate=policy,
                )
        except Exception as exc:
            QMessageBox.critical(self, "Error de importación", str(exc))
            return

        self._refresh_list_labels()
        self._sync_form_to_current_candidate()
        self._update_stats_bar()
        msg = (
            f"Nuevos: {summary.created} | Actualizados: {summary.updated} | "
            f"Duplicados omitidos: {summary.skipped_duplicate} | En blanco: {summary.skipped_blank}"
        )
        if summary.errors:
            msg += f"\n\nErrores ({len(summary.errors)}):\n" + "\n".join(summary.errors[:10])
            QMessageBox.warning(self, "Importación completada con errores", msg)
        else:
            QMessageBox.information(self, "Importación completada", msg)

    def _update_stats_bar(self) -> None:
        if self.session is None:
            self.lbl_stats.setText("Resumen feedback_dataset: sin datos cargados.")
            return
        st = self.session.store.get_stats()
        self.lbl_stats.setText(
            f"feedback_dataset: {st.total_records} registros únicos | "
            f"SI (Positive): {st.verified_si} | NO (Negative): {st.verified_no} | "
            f"OMITIR: {st.omitted} | Modelo TP={st.model_true_positives}, FP={st.model_false_positives}, "
            f"TN={st.model_true_negatives}, FN={st.model_false_negatives}"
        )
