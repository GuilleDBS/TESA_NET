"""Pruebas E2E del módulo de retroalimentación: Pipeline -> manifest -> FeedbackSession, CLI Typer y Step 6 PySide6."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pytest
from typer.testing import CliRunner

from tesa_inspect.cli import app as cli_app
from tesa_inspect.feedback import (
    BinaryFeedbackLabel,
    FeedbackDatasetStore,
    FeedbackDecisionInput,
    FeedbackSession,
    VerificationDecision,
)
from tesa_inspect.io.image_loader import compute_file_sha256
from tesa_inspect.pipeline import InspectionPipeline
from tesa_inspect.schemas import NormativeContext, ProjectInfo


def _make_concrete_photo(
    width: int = 280,
    height: int = 200,
    cracks: list[tuple[tuple[int, int], tuple[int, int], int]] | None = None,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(loc=195.0, scale=6.0, size=(height, width)).clip(140, 235).astype(np.uint8)
    rgb = np.stack([base, base, base], axis=-1)
    if cracks:
        for p1, p2, thickness in cracks:
            cv2.line(rgb, p1, p2, (25, 25, 25), thickness=thickness, lineType=cv2.LINE_8)
    return rgb


def _run_sample_inspection(tmp_path: Path):
    in_dir = tmp_path / "fotos_campo"
    in_dir.mkdir()
    p_crack = in_dir / "viga_eje_B.jpg"
    p_fp = in_dir / "muro_junta.png"
    p_clean = in_dir / "losa_sana.png"
    p_blur = in_dir / "toma_borrosa.png"

    Image.fromarray(_make_concrete_photo(280, 200, cracks=[((20, 100), (260, 100), 8)], seed=10)).save(
        p_crack, quality=95
    )
    Image.fromarray(_make_concrete_photo(280, 200, cracks=[((140, 15), (140, 185), 7)], seed=11)).save(p_fp)
    Image.fromarray(_make_concrete_photo(280, 200, cracks=None, seed=12)).save(p_clean)
    Image.fromarray(_make_concrete_photo(280, 200, cracks=None, seed=13)).save(p_blur)

    pipe = InspectionPipeline()
    project = ProjectInfo(project_name="Campaña Retroalimentación", normative_context=NormativeContext())
    out = pipe.run_batch([p_crack, p_fp, p_clean, p_blur], project, output_root=tmp_path / "runs")
    return in_dir, out, {"crack": p_crack, "fp": p_fp, "clean": p_clean, "blur": p_blur}


def test_e2e_pipeline_manifest_to_feedback_dataset_and_legacy_source_resolution(tmp_path: Path) -> None:
    in_dir, out, paths = _run_sample_inspection(tmp_path)
    ds_dir = tmp_path / "feedback_dataset"

    session = FeedbackSession.from_run(out.run_store.run_dir, dataset_dir=ds_dir)
    assert len(session.candidates) == 4
    assert all(c.source_image_path is not None and c.source_image_path.is_file() for c in session.candidates)
    assert all(c.overlay_path is not None and c.overlay_path.is_file() for c in session.candidates)

    # 1. Verifica = SI con múltiples patologías -> Positive/<nombre>_con_<Pat1__Pat2>.<ext>
    r1 = session.verify_candidate(
        "viga_eje_B.jpg",
        FeedbackDecisionInput(
            verifica="SI",
            pathologies=["Fisura_Flexion", "Armadura_Expuesta", "Corrosion_Oxido"],
            inspector_name="Est. Axel Fabrizio Lopez Ortiz",
            notes="Fisura con oxidación visible",
        ),
    )
    assert r1.action == "created"
    assert r1.exported_image_path is not None
    assert r1.exported_image_path.parent.name == "Positive"
    assert r1.exported_image_path.name == "viga_eje_B_con_Fisura_Flexion__Armadura_Expuesta__Corrosion_Oxido.jpg"
    # Garantizar que se exportó la original limpia y NO el overlay
    assert r1.exported_image_path.read_bytes() == paths["crack"].read_bytes()
    cand_crack = session.find_candidate(filename="viga_eje_B.jpg")
    assert cand_crack.overlay_path is not None
    assert r1.exported_image_path.read_bytes() != cand_crack.overlay_path.read_bytes()

    # 2. Verifica = NO con etiqueta de falso positivo -> Negative/<nombre>_sin_patologia.<ext>
    r2 = session.verify_candidate(
        "muro_junta.png",
        FeedbackDecisionInput(verifica="NO", false_positive_tags=["Junta_Constructiva"]),
    )
    assert r2.exported_image_path is not None
    assert r2.exported_image_path.parent.name == "Negative"
    assert r2.exported_image_path.name == "muro_junta_sin_patologia.png"
    assert r2.record.binary_label == BinaryFeedbackLabel.NEGATIVE
    assert r2.record.pathologies == []
    assert r2.record.false_positive_tags == ["Junta_Constructiva"]

    # 3. Verifica = NO sin etiqueta extra -> defaults Sin_Patologia
    r3 = session.verify_candidate("losa_sana.png", FeedbackDecisionInput(verifica="NO"))
    assert r3.record.false_positive_tags == ["Sin_Patologia"]

    # 4. Verifica = OMITIR -> no exporta imagen, sí registra en CSV y JSONL
    r4 = session.verify_candidate(
        "toma_borrosa.png",
        FeedbackDecisionInput(verifica="OMITIR", notes="Desenfocada en campo"),
    )
    assert r4.exported_image_path is None
    assert r4.record.binary_label is None

    # Verificar estadísticas agregadas y trazabilidad CSV/JSONL
    stats = session.store.get_stats()
    assert stats.total_records == 4
    assert stats.verified_si == 1
    assert stats.verified_no == 2
    assert stats.omitted == 1
    assert stats.positive_images == 1
    assert stats.negative_images == 2
    assert stats.pathology_counts == {
        "Armadura_Expuesta": 1,
        "Corrosion_Oxido": 1,
        "Fisura_Flexion": 1,
    }
    assert stats.false_positive_tag_counts == {
        "Junta_Constructiva": 1,
        "Sin_Patologia": 1,
    }

    # Compatibilidad con manifest.json legado (sin campo source_path) usando source_dirs por SHA-256
    legacy_manifest = json.loads(out.manifest_path.read_text(encoding="utf-8"))
    for res_item in legacy_manifest["results"]:
        res_item.pop("source_path", None)
    legacy_manifest_path = out.run_store.run_dir / "manifest_legacy.json"
    legacy_manifest_path.write_text(json.dumps(legacy_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Sin source_dirs: no puede inventar ni caer al overlay
    sess_no_src = FeedbackSession.from_run(legacy_manifest_path, dataset_dir=tmp_path / "ds_legacy_fail")
    assert all(c.source_image_path is None for c in sess_no_src.candidates)
    with pytest.raises(FileNotFoundError, match="--source-dir"):
        sess_no_src.verify_candidate(
            "viga_eje_B.jpg",
            FeedbackDecisionInput(verifica="SI", pathologies=["Fisura_Flexion"]),
        )

    # Con source_dirs: localiza originales limpias exactamente por SHA-256
    sess_with_src = FeedbackSession.from_run(
        legacy_manifest_path,
        dataset_dir=tmp_path / "ds_legacy_ok",
        source_dirs=[in_dir],
    )
    assert all(c.source_image_path is not None for c in sess_with_src.candidates)
    ok_res = sess_with_src.verify_candidate(
        "viga_eje_B.jpg",
        FeedbackDecisionInput(verifica="SI", pathologies=["Fisura_Flexion"]),
    )
    assert ok_res.exported_image_path is not None
    assert compute_file_sha256(ok_res.exported_image_path) == compute_file_sha256(paths["crack"])


def test_e2e_csv_template_roundtrip_json_apply_and_cli_commands(tmp_path: Path) -> None:
    _in_dir, out, _paths = _run_sample_inspection(tmp_path)
    runner = CliRunner()

    # 1. CLI: tesa feedback taxonomy
    res_tax = runner.invoke(cli_app, ["feedback", "taxonomy"])
    assert res_tax.exit_code == 0
    assert "Fisura_Flexion" in res_tax.stdout
    assert "Desconchado_Spalling" in res_tax.stdout
    assert "Eflorescencia" in res_tax.stdout
    assert "Junta_Constructiva" in res_tax.stdout

    # 2. CLI: tesa feedback export-template
    tpl_csv = tmp_path / "plantilla.csv"
    ds_cli = tmp_path / "ds_cli"
    res_tpl = runner.invoke(
        cli_app,
        [
            "feedback",
            "export-template",
            "--run",
            str(out.run_store.run_dir),
            "--output",
            str(tpl_csv),
            "--dataset",
            str(ds_cli),
        ],
    )
    assert res_tpl.exit_code == 0
    assert tpl_csv.is_file()

    # Completar plantilla CSV (incluyendo formato [Nombre1;Nombre2], NO, OMITIR y una fila en blanco)
    with tpl_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
        fieldnames = list(rows[0].keys())
    for row in rows:
        if row["filename"] == "viga_eje_B.jpg":
            row["verifica"] = "SI"
            row["tipo_patologia"] = "[Fisura_Flexion;Eflorescencia]"
            row["notas"] = "Confirmado en campo"
        elif row["filename"] == "muro_junta.png":
            row["verifica"] = "NO"
            row["etiqueta_falso_positivo"] = "Sombra_Cable_Mancha"
        elif row["filename"] == "toma_borrosa.png":
            row["verifica"] = "OMITIR"
            row["notas"] = "Sin foco"
        else:
            row["verifica"] = ""  # en blanco -> debe omitirse sin error

    with tpl_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # 3. CLI: tesa feedback apply
    res_apply = runner.invoke(
        cli_app,
        [
            "feedback",
            "apply",
            "--run",
            str(out.run_store.run_dir),
            "--answers",
            str(tpl_csv),
            "--output",
            str(ds_cli),
            "--inspector",
            "Ing. CLI",
        ],
    )
    assert res_apply.exit_code == 0, res_apply.stdout + res_apply.stderr
    assert "Nuevos registros:    3" in res_apply.stdout
    assert "Filas en blanco:     1" in res_apply.stdout

    # Re-aplicar mismo CSV con skip -> 3 duplicados omitidos, 0 errores
    res_dup = runner.invoke(
        cli_app,
        [
            "feedback",
            "apply",
            "--run",
            str(out.run_store.run_dir),
            "--answers",
            str(tpl_csv),
            "--output",
            str(ds_cli),
            "--on-duplicate",
            "skip",
        ],
    )
    assert res_dup.exit_code == 0
    assert "Duplicados omitidos: 3" in res_dup.stdout

    # 4. CLI: tesa feedback verify interactivo sobre la imagen pendiente ('losa_sana.png')
    # Entradas simuladas: Verifica=NO, Falso positivo=1 (Sin_Patologia), Notas=Losa intacta
    res_interactive = runner.invoke(
        cli_app,
        [
            "feedback",
            "verify",
            "--run",
            str(out.run_store.run_dir),
            "--output",
            str(ds_cli),
            "--inspector",
            "Ing. Interactivo",
        ],
        input="NO\n1\nLosa intacta\n",
    )
    assert res_interactive.exit_code == 0, res_interactive.stdout + res_interactive.stderr
    assert "losa_sana_sin_patologia.png" in res_interactive.stdout

    # 5. CLI: tesa feedback stats
    res_stats = runner.invoke(cli_app, ["feedback", "stats", "--dataset", str(ds_cli)])
    assert res_stats.exit_code == 0
    assert "Registros totales (SHA-256 únicos): 4" in res_stats.stdout
    assert "Verifica = SI (Positive):           1" in res_stats.stdout
    assert "Verifica = NO (Negative):           2" in res_stats.stdout
    assert "Verifica = OMITIR:                  1" in res_stats.stdout

    # 6. Verificar aplicación por JSON (actualizando 1 registro)
    answers_json = tmp_path / "respuestas.json"
    answers_json.write_text(
        json.dumps(
            {
                "answers": [
                    {
                        "filename": "viga_eje_B.jpg",
                        "verifica": "SI",
                        "tipo_patologia": ["Fisura_Flexion", "Fisura_Corrosiva"],
                        "notas": "Actualizado por JSON",
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    sess = FeedbackSession.from_run(out.run_store.run_dir, dataset_dir=ds_cli)
    sum_json = sess.apply_answers_from_json(answers_json, on_duplicate="update")
    assert sum_json.updated == 1
    assert sum_json.errors == []
    assert (ds_cli / "images" / "Positive" / "viga_eje_B_con_Fisura_Flexion__Fisura_Corrosiva.jpg").is_file()
    assert not (ds_cli / "images" / "Positive" / "viga_eje_B_con_Fisura_Flexion__Eflorescencia.jpg").exists()


def test_desktop_qt_step6_feedback_tab_headless(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifica el Paso 6 (Retroalimentación) en PySide6 headless end-to-end."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QMessageBox
    from tesa_inspect.ui.desktop_qt import TesaDesktopWindow

    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: QMessageBox.StandardButton.Ok)

    app = QApplication.instance() or QApplication([])
    win = TesaDesktopWindow()
    assert win.tabs.count() == 6
    assert "Retroalimentación" in win.tabs.tabText(5)

    # Preparar una imagen limpia con fisura y ejecutar inspección
    img_p = tmp_path / "pilar_norte.png"
    Image.fromarray(_make_concrete_photo(260, 200, cracks=[((20, 100), (240, 100), 8)])).save(img_p)
    orig_sha = compute_file_sha256(img_p)

    ds_dir = tmp_path / "feedback_dataset_qt"
    win.feedback_tab.ed_dataset_dir.setText(str(ds_dir))

    pipe = InspectionPipeline(registry=win.registry)
    art = pipe.inspect_single_image(img_p, win._build_normative_context())
    win.pipeline = pipe
    win._on_worker_finished([art])

    # Paso 6 debe cargarse automáticamente con el candidato inspeccionado
    fb = win.feedback_tab
    assert fb.lst_candidates.count() == 1
    assert fb.session is not None

    # Seleccionar Verifica = SI + 2 patologías y verificar vista previa en vivo
    fb.rb_si.setChecked(True)
    fb._positive_checkboxes["Fisura_Corte_Diagonal"].setChecked(True)
    fb._positive_checkboxes["Desconchado_Spalling"].setChecked(True)
    assert (
        "pilar_norte_con_Fisura_Corte_Diagonal__Desconchado_Spalling.png"
        in fb.lbl_filename_preview.text()
    )

    saved_ok = fb._save_current(advance=False)
    assert saved_ok is True

    exp_pos = ds_dir / "images" / "Positive" / "pilar_norte_con_Fisura_Corte_Diagonal__Desconchado_Spalling.png"
    assert exp_pos.is_file()
    assert compute_file_sha256(exp_pos) == orig_sha

    # Cambiar a Verifica = NO con Marca_Encofrado y guardar actualización -> limpia Positive y crea Negative
    fb.rb_no.setChecked(True)
    fb._negative_checkboxes["Marca_Encofrado"].setChecked(True)
    assert "pilar_norte_sin_patologia.png" in fb.lbl_filename_preview.text()
    assert fb._save_current(advance=False) is True

    exp_neg = ds_dir / "images" / "Negative" / "pilar_norte_sin_patologia.png"
    assert not exp_pos.exists()
    assert exp_neg.is_file()
    assert compute_file_sha256(exp_neg) == orig_sha

    store_check = FeedbackDatasetStore(ds_dir)
    rec = store_check.get_record(orig_sha)
    assert rec is not None
    assert rec.verifica == VerificationDecision.NO
    assert rec.false_positive_tags == ["Marca_Encofrado"]

    win.close()
    app.processEvents()


def test_e2e_duplicate_identical_files_cli_error_exit_and_direct_images_dir(tmp_path: Path) -> None:
    """Prueba archivos idénticos en mismo lote (mismo SHA-256), error CSV en CLI y modo --images-dir."""
    img_dir = tmp_path / "fotos_directas"
    img_dir.mkdir()
    arr = _make_concrete_photo(220, 160, cracks=[((20, 80), (200, 80), 6)], seed=99)
    p1 = img_dir / "copia1.png"
    p2 = img_dir / "copia2.png"
    p3 = img_dir / "otra.png"
    Image.fromarray(arr).save(p1)
    p2.write_bytes(p1.read_bytes())  # Exactamente mismo SHA-256 que copia1.png
    Image.fromarray(_make_concrete_photo(220, 160, cracks=None, seed=100)).save(p3)

    runner = CliRunner()
    ds_dir = tmp_path / "ds_directo"
    tpl = tmp_path / "tpl_directo.csv"

    res_tpl = runner.invoke(
        cli_app,
        ["feedback", "export-template", "--images-dir", str(img_dir), "--output", str(tpl), "--dataset", str(ds_dir)],
    )
    assert res_tpl.exit_code == 0, res_tpl.stdout + res_tpl.stderr

    # Completar CSV: copia1 y copia2 válidas (mismo SHA-256 -> 1 creada + 1 duplicada), otra con error (SI sin patología)
    with tpl.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
        fieldnames = list(rows[0].keys())
    for row in rows:
        if row["filename"] in ("copia1.png", "copia2.png"):
            row["verifica"] = "SI"
            row["tipo_patologia"] = "Fisura_Retraccion"
        elif row["filename"] == "otra.png":
            row["verifica"] = "SI"
            row["tipo_patologia"] = ""  # Inválido: SI sin patología
    with tpl.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    res_apply = runner.invoke(
        cli_app,
        ["feedback", "apply", "--images-dir", str(img_dir), "--answers", str(tpl), "--output", str(ds_dir)],
    )
    assert res_apply.exit_code == 1
    assert "Nuevos registros:    1" in res_apply.stdout
    assert "Duplicados omitidos: 1" in res_apply.stdout
    assert "al menos una patología" in (res_apply.stderr + res_apply.stdout)

    # Confirmar exactamente 1 fila en feedback_labels.csv para el SHA-256 duplicado
    store = FeedbackDatasetStore(ds_dir)
    assert len(store.list_records()) == 1


def test_e2e_csv_json_edge_cases_and_sha256_mismatch_protection(tmp_path: Path) -> None:
    """Verifica protección contra CSV de otra corrida, delimitador ';' de Excel ES, comas extra y JSON null/mayúsculas."""
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    dir_a.mkdir()
    dir_b.mkdir()
    Image.fromarray(_make_concrete_photo(180, 140, seed=201)).save(dir_a / "foto.png")
    Image.fromarray(_make_concrete_photo(180, 140, seed=202)).save(dir_b / "foto.png")
    Image.fromarray(_make_concrete_photo(180, 140, seed=203)).save(dir_b / "foto2.png")

    sess_a = FeedbackSession.from_directory(dir_a, dataset_dir=tmp_path / "ds_a")
    sess_b = FeedbackSession.from_directory(dir_b, dataset_dir=tmp_path / "ds_b")

    # 1. CSV generado desde Run A (con sha256 de Run A) NO puede etiquetar Run B aunque compartan 'foto.png'
    tpl_a = sess_a.export_verification_template_csv(tmp_path / "tpl_a.csv")
    with tpl_a.open("r", encoding="utf-8-sig", newline="") as fh:
        rows_a = list(csv.DictReader(fh))
        fns_a = list(rows_a[0].keys())
    rows_a[0]["verifica"] = "SI"
    rows_a[0]["tipo_patologia"] = "Fisura_Flexion"
    with tpl_a.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fns_a)
        w.writeheader()
        w.writerows(rows_a)

    res_wrong_run = sess_b.apply_answers_from_csv(tpl_a)
    assert res_wrong_run.created == 0
    assert len(res_wrong_run.errors) == 1
    assert "SHA-256" in res_wrong_run.errors[0]
    assert len(sess_b.store.list_records()) == 0

    # 2. CSV con delimitador ';' (Excel en español) y encabezado 'Tipo de patología'
    excel_csv = tmp_path / "excel_es.csv"
    excel_csv.write_text(
        'filename;Verifica;Tipo de patología;Notas\n'
        'foto.png;SI;"Fisura_Flexion;Corrosion_Oxido";Exportado desde Excel ES\n',
        encoding="utf-8-sig",
    )
    res_es = sess_b.apply_answers_from_csv(excel_csv)
    assert res_es.created == 1
    assert res_es.errors == []
    rec_b = sess_b.store.get_record(sess_b.find_candidate(filename="foto.png").sha256)
    assert rec_b is not None and rec_b.pathologies == ["Fisura_Flexion", "Corrosion_Oxido"]

    # 3. CSV con coma extra sin comillas no debe crashear con AttributeError y debe procesar filas válidas
    extra_comma_csv = tmp_path / "extra_comma.csv"
    extra_comma_csv.write_text(
        "filename,verifica,tipo_patologia,notas\n"
        "foto.png,SI,Fisura_Flexion,nota con, coma sin comillas\n"
        "foto2.png,NO,,sin fisura\n",
        encoding="utf-8-sig",
    )
    res_comma = sess_b.apply_answers_from_csv(extra_comma_csv)
    assert res_comma.created == 1
    assert len(res_comma.errors) == 1
    assert "columnas extra" in res_comma.errors[0]

    # 4. CSV sin columna 'verifica' debe fallar explícitamente en lugar de omitir todo silenciosamente
    bad_header_csv = tmp_path / "bad_header.csv"
    bad_header_csv.write_text("filename,otra_col\nfoto.png,valor\n", encoding="utf-8-sig")
    with pytest.raises(ValueError, match="verifica"):
        sess_b.apply_answers_from_csv(bad_header_csv)

    # 5. JSON con verifica=null (se omite como blanco) y claves con mayúsculas/espacios
    ans_json = tmp_path / "ans_case.json"
    ans_json.write_text(
        json.dumps(
            [
                {"filename": "foto.png", "verifica": None},
                {"filename": "foto2.png", "Verifica": "SI", "Tipo de patología": ["Eflorescencia"]},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    res_json = sess_b.apply_answers_from_json(ans_json, on_duplicate="update")
    assert res_json.skipped_blank == 1
    assert res_json.updated == 1
    assert res_json.errors == []


def test_e2e_cli_verify_skips_duplicate_sha256_in_same_batch_and_supports_back(tmp_path: Path) -> None:
    """CLI interactivo no debe re-preguntar ni sobrescribir archivos idénticos en el mismo lote y soporta VOLVER."""
    img_dir = tmp_path / "dup_batch"
    img_dir.mkdir()
    p1 = img_dir / "a.png"
    p2 = img_dir / "b.png"
    Image.fromarray(_make_concrete_photo(180, 140, seed=301)).save(p1)
    p2.write_bytes(p1.read_bytes())

    ds_dir = tmp_path / "ds_verify_dup"
    runner = CliRunner()
    # Elegir SI -> VOLVER -> NO -> Enter (Sin_Patologia) -> nota; la segunda copia (b.png) debe omitirse sola
    res = runner.invoke(
        cli_app,
        ["feedback", "verify", "--images-dir", str(img_dir), "--output", str(ds_dir)],
        input="SI\nVOLVER\nNO\n\nverificada una vez\n",
    )
    assert res.exit_code == 0, res.stdout + res.stderr
    assert "SHA-256 duplicado" in res.stdout
    store = FeedbackDatasetStore(ds_dir)
    records = store.list_records()
    assert len(records) == 1
    assert records[0].verifica == VerificationDecision.NO
    assert records[0].notes == "verificada una vez"


def test_desktop_qt_step6_import_syncs_dataset_dir_and_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Importar CSV en Paso 6 debe respetar ed_dataset_dir actual y refrescar checkboxes del candidato activo."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
    from tesa_inspect.ui.feedback_tab import FeedbackVerificationWidget

    app = QApplication.instance() or QApplication([])
    img_dir = tmp_path / "imgs_qt"
    img_dir.mkdir()
    Image.fromarray(_make_concrete_photo(180, 140, seed=401)).save(img_dir / "f1.png")

    ds1 = tmp_path / "ds1"
    ds2 = tmp_path / "ds2"
    widget = FeedbackVerificationWidget(default_dataset_dir=ds1)
    widget.session = FeedbackSession.from_directory(img_dir, dataset_dir=ds1)
    widget._populate_candidate_list()

    # Cambiar destino en el QLineEdit sin disparar editingFinished y luego importar CSV
    widget.ed_dataset_dir.setText(str(ds2))
    ans_csv = tmp_path / "ans_qt.csv"
    ans_csv.write_text("filename,verifica,tipo_patologia\nf1.png,SI,Fisura_Flexion\n", encoding="utf-8-sig")

    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **kw: (str(ans_csv), "CSV (*.csv)"))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: QMessageBox.StandardButton.Ok)

    widget._import_answers_csv()

    assert not (ds1 / "feedback_labels.csv").exists()
    assert (ds2 / "feedback_labels.csv").is_file()
    assert widget.rb_si.isChecked()
    assert widget._positive_checkboxes["Fisura_Flexion"].isChecked()
    assert "f1_con_Fisura_Flexion.png" in widget.lbl_filename_preview.text()

    widget.close()
    app.processEvents()


