"""Pruebas unitarias exhaustivas del módulo de retroalimentación (taxonomía, nombres Windows, SHA-256 y store)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from tesa_inspect.feedback import (
    BinaryFeedbackLabel,
    DuplicateFeedbackError,
    FeedbackCandidate,
    FeedbackDatasetStore,
    FeedbackDecisionInput,
    PathologyCategory,
    PathologyTaxonomy,
    VerificationDecision,
    build_feedback_filename,
    parse_pathology_input,
    sanitize_token,
)
from tesa_inspect.io.image_loader import compute_file_sha256


def _save_test_image(path: Path, value: int = 180, size: tuple[int, int] = (80, 60)) -> str:
    arr = np.full((size[1], size[0], 3), value, dtype=np.uint8)
    arr[20:25, 10:70] = max(0, value - 120)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
    return compute_file_sha256(path)


def test_taxonomy_contains_exact_agreed_concrete_pathologies() -> None:
    tax = PathologyTaxonomy()
    grouped = tax.list_by_category()

    assert [d.code for d in grouped[PathologyCategory.FISURACION]] == [
        "Fisura_Flexion",
        "Fisura_Corte_Diagonal",
        "Fisura_Retraccion",
        "Fisura_Mapa",
        "Fisura_Corrosiva",
        "Fisura_Termica",
        "Fisura_Asentamiento",
        "Microfisura_Capilar",
    ]
    assert [d.code for d in grouped[PathologyCategory.DETERIORO_SUPERFICIAL_ARMADURAS]] == [
        "Desconchado_Spalling",
        "Delaminacion",
        "Armadura_Expuesta",
        "Corrosion_Oxido",
        "Coquera_Segregacion",
        "Descascaramiento_Scaling",
        "Erosion_Abrasion",
    ]
    assert [d.code for d in grouped[PathologyCategory.HUMEDAD_QUIMICO_BIOLOGICO]] == [
        "Eflorescencia",
        "Humedad_Filtracion",
        "Exudacion_Calcarea",
        "Ataque_Biologico",
    ]
    assert [d.code for d in grouped[PathologyCategory.FALSO_POSITIVO_SIN_PATOLOGIA]] == [
        "Sin_Patologia",
        "Junta_Constructiva",
        "Marca_Encofrado",
        "Sombra_Cable_Mancha",
    ]
    assert len(tax.list_all()) == 23


def test_parse_and_validate_pathology_combinations_and_errors() -> None:
    tax = PathologyTaxonomy()

    assert parse_pathology_input("[Fisura_Flexion;Corrosion_Oxido]") == ["Fisura_Flexion", "Corrosion_Oxido"]
    assert parse_pathology_input("Fisura_Flexion; Eflorescencia , Armadura_Expuesta") == [
        "Fisura_Flexion",
        "Eflorescencia",
        "Armadura_Expuesta",
    ]
    assert parse_pathology_input("[]") == []
    assert parse_pathology_input(None) == []

    # Normalización insensible a mayúsculas/acentos y deduplicación preservando orden
    pats, fps = tax.validate_decision_labels(
        VerificationDecision.SI,
        "[fisura_flexión;CORROSION_OXIDO;Fisura_Flexion]",
    )
    assert pats == ["Fisura_Flexion", "Corrosion_Oxido"]
    assert fps == []

    # Errores estrictos en SI
    with pytest.raises(ValueError, match="al menos una patología"):
        tax.validate_decision_labels(VerificationDecision.SI, [])
    with pytest.raises(ValueError, match="grupo D"):
        tax.validate_decision_labels(VerificationDecision.SI, ["Junta_Constructiva"])
    with pytest.raises(ValueError, match="Patología desconocida"):
        tax.validate_decision_labels(VerificationDecision.SI, ["Patologia_Inventada"])

    # Patología personalizada solo cuando allow_custom_pathology=True
    custom_pats, _ = tax.validate_decision_labels(
        VerificationDecision.SI,
        ["Fisura_Flexion", "Daño por Impacto #2"],
        allow_custom_pathology=True,
    )
    assert custom_pats == ["Fisura_Flexion", "Dano_por_Impacto_2"]

    # Verifica = NO
    pats_no, fps_default = tax.validate_decision_labels(VerificationDecision.NO, [])
    assert pats_no == []
    assert fps_default == ["Sin_Patologia"]

    # En NO se acepta etiqueta D tanto en false_positive_tags como en pathologies
    pats_no2, fps_junta = tax.validate_decision_labels(VerificationDecision.NO, ["junta_constructiva"])
    assert pats_no2 == []
    assert fps_junta == ["Junta_Constructiva"]

    # En NO se rechaza una patología positiva (grupo A/B/C)
    with pytest.raises(ValueError, match="Verifica = SI"):
        tax.validate_decision_labels(VerificationDecision.NO, ["Fisura_Flexion"])

    # En OMITIR no se permiten patologías ni falsos positivos
    assert tax.validate_decision_labels(VerificationDecision.OMITIR, []) == ([], [])
    with pytest.raises(ValueError, match="OMITIR"):
        tax.validate_decision_labels(VerificationDecision.OMITIR, ["Fisura_Flexion"])

    # Resolución por índice numérico 1-based
    assert tax.resolve_selection_tokens("1;12", verifica=VerificationDecision.SI) == [
        "Fisura_Flexion",
        "Corrosion_Oxido",
    ]
    assert tax.resolve_selection_tokens("2", verifica=VerificationDecision.NO) == ["Junta_Constructiva"]
    with pytest.raises(ValueError, match="fuera de rango"):
        tax.resolve_selection_tokens("99", verifica=VerificationDecision.SI)


def test_filename_sanitization_collisions_and_windows_path_length(tmp_path: Path) -> None:
    sha_a = "a" * 64
    sha_b = "b" * 64

    # Esquema base SI y NO
    assert (
        build_feedback_filename(
            "muro_norte.jpg",
            VerificationDecision.SI,
            ["Fisura_Flexion", "Corrosion_Oxido"],
            sha256=sha_a,
        )
        == "muro_norte_con_Fisura_Flexion__Corrosion_Oxido.jpg"
    )
    assert (
        build_feedback_filename(
            "losa_limpia.PNG",
            VerificationDecision.NO,
            [],
            sha256=sha_a,
        )
        == "losa_limpia_sin_patologia.png"
    )

    # Acentos, espacios y caracteres prohibidos en Windows
    fname_dirty = build_feedback_filename(
        'Muro sótano #1 <norte>: "tramo ñ"?.JPEG',
        VerificationDecision.SI,
        ["Fisura_Corte_Diagonal"],
        sha256=sha_a,
    )
    assert fname_dirty == "Muro_sotano_1_norte_tramo_n_con_Fisura_Corte_Diagonal.jpeg"
    for bad_ch in '<>:"/\\|?*':
        assert bad_ch not in fname_dirty

    # Nombres reservados de Windows (CON, NUL, COM1) y stem vacío
    assert sanitize_token("CON") == "img_CON"
    assert sanitize_token("nul") == "img_nul"
    assert sanitize_token("COM1") == "img_COM1"
    assert build_feedback_filename("CON.jpg", VerificationDecision.NO, [], sha256=sha_a) == "img_CON_sin_patologia.jpg"
    assert build_feedback_filename("???.png", VerificationDecision.NO, [], sha256=sha_a).startswith(f"imagen_{sha_a[:8]}")

    # Colisión entre dos imágenes distintas con mismo nombre -> añade sha256[:8]
    def _owner_lookup(name: str) -> str | None:
        if name == "foto_con_Fisura_Flexion.jpg":
            return sha_a
        return None

    # Mismo SHA-256 reutiliza el nombre sin sufijo extra
    assert (
        build_feedback_filename(
            "foto.jpg",
            VerificationDecision.SI,
            ["Fisura_Flexion"],
            sha256=sha_a,
            owner_sha256_lookup=_owner_lookup,
        )
        == "foto_con_Fisura_Flexion.jpg"
    )
    # Distinto SHA-256 desambigua con sha_b[:8]
    assert (
        build_feedback_filename(
            "foto.jpg",
            VerificationDecision.SI,
            ["Fisura_Flexion"],
            sha256=sha_b,
            owner_sha256_lookup=_owner_lookup,
        )
        == f"foto_{sha_b[:8]}_con_Fisura_Flexion.jpg"
    )

    # Protección estricta de longitud de ruta Windows (15 patologías + nombre muy largo + carpeta profunda)
    deep_dir = tmp_path / ("subcarpeta_larga_" * 4) / "images" / "Positive"
    deep_dir.mkdir(parents=True, exist_ok=True)
    many_pats = [
        "Fisura_Flexion",
        "Fisura_Corte_Diagonal",
        "Fisura_Retraccion",
        "Fisura_Mapa",
        "Fisura_Corrosiva",
        "Fisura_Termica",
        "Fisura_Asentamiento",
        "Microfisura_Capilar",
        "Desconchado_Spalling",
        "Delaminacion",
        "Armadura_Expuesta",
        "Corrosion_Oxido",
        "Coquera_Segregacion",
        "Eflorescencia",
        "Humedad_Filtracion",
    ]
    long_fname = build_feedback_filename(
        "inspeccion_puente_rio_sur_estribo_norte_seccion_transversal_numero_001234567890.jpg",
        VerificationDecision.SI,
        many_pats,
        sha256=sha_a,
        target_dir=deep_dir,
        max_path_length=240,
        max_filename_length=140,
    )
    full_out = deep_dir.resolve() / long_fname
    assert len(str(full_out)) <= 240
    assert len(long_fname) <= 140
    assert "_con_" in long_fname
    assert long_fname.endswith(".jpg")


def test_store_blocks_overlays_and_enforces_sha256_dedup_and_updates(tmp_path: Path) -> None:
    clean_img = tmp_path / "originals" / "viga_01.png"
    sha_clean = _save_test_image(clean_img, value=190)

    overlay_img = tmp_path / "runs" / "run1" / "overlays" / "IMG-001_overlay.png"
    _save_test_image(overlay_img, value=50)

    store = FeedbackDatasetStore(tmp_path / "feedback_dataset")

    # 1. Bloqueo estricto si se intenta exportar el overlay rojo
    cand_overlay = FeedbackCandidate(
        run_id="run1",
        image_id="IMG-001",
        filename="viga_01.png",
        relative_path="viga_01.png",
        sha256=sha_clean,
        source_image_path=overlay_img,
        overlay_path=overlay_img,
        predicted_positive=True,
        probability_crack=0.92,
        cracks_count=1,
    )
    with pytest.raises(ValueError, match="overlay|máscara"):
        store.record_feedback(
            cand_overlay,
            FeedbackDecisionInput(verifica="SI", pathologies=["Fisura_Flexion"]),
        )

    # 2. Bloqueo estricto si el SHA-256 no coincide con el original limpio
    tampered_img = tmp_path / "originals" / "viga_modificada.png"
    _save_test_image(tampered_img, value=110)
    cand_mismatch = cand_overlay.model_copy(update={"source_image_path": tampered_img})
    with pytest.raises(ValueError, match="SHA-256"):
        store.record_feedback(
            cand_mismatch,
            FeedbackDecisionInput(verifica="SI", pathologies=["Fisura_Flexion"]),
        )

    # 3. Registro válido -> copia exacta byte-a-byte de la imagen limpia
    cand_valid = cand_overlay.model_copy(update={"source_image_path": clean_img})
    res1 = store.record_feedback(
        cand_valid,
        FeedbackDecisionInput(
            verifica="SI",
            pathologies=["Fisura_Flexion", "Corrosion_Oxido"],
            inspector_name="Ing. A",
            notes="Fisura en zona traccionada",
        ),
    )
    assert res1.action == "created"
    assert res1.record.binary_label == BinaryFeedbackLabel.POSITIVE
    assert res1.record.pathologies_csv == "Fisura_Flexion;Corrosion_Oxido"
    assert res1.exported_image_path is not None and res1.exported_image_path.is_file()
    assert res1.exported_image_path.name == "viga_01_con_Fisura_Flexion__Corrosion_Oxido.png"
    assert res1.exported_image_path.read_bytes() == clean_img.read_bytes()
    assert compute_file_sha256(res1.exported_image_path) == sha_clean

    # 4. Política de duplicados: skip y error
    res_skip = store.record_feedback(
        cand_valid,
        FeedbackDecisionInput(verifica="NO"),
        on_duplicate="skip",
    )
    assert res_skip.action == "skipped_duplicate"
    assert res_skip.record.verifica == VerificationDecision.SI

    with pytest.raises(DuplicateFeedbackError):
        store.record_feedback(
            cand_valid,
            FeedbackDecisionInput(verifica="NO"),
            on_duplicate="error",
        )

    # 5. Política update: cambiar de SI -> NO elimina imagen antigua de Positive y crea la de Negative
    old_pos_path = res1.exported_image_path
    res_upd = store.record_feedback(
        cand_valid,
        FeedbackDecisionInput(
            verifica="NO",
            false_positive_tags=["Junta_Constructiva"],
            notes="Era junta de dilatación",
        ),
        on_duplicate="update",
    )
    assert res_upd.action == "updated"
    assert res_upd.record.binary_label == BinaryFeedbackLabel.NEGATIVE
    assert res_upd.record.pathologies == []
    assert res_upd.record.false_positive_tags == ["Junta_Constructiva"]
    assert not old_pos_path.exists()
    assert res_upd.exported_image_path is not None and res_upd.exported_image_path.is_file()
    assert res_upd.exported_image_path.name == "viga_01_sin_patologia.png"

    # 6. Actualizar a OMITIR elimina copia de Negative y deja 1 sola fila por sha256 en CSV
    old_neg_path = res_upd.exported_image_path
    res_omit = store.record_feedback(
        cand_valid,
        FeedbackDecisionInput(verifica="OMITIR", notes="Foto borrosa"),
        on_duplicate="update",
    )
    assert res_omit.action == "updated"
    assert res_omit.exported_image_path is None
    assert not old_neg_path.exists()

    with store.labels_csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["sha256"] == sha_clean
    assert rows[0]["verifica"] == "OMITIR"
    assert rows[0]["binary_label"] == ""

    # Verificar log JSONL append-only (created + skipped_duplicate + updated + updated = 4 eventos)
    log_lines = [json.loads(line) for line in store.log_jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [e["action"] for e in log_lines] == ["created", "skipped_duplicate", "updated", "updated"]

    # Recargar almacén desde disco y confirmar persistencia
    reloaded = FeedbackDatasetStore(tmp_path / "feedback_dataset")
    assert reloaded.has_sha256(sha_clean)
    assert reloaded.get_record(sha_clean).verifica == VerificationDecision.OMITIR


def test_store_lazy_dir_creation_and_path_traversal_protection(tmp_path: Path) -> None:
    ds_dir = tmp_path / "lazy_ds"
    store = FeedbackDatasetStore(ds_dir)
    st = store.get_stats()
    assert st.total_records == 0
    assert not ds_dir.exists()

    # Path traversal en filename jamás puede salir de target_dir
    safe_name = build_feedback_filename(
        "../../secret/../../foto_campo.jpg",
        VerificationDecision.SI,
        ["Fisura_Flexion"],
        sha256="c" * 64,
    )
    assert safe_name == "foto_campo_con_Fisura_Flexion.jpg"
    assert "/" not in safe_name and "\\" not in safe_name and ".." not in safe_name


def test_naming_tight_budget_collisions_terminate_without_infinite_loop() -> None:
    sha_a = "a" * 64
    sha_b = "b" * 64
    occupied: set[str] = set()

    # Presupuesto muy ajustado (24 chars): las primeras 5 colisiones deben desambiguarse sin colgarse
    def _finite_collision_lookup(name: str) -> str | None:
        if len(occupied) < 5:
            occupied.add(name)
            return sha_b
        return sha_b if name in occupied else None

    fname = build_feedback_filename(
        "viga.jpg",
        VerificationDecision.SI,
        ["Desconchado_Spalling"],
        sha256=sha_a,
        owner_sha256_lookup=_finite_collision_lookup,
        max_filename_length=24,
    )
    assert len(fname) <= 24
    assert fname not in occupied
    assert fname.endswith(".jpg")

    # Si absolutamente todo colisiona en presupuesto mínimo, debe lanzar ValueError y nunca bucle infinito
    with pytest.raises(ValueError, match="colisiones"):
        build_feedback_filename(
            "viga.jpg",
            VerificationDecision.SI,
            ["Desconchado_Spalling"],
            sha256=sha_a,
            owner_sha256_lookup=lambda _name: sha_b,
            max_filename_length=20,
        )


def test_taxonomy_omitir_rejects_numeric_indices() -> None:
    tax = PathologyTaxonomy()
    assert tax.resolve_selection_tokens("", verifica=VerificationDecision.OMITIR) == []
    with pytest.raises(ValueError, match="OMITIR"):
        tax.resolve_selection_tokens("1", verifica=VerificationDecision.OMITIR)


def test_store_atomic_rollback_cross_instance_refresh_and_derived_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tesa_inspect.feedback.store import is_forbidden_derived_image_path

    # Bloqueo ampliado de overlays/máscaras independientemente de extensión
    assert is_forbidden_derived_image_path(tmp_path / "IMG-001_overlay.jpg")
    assert is_forbidden_derived_image_path(tmp_path / "IMG-001_mask.png")
    assert is_forbidden_derived_image_path(tmp_path / "IMG-001_probmap.jpeg")

    img1 = tmp_path / "orig" / "foto_a.png"
    img2 = tmp_path / "orig" / "foto_b.png"
    sha1 = _save_test_image(img1, value=190)
    sha2 = _save_test_image(img2, value=120)

    cand1 = FeedbackCandidate(
        run_id="r1",
        image_id="IMG-001",
        filename="foto_a.png",
        relative_path="foto_a.png",
        sha256=sha1,
        source_image_path=img1,
    )
    cand2 = FeedbackCandidate(
        run_id="r1",
        image_id="IMG-002",
        filename="foto_b.png",
        relative_path="foto_b.png",
        sha256=sha2,
        source_image_path=img2,
    )

    ds_dir = tmp_path / "feedback_atomic"
    store1 = FeedbackDatasetStore(ds_dir)
    store2 = FeedbackDatasetStore(ds_dir)

    # 1. Escrituras secuenciales desde dos instancias no deben pisarse entre sí
    r1 = store1.record_feedback(cand1, FeedbackDecisionInput(verifica="SI", pathologies=["Fisura_Flexion"]))
    store2.record_feedback(cand2, FeedbackDecisionInput(verifica="NO"))
    assert len(FeedbackDatasetStore(ds_dir).list_records()) == 2
    assert store1.has_sha256(sha2)

    # 2. Fallo al reemplazar CSV (p. ej. abierto en Excel) debe hacer rollback completo sin borrar imagen anterior
    old_pos_img = r1.exported_image_path
    assert old_pos_img is not None and old_pos_img.is_file()

    def _fail_replace(*_args, **_kwargs):
        raise PermissionError("CSV bloqueado por Excel")

    monkeypatch.setattr("tesa_inspect.feedback.store.os.replace", _fail_replace)
    with pytest.raises(PermissionError):
        store1.record_feedback(cand1, FeedbackDecisionInput(verifica="NO"), on_duplicate="update")

    assert old_pos_img.is_file()
    assert not (ds_dir / "images" / "Negative" / "foto_a_sin_patologia.png").exists()
    assert store1.get_record(sha1).verifica == VerificationDecision.SI
    assert FeedbackDatasetStore(ds_dir).get_record(sha1).verifica == VerificationDecision.SI

    # 3. Si falla validación de ruta larga, no debe crear carpetas vacías huérfanas
    ds_too_long = tmp_path / "ds_long_fail"
    store_short = FeedbackDatasetStore(ds_too_long, max_path_length=20)
    with pytest.raises(ValueError, match="demasiado larga"):
        store_short.record_feedback(cand1, FeedbackDecisionInput(verifica="SI", pathologies=["Fisura_Flexion"]))
    assert not ds_too_long.exists()


