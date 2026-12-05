"""Registro y validación de tablas normativas YAML (ACI 224R-01, EN 1992-1-1:2004, EN 1992-3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from tesa_inspect.resources import get_standards_dir
from tesa_inspect.schemas import ConcreteType, NormativeContext, StandardId, TightnessClass


@dataclass(frozen=True)
class ResolvedLimit:
    """Límite normativo resuelto y validado con sus cláusulas, notas legales y criterios de descompresión."""

    standard_id: StandardId
    standard_name: str
    clause: str
    exposure_or_class: str
    concrete_type: ConcreteType | None
    limit_mm: float | None
    decompression_required: bool = False
    decompression_quasi_permanent_check: bool = False
    is_undefined_in_table: bool = False
    notes: list[str] = field(default_factory=list)
    scope_disclaimer: str = ""


class StandardRegistry:
    """Carga y valida los perfiles normativos YAML versionados."""

    def __init__(self, standards_dir: str | Path | None = None) -> None:
        self.standards_dir = Path(standards_dir) if standards_dir is not None else get_standards_dir()
        self._data: dict[StandardId, dict[str, Any]] = {}
        self._load_all()

    def _load_all(self) -> None:
        for sid in StandardId:
            yaml_path = self.standards_dir / f"{sid.value}.yaml"
            if not yaml_path.is_file():
                raise FileNotFoundError(f"Falta archivo normativo obligatorio: {yaml_path}")
            with yaml_path.open("r", encoding="utf-8") as fh:
                loaded = yaml.safe_load(fh)
            if not isinstance(loaded, dict) or loaded.get("id") != sid.value:
                raise ValueError(f"Archivo normativo inválido o id inconsistente en: {yaml_path}")
            self._data[sid] = loaded

    def list_standards(self) -> list[dict[str, str]]:
        """Lista los perfiles normativos disponibles con nombre, versión y cláusula."""
        out: list[dict[str, str]] = []
        for sid, d in self._data.items():
            out.append(
                {
                    "id": sid.value,
                    "name": str(d.get("name", sid.value)),
                    "version": str(d.get("version", "")),
                    "clause": str(d.get("clause", "")),
                    "region": str(d.get("region", "")),
                }
            )
        return out

    def get_raw(self, standard_id: StandardId) -> dict[str, Any]:
        return self._data[standard_id]

    def list_aci_exposures(self) -> list[tuple[str, str, float]]:
        exposures = self._data[StandardId.ACI_224R_01]["exposures"]
        return [(k, str(v["label"]), float(v["limit_mm"])) for k, v in exposures.items()]

    def list_ec2_exposures(self) -> list[tuple[str, str]]:
        d = self._data[StandardId.EC2_2004]
        items: list[tuple[str, str]] = [(k, str(v["label"])) for k, v in d["rules"].items()]
        for k in d.get("undefined_exposures", {}):
            items.append((k, f"{k} — No definida en Tabla 7.1N (Anexo Nacional)"))
        return items

    def list_ec2_part3_classes(self) -> list[tuple[str, str]]:
        classes = self._data[StandardId.EC2_PART3]["tightness_classes"]
        return [(k, str(v["label"])) for k, v in classes.items()]

    def resolve_limit(
        self,
        standard_id: StandardId,
        context: NormativeContext,
        *,
        aci_exposure_override: str | None = None,
        ec2_exposure_override: str | None = None,
    ) -> ResolvedLimit:
        """Resuelve y valida estrictamente el límite normativo (incluso cuando la imagen no tiene escala)."""
        if standard_id == StandardId.ACI_224R_01:
            return self._resolve_aci(context, exposure_override=aci_exposure_override)
        if standard_id == StandardId.EC2_2004:
            return self._resolve_ec2_2004(context, exposure_override=ec2_exposure_override)
        if standard_id == StandardId.EC2_PART3:
            return self._resolve_ec2_part3(context)
        raise ValueError(f"Norma no soportada: {standard_id}")

    def _resolve_aci(self, context: NormativeContext, exposure_override: str | None = None) -> ResolvedLimit:
        d = self._data[StandardId.ACI_224R_01]
        exp_key = (exposure_override or context.aci_exposure).strip()
        exposures = d["exposures"]
        if exp_key not in exposures:
            raise ValueError(
                f"Exposición ACI 224R-01 inválida: '{exp_key}'. Valores permitidos: {sorted(exposures.keys())}"
            )
        entry = exposures[exp_key]
        notes = list(entry.get("notes", []))
        if context.concrete_type != ConcreteType.ARMADO:
            notes.append(
                "Advertencia: ACI 224R-01 Tabla 4.1 aplica específicamente a hormigón armado; "
                "para hormigón pretensado emplear Eurocódigo 2 o normativa específica de pretensado."
            )
        notes.append(
            "Nota oficial ACI 224R-01 Tabla 4.1: Se espera que una porción de las fisuras en la estructura "
            "exceda estos valores guía de servicio."
        )
        return ResolvedLimit(
            standard_id=StandardId.ACI_224R_01,
            standard_name=str(d["name"]),
            clause=str(d["clause"]),
            exposure_or_class=f"{exp_key} ({entry['label']})",
            concrete_type=context.concrete_type,
            limit_mm=float(entry["limit_mm"]),
            decompression_required=False,
            notes=notes,
            scope_disclaimer=str(d.get("scope_disclaimer", "")).strip(),
        )

    def _resolve_ec2_2004(self, context: NormativeContext, exposure_override: str | None = None) -> ResolvedLimit:
        d = self._data[StandardId.EC2_2004]
        exp_key = (exposure_override or context.ec2_exposure).strip().upper()
        undefined_map = d.get("undefined_exposures", {})
        if exp_key in undefined_map:
            return ResolvedLimit(
                standard_id=StandardId.EC2_2004,
                standard_name=str(d["name"]),
                clause=str(d["clause"]),
                exposure_or_class=exp_key,
                concrete_type=context.concrete_type,
                limit_mm=None,
                decompression_required=False,
                is_undefined_in_table=True,
                notes=[str(undefined_map[exp_key])],
                scope_disclaimer=str(d.get("scope_disclaimer", "")).strip(),
            )

        rules = d["rules"]
        if exp_key not in rules:
            valid = sorted(list(rules.keys()) + list(undefined_map.keys()))
            raise ValueError(f"Clase de exposición EN 206 inválida para EC2: '{exp_key}'. Permitidas: {valid}")

        exp_rule = rules[exp_key]
        conc_key = context.concrete_type.value
        cell = exp_rule[conc_key]
        notes = list(cell.get("notes", []))
        if context.national_annex_note:
            notes.append(f"Anexo Nacional declarado: {context.national_annex_note}")

        return ResolvedLimit(
            standard_id=StandardId.EC2_2004,
            standard_name=str(d["name"]),
            clause=str(d["clause"]),
            exposure_or_class=f"{exp_key} ({exp_rule['label']})",
            concrete_type=context.concrete_type,
            limit_mm=float(cell["limit_mm"]) if cell.get("limit_mm") is not None else None,
            decompression_required=bool(cell.get("decompression", False)),
            decompression_quasi_permanent_check=bool(cell.get("decompression_quasi_permanent_check", False)),
            notes=notes,
            scope_disclaimer=str(d.get("scope_disclaimer", "")).strip(),
        )

    def _resolve_ec2_part3(self, context: NormativeContext) -> ResolvedLimit:
        d = self._data[StandardId.EC2_PART3]
        cls_key = context.tightness_class.value
        classes = d["tightness_classes"]
        if cls_key not in classes:
            raise ValueError(f"Clase de estanqueidad EN 1992-3 inválida: '{cls_key}'.")

        entry = classes[cls_key]
        mode = str(entry["mode"])
        notes = list(entry.get("notes", []))

        if mode == "fixed_limit":
            limit_mm: float | None = float(entry["limit_mm"])
            decompression = False
            exp_label = f"{cls_key} ({entry['label']})"
        elif mode == "linear_interpolation_hd_h":
            if context.ratio_hD_h is None or context.ratio_hD_h <= 0.0:
                raise ValueError(
                    "EN 1992-3 Clase 1 requiere especificar el gradiente hidráulico ratio_hD_h > 0."
                )
            r = float(context.ratio_hD_h)
            r_min = float(entry["ratio_min"])
            r_max = float(context.ec2_part3_ratio_max)
            w_at_min = float(entry["limit_at_ratio_min_mm"])
            w_at_max = float(entry["limit_at_ratio_max_mm"])

            if r <= r_min:
                limit_mm = w_at_min
            elif r >= r_max:
                limit_mm = w_at_max
            else:
                frac = (r - r_min) / (r_max - r_min)
                limit_mm = w_at_min - frac * (w_at_min - w_at_max)
            limit_mm = round(limit_mm, 4)
            decompression = False
            exp_label = f"{cls_key} (h_D/h = {r:.2f}, rango [{r_min:.0f}, {r_max:.0f}])"
        elif mode == "no_through_cracks":
            limit_mm = None
            decompression = True
            exp_label = f"{cls_key} ({entry['label']})"
        else:
            raise ValueError(f"Modo desconocido en EN 1992-3: {mode}")

        return ResolvedLimit(
            standard_id=StandardId.EC2_PART3,
            standard_name=str(d["name"]),
            clause=str(d["clause"]),
            exposure_or_class=exp_label,
            concrete_type=context.concrete_type,
            limit_mm=limit_mm,
            decompression_required=decompression,
            notes=notes,
            scope_disclaimer=str(d.get("scope_disclaimer", "")).strip(),
        )
