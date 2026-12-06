"""Taxonomía declarativa de patologías y falsos positivos en hormigón estructural."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Iterable, Sequence

import yaml

from tesa_inspect.feedback.naming import sanitize_token
from tesa_inspect.feedback.schemas import (
    PathologyCategory,
    PathologyDefinition,
    VerificationDecision,
)
from tesa_inspect.resources import get_feedback_taxonomy_path

_SPLIT_RE = re.compile(r"[;,\n]+")


def _normalize_lookup_key(raw: str) -> str:
    norm = unicodedata.normalize("NFKD", str(raw).strip())
    ascii_only = norm.encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", ascii_only).strip("_").lower()
    return cleaned


DEFAULT_TAXONOMY_DATA: dict[str, object] = {
    "version": "1.0.0",
    "categories": {
        "fisuracion": {
            "code": "A",
            "title": "A. Fisuración",
            "applicable_when": "SI",
            "items": [
                {"code": "Fisura_Flexion", "label": "Fisura por flexión", "description": ""},
                {"code": "Fisura_Corte_Diagonal", "label": "Fisura por corte diagonal", "description": ""},
                {"code": "Fisura_Retraccion", "label": "Fisura por retracción", "description": ""},
                {"code": "Fisura_Mapa", "label": "Fisura en mapa (reticular)", "description": ""},
                {"code": "Fisura_Corrosiva", "label": "Fisura por corrosión de armaduras", "description": ""},
                {"code": "Fisura_Termica", "label": "Fisura térmica", "description": ""},
                {"code": "Fisura_Asentamiento", "label": "Fisura por asentamiento", "description": ""},
                {"code": "Microfisura_Capilar", "label": "Microfisura capilar", "description": ""},
            ],
        },
        "deterioro_superficial_armaduras": {
            "code": "B",
            "title": "B. Deterioro superficial y de armaduras",
            "applicable_when": "SI",
            "items": [
                {"code": "Desconchado_Spalling", "label": "Desconchado (Spalling)", "description": ""},
                {"code": "Delaminacion", "label": "Delaminación", "description": ""},
                {"code": "Armadura_Expuesta", "label": "Armadura expuesta", "description": ""},
                {"code": "Corrosion_Oxido", "label": "Corrosión / manchas de óxido", "description": ""},
                {"code": "Coquera_Segregacion", "label": "Coquera / segregación", "description": ""},
                {"code": "Descascaramiento_Scaling", "label": "Descascaramiento (Scaling)", "description": ""},
                {"code": "Erosion_Abrasion", "label": "Erosión / abrasión", "description": ""},
            ],
        },
        "humedad_quimico_biologico": {
            "code": "C",
            "title": "C. Humedad y agentes químicos/biológicos",
            "applicable_when": "SI",
            "items": [
                {"code": "Eflorescencia", "label": "Eflorescencia", "description": ""},
                {"code": "Humedad_Filtracion", "label": "Humedad / filtración", "description": ""},
                {"code": "Exudacion_Calcarea", "label": "Exudación calcárea", "description": ""},
                {"code": "Ataque_Biologico", "label": "Ataque biológico", "description": ""},
            ],
        },
        "falso_positivo_sin_patologia": {
            "code": "D",
            "title": "D. Falsos positivos / sin patología (cuando Verifica = NO)",
            "applicable_when": "NO",
            "items": [
                {"code": "Sin_Patologia", "label": "Sin patología", "description": ""},
                {"code": "Junta_Constructiva", "label": "Junta constructiva / dilatación", "description": ""},
                {"code": "Marca_Encofrado", "label": "Marca de encofrado", "description": ""},
                {"code": "Sombra_Cable_Mancha", "label": "Sombra, cable o mancha superficial", "description": ""},
            ],
        },
    },
}


def parse_pathology_input(raw: str | Sequence[str] | None) -> list[str]:
    """Parsea entradas en formato lista, 'Nombre1;Nombre2' o '[Nombre1;Nombre2,...]'."""
    if raw is None:
        return []
    tokens: list[str] = []
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1].strip()
        if not text:
            return []
        for part in _SPLIT_RE.split(text):
            cleaned = part.strip().strip("\"'")
            if cleaned:
                tokens.append(cleaned)
    else:
        for item in raw:
            if item is None:
                continue
            sub = str(item).strip()
            if not sub:
                continue
            if any(sep in sub for sep in (";", ",", "\n")) or (sub.startswith("[") and sub.endswith("]")):
                tokens.extend(parse_pathology_input(sub))
            else:
                tokens.append(sub.strip("\"'"))
    return tokens


class PathologyTaxonomy:
    """Registro determinista de la taxonomía de patologías y falsos positivos en hormigón."""

    def __init__(self, yaml_path: str | Path | None = None) -> None:
        raw_data = self._load_raw_data(yaml_path)
        self.version: str = str(raw_data.get("version", "1.0.0"))
        self._items: list[PathologyDefinition] = []
        self._by_code: dict[str, PathologyDefinition] = {}
        self._by_norm_key: dict[str, PathologyDefinition] = {}

        categories_raw = raw_data.get("categories", {})
        if not isinstance(categories_raw, dict):
            raise ValueError("Formato inválido en taxonomía YAML: falta la sección 'categories'.")

        for cat_key, cat_info in categories_raw.items():
            category = PathologyCategory(cat_key)
            letter = str(cat_info.get("code", "")).strip()
            title = str(cat_info.get("title", cat_key)).strip()
            applicable = str(cat_info.get("applicable_when", "SI")).strip().upper()
            if applicable not in ("SI", "NO"):
                raise ValueError(f"applicable_when inválido para categoría '{cat_key}': {applicable}")
            for entry in cat_info.get("items", []):
                defn = PathologyDefinition(
                    code=str(entry["code"]).strip(),
                    label=str(entry.get("label", entry["code"])).strip(),
                    category=category,
                    category_letter=letter,
                    category_title=title,
                    applicable_when=applicable,  # type: ignore[arg-type]
                    description=str(entry.get("description", "")).strip(),
                )
                if defn.code in self._by_code:
                    raise ValueError(f"Código de patología duplicado en taxonomía: {defn.code}")
                self._items.append(defn)
                self._by_code[defn.code] = defn
                self._by_norm_key[_normalize_lookup_key(defn.code)] = defn
                self._by_norm_key[_normalize_lookup_key(defn.label)] = defn

    @staticmethod
    def _load_raw_data(yaml_path: str | Path | None) -> dict[str, object]:
        path = Path(yaml_path) if yaml_path is not None else get_feedback_taxonomy_path()
        if path.is_file():
            with path.open("r", encoding="utf-8") as fh:
                loaded = yaml.safe_load(fh)
            if isinstance(loaded, dict):
                return loaded
        elif yaml_path is not None:
            raise FileNotFoundError(f"Archivo de taxonomía no encontrado: {path}")
        return DEFAULT_TAXONOMY_DATA

    def list_all(self) -> list[PathologyDefinition]:
        return list(self._items)

    def list_positive(self) -> list[PathologyDefinition]:
        """Patologías aplicables cuando Verifica = SI (Grupos A, B y C)."""
        return [d for d in self._items if d.applicable_when == "SI"]

    def list_negative(self) -> list[PathologyDefinition]:
        """Etiquetas de falsos positivos / sin patología aplicables cuando Verifica = NO (Grupo D)."""
        return [d for d in self._items if d.applicable_when == "NO"]

    def list_by_category(self) -> dict[PathologyCategory, list[PathologyDefinition]]:
        grouped: dict[PathologyCategory, list[PathologyDefinition]] = {}
        for item in self._items:
            grouped.setdefault(item.category, []).append(item)
        return grouped

    def positive_codes(self) -> list[str]:
        return [d.code for d in self.list_positive()]

    def negative_codes(self) -> list[str]:
        return [d.code for d in self.list_negative()]

    def resolve_definition(self, token: str) -> PathologyDefinition | None:
        if token in self._by_code:
            return self._by_code[token]
        return self._by_norm_key.get(_normalize_lookup_key(token))

    def resolve_selection_tokens(
        self,
        raw: str | Sequence[str] | None,
        *,
        verifica: VerificationDecision,
    ) -> list[str]:
        """Resuelve nombres o índices numéricos (1..N) según la decisión Verifica."""
        tokens = parse_pathology_input(raw)
        if verifica == VerificationDecision.OMITIR:
            if tokens:
                raise ValueError(
                    "Cuando Verifica = OMITIR no existen índices ni etiquetas de patología válidos."
                )
            return []
        pool = self.list_positive() if verifica == VerificationDecision.SI else self.list_negative()
        resolved: list[str] = []
        for tok in tokens:
            if tok.isdigit():
                idx = int(tok)
                if 1 <= idx <= len(pool):
                    resolved.append(pool[idx - 1].code)
                else:
                    raise ValueError(
                        f"Índice de patología fuera de rango: {idx}. Rango válido para Verifica={verifica.value}: 1..{len(pool)}."
                    )
            else:
                resolved.append(tok)
        return resolved

    def validate_decision_labels(
        self,
        verifica: VerificationDecision,
        pathologies: Iterable[str] | str | None = None,
        false_positive_tags: Iterable[str] | str | None = None,
        *,
        allow_custom_pathology: bool = False,
    ) -> tuple[list[str], list[str]]:
        """Valida y normaliza etiquetas según Verifica (SI / NO / OMITIR).

        Devuelve (pathologies_normalizadas, false_positive_tags_normalizadas).
        """
        raw_pats = parse_pathology_input(list(pathologies) if not isinstance(pathologies, (str, type(None))) else pathologies)
        raw_fp = parse_pathology_input(
            list(false_positive_tags) if not isinstance(false_positive_tags, (str, type(None))) else false_positive_tags
        )

        if verifica == VerificationDecision.OMITIR:
            if raw_pats or raw_fp:
                raise ValueError(
                    "Cuando Verifica = OMITIR no se deben asignar patologías ni etiquetas de falso positivo "
                    "(use el campo 'notes' para explicar el motivo de omisión)."
                )
            return [], []

        if verifica == VerificationDecision.SI:
            if raw_fp:
                raise ValueError(
                    "No se permiten etiquetas de falso positivo cuando Verifica = SI."
                )
            if not raw_pats:
                raise ValueError(
                    "Cuando Verifica = SI debe seleccionar al menos una patología "
                    f"(ejemplos: {', '.join(self.positive_codes()[:4])}...)."
                )
            normalized: list[str] = []
            seen: set[str] = set()
            for tok in raw_pats:
                defn = self.resolve_definition(tok)
                if defn is not None:
                    if defn.applicable_when != "SI":
                        raise ValueError(
                            f"La etiqueta '{defn.code}' pertenece al grupo D (Verifica = NO) "
                            "y no puede usarse cuando Verifica = SI."
                        )
                    code = defn.code
                elif allow_custom_pathology:
                    code = sanitize_token(tok, fallback="")
                    if not code:
                        raise ValueError(f"Nombre de patología personalizada inválido: '{tok}'.")
                else:
                    raise ValueError(
                        f"Patología desconocida: '{tok}'. Códigos válidos para Verifica = SI: "
                        + ", ".join(self.positive_codes())
                    )
                if code not in seen:
                    seen.add(code)
                    normalized.append(code)
            return normalized, []

        # verifica == VerificationDecision.NO
        combined_neg = [*raw_fp, *raw_pats]
        if not combined_neg:
            return [], ["Sin_Patologia"]

        normalized_fp: list[str] = []
        seen_fp: set[str] = set()
        for tok in combined_neg:
            defn = self.resolve_definition(tok)
            if defn is not None:
                if defn.applicable_when != "NO":
                    raise ValueError(
                        f"La patología '{defn.code}' corresponde a Verifica = SI "
                        "y no puede asignarse cuando Verifica = NO."
                    )
                code = defn.code
            elif allow_custom_pathology:
                code = sanitize_token(tok, fallback="")
                if not code:
                    raise ValueError(f"Etiqueta de falso positivo personalizada inválida: '{tok}'.")
            else:
                raise ValueError(
                    f"Etiqueta de falso positivo desconocida: '{tok}'. "
                    "Códigos válidos para Verifica = NO: " + ", ".join(self.negative_codes())
                )
            if code not in seen_fp:
                seen_fp.add(code)
                normalized_fp.append(code)
        return [], normalized_fp

    def format_catalog_text(self) -> str:
        """Formatea la taxonomía agrupada por categorías A, B, C y D para CLI o ayuda."""
        lines: list[str] = [f"Taxonomía de patologías TESA_NET (v{self.version}):"]
        pos_idx = 1
        neg_idx = 1
        for _cat, items in self.list_by_category().items():
            if not items:
                continue
            lines.append(f"\n{items[0].category_title}")
            for item in items:
                if item.applicable_when == "SI":
                    num = pos_idx
                    pos_idx += 1
                else:
                    num = neg_idx
                    neg_idx += 1
                desc = f" — {item.description}" if item.description else ""
                lines.append(f"  [{num:02d}] {item.code} ({item.label}){desc}")
        return "\n".join(lines)
