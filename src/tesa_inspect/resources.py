"""Resolución determinista de recursos (config, normas YAML, logo) en desarrollo y PyInstaller --onedir."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml


def get_base_dir() -> Path:
    """Devuelve el directorio raíz de recursos, compatible con PyInstaller (--onedir) y entorno editable."""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent

    # Desarrollo / paquete instalado en editable: subir desde src/tesa_inspect/resources.py
    current = Path(__file__).resolve()
    for parent in (current.parent, current.parent.parent, current.parent.parent.parent):
        if (parent / "config" / "standards").is_dir():
            return parent
    return current.parent.parent.parent


def get_standards_dir() -> Path:
    """Directorio donde residen los perfiles normativos YAML versionados."""
    path = get_base_dir() / "config" / "standards"
    if not path.is_dir():
        raise FileNotFoundError(f"No se encontró el directorio de normas YAML en: {path}")
    return path


def get_default_config_path() -> Path:
    """Ruta al archivo de configuración operativa por defecto."""
    return get_base_dir() / "config" / "default_inspection.yaml"


def get_feedback_taxonomy_path() -> Path:
    """Ruta al archivo YAML de taxonomía de patologías para el módulo de retroalimentación."""
    return get_base_dir() / "config" / "feedback_taxonomy.yaml"


def load_default_config() -> dict[str, Any]:
    """Carga la configuración por defecto desde YAML."""
    cfg_path = get_default_config_path()
    if not cfg_path.is_file():
        return {}
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def get_logo_path() -> Path | None:
    """Devuelve la ruta al logotipo institucional de TESA_NET si existe."""
    candidate = get_base_dir() / "tesa_net_logo.jpeg"
    return candidate if candidate.is_file() else None
