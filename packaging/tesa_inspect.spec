# -*- mode: python ; coding: utf-8 -*-
"""Especificación PyInstaller (--onedir) para ejecutable desktop 100 % offline en Windows."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve().parent

datas = [
    (str(ROOT / "config" / "default_inspection.yaml"), "config"),
    (str(ROOT / "config" / "feedback_taxonomy.yaml"), "config"),
    (str(ROOT / "config" / "standards"), "config/standards"),
]
logo_file = ROOT / "tesa_net_logo.jpeg"
if logo_file.is_file():
    datas.append((str(logo_file), "."))

hiddenimports = (
    collect_submodules("tesa_inspect")
    + ["skimage.filters", "skimage.morphology", "skimage.measure", "onnxruntime.capi._pybind_state"]
)

excludes = [
    "tensorflow",
    "keras",
    "torch",
    "kaggle",
    "matplotlib",
    "IPython",
    "jupyter",
    "notebook",
    "PySide6.QtWebEngine",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.Qt3DCore",
    "PySide6.QtMultimedia",
]

a = Analysis(
    [str(ROOT / "src" / "tesa_inspect" / "ui" / "desktop_qt.py")],
    pathex=[str(ROOT / "src")],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="TESA_NET_Inspect",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="TESA_NET_Inspect",
)
