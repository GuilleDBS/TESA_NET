# TESA_NET (`tesa-inspect`)

![Logo de TESA_NET](tesa_net_logo.jpeg)

Sistema modular **100 % offline** para inspección, metrología sub-píxel y evaluación normativa de fisuras en superficies de hormigón estructural, con interfaz de escritorio para Windows (**PySide6 + PyInstaller `--onedir`**), CLI formal (**Typer**) y soporte multi-norma (**ACI 224R-01**, **Eurocódigo 2 EN 1992-1-1:2004 Tabla 7.1N** y **EN 1992-3 Estanqueidad**, incluyendo modo **Dual**).

> **Referencia histórica:** El prototipo académico original [`Tesa_V0.ipynb`](Tesa_V0.ipynb) se conserva intacto en el repositorio como referencia histórica. Toda la evolución operativa reside en el paquete modular `src/tesa_inspect/`, `config/standards/`, `training/`, `packaging/` y `tests/`.

## Integrantes
- Micaela González
- Axel López
- Guillermo Benítez
- Marcio Martínez
- Gustavo Añazco

## Arquitectura del Paquete (`tesa_inspect`)

```text
TESA_NET/
├── Tesa_V0.ipynb                     # Prototipo original (referencia histórica intacta)
├── tesa_net_logo.jpeg
├── pyproject.toml
├── config/
│   ├── default_inspection.yaml
│   └── standards/                    # Tablas normativas declarativas versionadas (YAML)
│       ├── aci_224r_01.yaml          # ACI 224R-01 (Tabla 4.1)
│       ├── ec2_en1992_1_1_2004.yaml  # Eurocódigo 2 EN 1992-1-1:2004 (Tabla 7.1N + XF/XA + Descompresión)
│       └── ec2_en1992_3.yaml         # Eurocódigo 2 Parte 3 EN 1992-3 (Estanqueidad Clases 0–3, h_D/h)
├── src/tesa_inspect/
│   ├── schemas.py                    # Contratos tipados Pydantic v2 (ImageInspectionResult -> list[CrackInstance])
│   ├── io/                           # Ingesta nativa EXIF/SHA-256/QA y RunStore inmutable por corrida
│   ├── calibration/                  # Bastidor ArUco 4 marcadores + Regla 2-puntos + Presupuesto GUM (k=2)
│   ├── vision/                       # onnxruntime (tiling / segmentación) + segmentación clásica multiescala
│   ├── metrology/                    # Multi-fisura, grafo topológico, ancho sub-píxel sin cruces T/X, orientación
│   ├── standards/                    # Registro YAML, regla ISO 14253-1, prioridad unificada (0..3) y ACI 224.1R/EN 1504
│   ├── reporting/                    # PDF ReportLab puro, overlays OpenCV y XLSX/CSV multi-fisura
│   ├── pipeline.py                   # Orquestador determinista de 7 etapas (cero globals)
│   ├── cli.py                        # CLI Typer (`tesa`)
│   └── ui/desktop_qt.py              # Aplicación de escritorio 100 % offline (PySide6, 5 pasos)
├── training/                         # Entrenamiento offline desacoplado (split agrupado, ONNX export, sin tokens)
├── packaging/                        # PyInstaller --onedir (`tesa_inspect.spec` y `build_windows.ps1`)
├── docs/arquitectura_y_esquema.md    # Esquema sistematizado, pros/contras, backlog y plan de pruebas
└── tests/                            # Suite pytest (unitaria, banco metrológico sintético y E2E + ONNX + Qt)
```

## Instalación Rápida (Desarrollo)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[desktop,dev]"
```

## Uso

### 1. Interfaz de escritorio 100 % offline (PySide6)
```powershell
tesa-desktop
# o bien:
tesa desktop
```
Flujo guiado en 5 pasos:
1. **Proyecto y Norma:** selección reactiva de ACI 224R-01, EC2:2004, EN 1992-3 o modo Dual, más carga opcional de Model Bundle ONNX.
2. **Lote y Metadatos:** carga de fotografías o carpetas, tipo de elemento estructural, ubicación y control QA automático.
3. **Calibración Espacial:** detección y rectificación con bastidor ArUco de 4 marcadores (`100×100 mm` o `250×250 mm`), regla interactiva de 2 puntos con zoom, o modo sin escala.
4. **Inspección y Revisión Asistida (*Human-in-the-Loop*):** ejecución en segundo plano, visor sincronizado (Overlay / Original / Probabilidad), tabla multi-fisura (`mm ± U`) y validación del inspector.
5. **Exportación Limpia:** genera una carpeta inmutable `runs/inspeccion_<timestamp>_<id>/` con PDF ReportLab, Excel (3 hojas), CSV, `manifest.json` y ZIP limpio.

### 2. Línea de comandos (CLI)
```powershell
tesa standards
tesa generate-aruco --output bastidor_250mm.png --frame-mm 250 --marker-mm 30
tesa inspect --input ./fotos --output ./runs --standard ec2_en1992_1_1_2004 --secondary-standard aci_224r_01 --ec2-exposure XC3 --aci-exposure humedad_suelo --aruco
```

### 3. Compilar ejecutable Windows 100 % offline (`--onedir`)
```powershell
pip install -e ".[build]"
.\packaging\build_windows.ps1 -Clean
# Salida: dist\TESA_NET_Inspect\TESA_NET_Inspect.exe
```

## Pruebas Automatizadas

```powershell
pytest -v
```

## Validez Metrológica y Alcance Técnico-Legal

- Toda medición física propaga la incertidumbre expandida $U$ ($k=2$, ~95 %) según GUM y aplica la regla de decisión **ISO 14253-1**.
- Si la escala es inferior a **3,0 píxeles sobre el límite normativo objetivo**, el sistema aplica un **bloqueo metrológico duro** (`no_evaluable_subresolucion`) para evitar dictámenes falsamente tranquilizadores.
- Los límites de ACI 224R-01 Tabla 4.1, EN 1992-1-1:2004 Tabla 7.1N y EN 1992-3 corresponden a **criterios de proyecto en Estado Límite de Servicio (ELS)**; su aplicación a estructuras existentes exige validación por un profesional estructural competente.
