# Esquema Sistematizado de `tesa_inspect` (TESA_NET V0.5 + V1.0)

Este documento sintetiza la arquitectura modular implementada en el repositorio, comparándola frente al prototipo histórico [`Tesa_V0.ipynb`](../Tesa_V0.ipynb) (conservado intacto como referencia).

## 1. Flujo Formal en 7 Etapas

1. **Ingesta y QA (`tesa_inspect/io/image_loader.py`)**: transposición EXIF, resolución nativa intacta (sin `thumbnail(640)`), identificador único `IMG-XXX_<sha8>` sin colisiones de `stem`, hash SHA-256 y control de brillo/contraste/nitidez.
2. **Calibración Espacial (`tesa_inspect/calibration/`)**: bastidor rígido de 4 marcadores ArUco con rectificación proyectiva y estimación de ángulo $\theta$, regla interactiva de 2 puntos o modo sin escala (bloqueo normativo duro).
3. **Motor de Visión (`tesa_inspect/vision/`)**: inferencia determinista `onnxruntime` en CPU por ventanas deslizantes (*tiling* solapado) o segmentación nativa, con *fallback* clásico multiescala (*black-hat* multi-kernel + histéresis confinada a ROI) cuando no hay modelo ONNX cargado.
4. **Separación Multi-Fisura (`tesa_inspect/metrology/instances.py`)**: cada componente conexo se analiza de forma independiente (`F-01`, `F-02`, ...).
5. **Metrología Sub-Píxel (`tesa_inspect/metrology/`)**: rellenado acotado de micro-huecos internos (`fill_small_internal_holes`, preservando bucles de fisuras en mapa) previo a esqueletizar, grafo topológico sin atajos diagonales falsos, poda segura de un espolón a la vez, longitud euclidiana real ($\text{sinuosidad} \ge 1{,}00$), estimación de ancho `d_izq + d_der` sobre perfiles normales excluyendo cruces T/X (`p95`, `p98`, `max_sin_cruces`) y tensor de estructura ponderado por coherencia.
6. **Motor Normativo YAML (`config/standards/` + `tesa_inspect/standards/`)**: ACI 224R-01 (Tabla 4.1), Eurocódigo 2 EN 1992-1-1:2004 (Tabla 7.1N, incluyendo descompresión HP y regla `XF/XA`) y EN 1992-3 (Estanqueidad Clases 0–3 con interpolación lineal $h_D/h$), modo Dual simultáneo, regla de decisión ISO 14253-1 con presupuesto GUM ($k=2$) y prioridad unificada (`0..3`).
7. **Revisión Humana y Reporte (`tesa_inspect/reporting/` + `ui/desktop_qt.py`)**: validación *Human-in-the-Loop*, carpeta inmutable `runs/inspeccion_<timestamp>_<id>/`, PDF **ReportLab** puro, XLSX/CSV multi-fisura, `manifest.json` y ZIP limpio.

## 2. Pros y Contras por Eje Arquitectónico

| Eje | `Tesa_V0.ipynb` | `tesa_inspect` (Actual) | Pros | Contras / Compromisos |
|---|---|---|---|---|
| **Contratos y flujo** | Celdas acopladas por `globals()` | Pydantic v2 + 7 etapas puras | Elimina `KeyError: 'severidad'`, 100 % testeable y auditable | Requiere mantener schemas y tests sincronizados |
| **Motor de visión** | CNN `160×160` + Grad-CAM post-sigmoide | `onnxruntime` CPU (*tiling*/segmentación) + clásico multiescala | Ejecutable offline liviano sin TensorFlow ni colapso Grad-CAM | La máxima precisión en obra (V2) exigirá entrenar segmentación semántica nativa en hormigón |
| **Metrología** | `PX_POR_MM` global + `thumbnail(640)` + `2*dist-1` | Escala por foto + nativa + `d_izq+d_der` sin cruces + GUM | Sin sesgo `-1 px` en pares ni `+50 %` en cruces; bloqueo duro `< 3 px/w_lim` | Exige disciplina de captura (bastidor rígido o regla en plano; lente macro para `<= 0,10 mm`) |
| **Normas** | Diccionario ACI ignorado por prioridad | YAML versionados: ACI 224R-01 + EC2:2004 + EN 1992-3 + Dual | Cubre América y Europa, descompresión, `XF/XA` y estanqueidad | El inspector debe registrar elemento estructural, tipo de hormigón y actividad |
| **Interfaz y entrega** | Celda Colab + Matplotlib `PdfPages` | Desktop **PySide6** + **PyInstaller `--onedir`** + CLI Typer + ReportLab | 100 % offline en Windows, sin GTK ni fugas de RAM | Empaquetado firmado recomendado para evitar avisos SmartScreen en equipos corporativos |

## 3. Cosas Cambiadas vs. Pendientes para V2

- **Resuelto en V0.5 + V1.0:** contratos Pydantic, eliminación de `KeyError: 'severidad'`, resolución nativa sin `thumbnail(640)`, grafo topológico y poda segura, ancho sub-píxel sin sesgo de paridad ni cruces, orientación ponderada por coherencia, motor YAML ACI + EC2:2004 + EN 1992-3 + modo Dual, ISO 14253-1 + GUM, prioridad unificada con manejo de incertidumbre ML, carpeta inmutable + ReportLab + XLSX/CSV + ZIP limpio, CLI Typer, Desktop PySide6 y empaquetado PyInstaller `--onedir`.
- **Pendiente para Hito V2.0:** entrenamiento y calibración de modelo de segmentación semántica nativa en hormigón (Özgenel / S2DS / CODEBRIM + negativos de obra), validación física en laboratorio con tarjeta patrón y microscopio de `0,02 mm` (Bland-Altman para calibrar $u_{\text{seg}}$), incorporación de EN 1992-1-1:2023 ($k_{\text{surf}}$) y Código Estructural español (Tabla 27.2), y firma digital + instalador Inno Setup.

## 4. Plan de Pruebas Verificables (`pytest`)

- `tests/unit/test_standards.py`: 5 entornos ACI 224R-01, Tabla 7.1N EC2:2004 (incluyendo `XF/XA` y descompresión HP), interpolación lineal EN 1992-3 ($h_D/h \in \{3, 5, 20, 35, 50\}$), regla ISO 14253-1, prioridad con `P = 49,5 %` (nunca `SIN HALLAZGOS`) y modo Dual.
- `tests/metrology/test_metrology_synthetic.py`: trazos sintéticos `W ∈ {1, 2, 3, 4, 5, 6, 10, 20, 40} px` a `0°/45°/90°`, cruces **T** y **X**, espolones de `1–4 px`, estrellas cortas de 3 brazos, huecos internos de `2–4 px`, orientación sin sesgo `"Vertical"`, y recuperación de escala ArUco tras homografía sintética a `15°` y `30°` (`< 2 %` error).
- `tests/e2e/test_pipeline_e2e.py`: inferencia `onnxruntime` real (clasificador por *tiling* + segmentación nativa) con paridad `< 1e-5`, lote mixto con colisión de `stem` (`foto.jpg` + `foto.png`), multi-fisura, lote vacío `[]`, verificación de PDF/XLSX/CSV/manifest/ZIP y smoke test headless de la UI PySide6.
