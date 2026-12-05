"""Generación de overlays anotados, informes PDF (ReportLab puro) y tablas XLSX/CSV auditables."""

from tesa_inspect.reporting.overlays import render_inspection_overlay
from tesa_inspect.reporting.pdf_reportlab import generate_pdf_report
from tesa_inspect.reporting.tabular import export_tabular_reports

__all__ = [
    "export_tabular_reports",
    "generate_pdf_report",
    "render_inspection_overlay",
]
