"""Almacén inmutable por corrida (runs/inspeccion_YYYYMMDD_HHMMSS_<id>/) y empaquetado ZIP limpio."""

from __future__ import annotations

import json
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image
import numpy as np

from tesa_inspect.schemas import InspectionRunManifest


class RunStore:
    """Gestiona una carpeta única e inmutable por corrida para evitar contaminación entre ejecuciones."""

    def __init__(self, root_dir: str | Path = "runs", run_id: str | None = None) -> None:
        self.root_dir = Path(root_dir)
        if run_id is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            short_id = uuid.uuid4().hex[:6]
            run_id = f"inspeccion_{stamp}_{short_id}"
        self.run_id = run_id
        self.run_dir = self.root_dir / self.run_id
        self.overlays_dir = self.run_dir / "overlays"
        self.masks_dir = self.run_dir / "masks"

        self.overlays_dir.mkdir(parents=True, exist_ok=False)
        self.masks_dir.mkdir(parents=True, exist_ok=True)
        self._tracked_files: list[Path] = []

    def register_artifact(self, path: Path) -> Path:
        """Registra un archivo generado en esta corrida para su inclusión en el ZIP."""
        resolved = path.resolve()
        if resolved not in self._tracked_files and resolved.is_file():
            self._tracked_files.append(resolved)
        return resolved

    def save_overlay(self, image_id: str, rgb: np.ndarray) -> Path:
        """Guarda un overlay anotado nombrado exclusivamente por image_id (sin colisiones de stem)."""
        out_path = self.overlays_dir / f"{image_id}_overlay.png"
        Image.fromarray(rgb.astype(np.uint8)).save(out_path, format="PNG")
        return self.register_artifact(out_path)

    def save_mask(self, image_id: str, mask_bool: np.ndarray) -> Path:
        """Guarda la máscara binaria final de fisuras nombrada por image_id."""
        out_path = self.masks_dir / f"{image_id}_mask.png"
        mask_u8 = (mask_bool.astype(np.uint8) * 255)
        Image.fromarray(mask_u8, mode="L").save(out_path, format="PNG")
        return self.register_artifact(out_path)

    def save_probmap(self, image_id: str, prob_map: np.ndarray) -> Path:
        """Guarda el mapa de probabilidad [0, 1] como PNG de 8 bits."""
        out_path = self.masks_dir / f"{image_id}_probmap.png"
        clipped = np.clip(prob_map * 255.0, 0.0, 255.0).astype(np.uint8)
        Image.fromarray(clipped, mode="L").save(out_path, format="PNG")
        return self.register_artifact(out_path)

    def save_manifest(self, manifest: InspectionRunManifest) -> Path:
        """Serializa el manifiesto forense JSON completo."""
        out_path = self.run_dir / "manifest.json"
        payload = manifest.model_dump(mode="json")
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        return self.register_artifact(out_path)

    def create_clean_zip(self) -> Path:
        """Empaqueta exclusivamente los artefactos registrados de la corrida actual."""
        zip_path = self.run_dir / f"paquete_{self.run_id}.zip"
        run_root = self.run_dir.resolve()
        with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for artifact in self._tracked_files:
                if artifact == zip_path.resolve() or not artifact.is_file():
                    continue
                arcname = artifact.relative_to(run_root).as_posix()
                zf.write(artifact, arcname=arcname)
        return zip_path
