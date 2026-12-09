"""Salinan lokal katalog pembicara worker (``voices/catalog.json`` di volume Runpod).

Dipakai untuk menolak ``voice_id`` / tag ``[suara: ...]`` yang tidak dikenal TANPA memicu GPU, dan untuk
memperkirakan gaya yang jatuh ke ``default`` per pembicara. Sumber kebenaran tetap worker: salinan ini
diperbarui oleh ``refresh_voices`` dan disimpan di ``DATA_DIR/voices_catalog.json`` (bertahan saat restart).
Sebelum refresh pertama isinya satu pembicara bawaan dari konfigurasi (DEFAULT_VOICE_NAME, gaya dari
KNOWN_VOICES; voice_id dari DEFAULT_VOICE_ID bila diisi, selain itu namanya).

voice_id dibuat generator di worker (8 huruf acak besar+kecil, mis. ``kPqRzXaB``): kapitalisasi disimpan apa
adanya, pencocokan id dan nama tidak peduli kapitalisasi.

Mode:
- ``bawaan``  : belum pernah refresh; pembicara dari konfigurasi server.
- ``katalog`` : worker punya catalog.json; daftar pembicara dari worker.
- ``lama``    : worker belum punya catalog.json (atau versi lama); hanya satu suara, tag [suara: ...] ditolak.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import script_parser
from .config import Config

logger = logging.getLogger(__name__)

CACHE_FILE = "voices_catalog.json"
SPEAKER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
SPEAKER_NAME_RE = re.compile(r"^[a-z0-9_-]{1,40}$")
STYLE_RE = re.compile(r"^[a-z0-9_-]{1,40}$")
MODES = ("bawaan", "katalog", "lama")


@dataclass(frozen=True)
class Speaker:
    id: str
    name: str
    label: str | None
    styles: tuple[str, ...]
    is_default: bool = False

    def to_public(self) -> dict[str, Any]:
        return {
            "voice_id": self.id,
            "nama": self.name,
            "label": self.label,
            "default": self.is_default,
            "gaya": list(self.styles),
        }

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "label": self.label, "styles": list(self.styles),
                "default": self.is_default}


def _styles(values: Any) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple)):
        return ()
    out: list[str] = []
    for value in values:
        name = str(value or "").strip().lower()
        if STYLE_RE.match(name) and name not in out:
            out.append(name)
    return tuple(out)


def _label(value: Any) -> str | None:
    return value.strip()[:100] if isinstance(value, str) and value.strip() else None


class VoiceCatalogCache:
    def __init__(self, cfg: Config) -> None:
        self.path = cfg.data_dir / CACHE_FILE
        self._seed = Speaker(
            id=cfg.default_voice_id or cfg.default_voice_name,
            name=cfg.default_voice_name,
            label=cfg.default_voice_label,
            styles=tuple(cfg.known_voices),
            is_default=True,
        )
        self.mode = "bawaan"
        self.updated_at: float | None = None
        self.warnings: list[str] = []
        self._speakers: list[Speaker] = [self._seed]
        self._load()

    # ------------------------------------------------------------------ persistensi
    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            mode = data["mode"]
            if mode not in MODES:
                raise ValueError(f"mode {mode!r}")
            speakers = [
                Speaker(str(s["id"]), str(s["name"]), _label(s.get("label")), _styles(s.get("styles")),
                        bool(s.get("default")))
                for s in data["speakers"]
            ]
            if not speakers or sum(s.is_default for s in speakers) != 1:
                raise ValueError("harus ada tepat satu pembicara default")
            if not all(SPEAKER_ID_RE.fullmatch(s.id) and SPEAKER_NAME_RE.fullmatch(s.name) for s in speakers):
                raise ValueError("id/nama pembicara tidak valid")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Salinan katalog suara %s diabaikan (%s); memakai pembicara bawaan.", self.path, exc)
            return
        self.mode = mode
        self._speakers = speakers
        self.updated_at = data.get("updated_at") if isinstance(data.get("updated_at"), (int, float)) else None
        self.warnings = [str(w) for w in data.get("warnings") or []][:50]

    def _save(self) -> None:
        data = {
            "mode": self.mode,
            "updated_at": self.updated_at,
            "speakers": [s.to_json() for s in self._speakers],
            "warnings": self.warnings,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_name(f".{self.path.name}.part")
        partial.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(partial, self.path)

    # ------------------------------------------------------------------ baca
    @property
    def speakers(self) -> list[Speaker]:
        return list(self._speakers)

    @property
    def default(self) -> Speaker:
        return next(s for s in self._speakers if s.is_default)

    def resolve(self, value: Any) -> Speaker | None:
        """id atau nama (teks/angka, tanpa peduli kapitalisasi) -> Speaker; None bila tidak dikenal."""
        key = script_parser.canonical_speaker(value).lower()
        if not key:
            return None
        for speaker in self._speakers:
            if key in (speaker.id.lower(), speaker.name.lower()):
                return speaker
        return None

    def all_styles(self) -> set[str]:
        styles: set[str] = set()
        for speaker in self._speakers:
            styles.update(speaker.styles)
        return styles

    def available(self) -> str:
        return ", ".join(f"{s.id} ({s.name})" for s in self._speakers)

    # ------------------------------------------------------------------ tulis
    def update_from_worker(self, output: dict[str, Any]) -> str | None:
        """Perbarui salinan dari output ``list_voices`` worker. Mengembalikan pesan error katalog (bila ada);
        saat katalog worker error, salinan lama dipertahankan."""
        error = output.get("catalog_error")
        if error:
            return str(error)
        catalog = output.get("catalog")
        if output.get("catalog_mode") == "catalog" and isinstance(catalog, list):
            default_key = script_parser.canonical_speaker(output.get("default_voice_id") or "").lower()
            speakers: list[Speaker] = []
            seen: set[str] = set()
            for entry in catalog:
                if not isinstance(entry, dict):
                    continue
                speaker_id = script_parser.canonical_speaker(entry.get("id") or "")
                name = script_parser.canonical_speaker(entry.get("name") or "").lower()
                if not SPEAKER_ID_RE.fullmatch(speaker_id) or not SPEAKER_NAME_RE.fullmatch(name):
                    continue
                keys = {speaker_id.lower(), name}
                if keys & seen:
                    continue  # worker sudah menolak bentrokan; jaga-jaga agar resolve tetap tidak ambigu
                seen |= keys
                speakers.append(Speaker(speaker_id, name, _label(entry.get("label")), _styles(entry.get("styles")),
                                        speaker_id.lower() == default_key))
            if not speakers:
                return "Worker mengirim katalog suara kosong; salinan lama dipertahankan."
            if sum(s.is_default for s in speakers) != 1:
                first = speakers[0]
                speakers[0] = Speaker(first.id, first.name, first.label, first.styles, True)
                speakers[1:] = [Speaker(s.id, s.name, s.label, s.styles, False) for s in speakers[1:]]
            self.mode = "katalog"
            self._speakers = speakers
            self.warnings = [str(w) for w in output.get("catalog_warnings") or []][:50]
        else:
            # Worker lama / tanpa catalog.json: satu suara di folder datar, identitas dari konfigurasi.
            voices = output.get("voices") if isinstance(output.get("voices"), list) else []
            styles = _styles([v.get("name") for v in voices if isinstance(v, dict)])
            self.mode = "lama"
            self._speakers = [Speaker(self._seed.id, self._seed.name, self._seed.label, styles, True)]
            self.warnings = []
        self.updated_at = time.time()
        try:
            self._save()
        except OSError as exc:
            logger.error("Gagal menyimpan salinan katalog suara %s: %s", self.path, exc)
        return None
