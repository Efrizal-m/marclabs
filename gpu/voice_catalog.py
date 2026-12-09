#!/usr/bin/env python3
"""Katalog pembicara (``voices/catalog.json``): generator voice_id, validasi, dan CLI pengelola.

Murni standard library: dipakai worker (``tts_engine.VoiceCatalog``) dan bisa dijalankan langsung di
Windows/Linux tanpa ``pip install``.

voice_id dibuat oleh generator: 8 huruf acak campuran besar dan kecil (mis. ``kPqRzXaB``). Kapitalisasi
disimpan apa adanya untuk ditampilkan, tetapi pencocokan id dan nama tidak peduli kapitalisasi, jadi
``kpqrzxab`` menunjuk pembicara yang sama. Generator menjamin id baru tidak bentrok (tanpa peduli
kapitalisasi) dengan id atau nama yang sudah ada.

Contoh::

    python voice_catalog.py new-id                                   # satu voice_id baru
    python voice_catalog.py add catalog.json --name fandi2 --label Fandi   # tambah pembicara (id dibuat otomatis)
    python voice_catalog.py regen-id catalog.json --name efrizal1    # ganti id pembicara dengan id baru
    python voice_catalog.py check catalog.json --voices-dir voices   # validasi seperti worker

Format file::

    {"default": "kPqRzXaB",
     "voices": [{"id": "kPqRzXaB", "name": "efrizal1", "label": "Efrizal"},
                {"id": "TmWzLcQe", "name": "fandi2", "label": "Fandi", "folder": "fandi2"}]}
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import string
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from script_parser import canonical_speaker

__all__ = [
    "CATALOG_FILENAME",
    "VOICE_ID_LENGTH",
    "SPEAKER_ID_RE",
    "SPEAKER_NAME_RE",
    "FOLDER_RE",
    "CatalogError",
    "CatalogEntry",
    "speaker_key",
    "generate_voice_id",
    "is_generated_voice_id",
    "parse_catalog",
    "add_speaker",
    "regenerate_id",
]

CATALOG_FILENAME = "catalog.json"
VOICE_ID_LENGTH = 8
_ID_ALPHABET = string.ascii_letters
# id yang DITERIMA dari catalog.json (generator membuat format yang lebih sempit, lihat is_generated_voice_id).
# Semua pola dipakai dengan fullmatch (``$`` di re.match masih menerima newline di ujung).
SPEAKER_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
SPEAKER_NAME_RE = re.compile(r"[a-z0-9_-]{1,40}")
FOLDER_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
_GENERATED_RE = re.compile(r"[A-Za-z]{%d}" % VOICE_ID_LENGTH)
AUDIO_EXTS = (".wav", ".flac", ".ogg", ".mp3")  # sama dengan tts_engine.AUDIO_EXTS
MAX_CATALOG_BYTES = 256 * 1024
MAX_SPEAKERS = 200


class CatalogError(ValueError):
    """Isi catalog.json tidak valid secara keseluruhan (pesan berbahasa Indonesia)."""


@dataclass
class CatalogEntry:
    id: str
    name: str
    label: str | None
    folder: str
    is_default: bool = False
    index: int = -1  # posisi di list "voices" (untuk mengubah entri mentahnya)

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {"id": self.id, "name": self.name}
        if self.label:
            data["label"] = self.label
        if self.folder != self.name:
            data["folder"] = self.folder
        return data


def speaker_key(value: Any) -> str:
    """Kunci pencocokan id/nama pembicara: tanpa spasi di tepi, tanpa peduli kapitalisasi."""
    return canonical_speaker(value).lower()


def is_generated_voice_id(value: Any) -> bool:
    """Apakah ``value`` berformat generator: tepat 8 huruf, ada huruf besar DAN huruf kecil."""
    text = value if isinstance(value, str) else ""
    return bool(_GENERATED_RE.fullmatch(text)) and text != text.lower() and text != text.upper()


def generate_voice_id(taken: Iterable[Any] = (), *, rng: Any = None) -> str:
    """voice_id acak baru: 8 huruf campuran besar+kecil, tidak bentrok (tanpa peduli kapitalisasi) dengan
    ``taken`` (id dan nama yang sudah ada). Memakai ``secrets`` kecuali ``rng`` diberikan (untuk tes)."""
    chooser = rng if rng is not None else secrets.SystemRandom()
    used = {speaker_key(item) for item in taken if item is not None}
    for _ in range(10_000):
        candidate = "".join(chooser.choice(_ID_ALPHABET) for _ in range(VOICE_ID_LENGTH))
        if is_generated_voice_id(candidate) and candidate.lower() not in used:
            return candidate
    raise RuntimeError("Gagal membuat voice_id unik.")  # pragma: no cover - praktis mustahil


def _label(value: Any) -> str | None:
    return value.strip()[:100] if isinstance(value, str) and value.strip() else None


def parse_catalog(data: Any) -> tuple[list[CatalogEntry], CatalogEntry, list[str]]:
    """Validasi isi catalog.json (sudah di-``json.loads``) -> (entri valid, entri default, peringatan).

    Entri yang rusak dilewati dengan peringatan. Raise ``CatalogError`` bila struktur salah, tidak ada entri
    valid, atau ``default`` tidak cocok dengan pembicara mana pun.
    """
    if not isinstance(data, dict):
        raise CatalogError("isi file harus objek JSON berisi 'default' dan 'voices'")
    raw_entries = data.get("voices")
    if not isinstance(raw_entries, list) or not raw_entries:
        raise CatalogError("'voices' harus berupa list yang tidak kosong")
    if len(raw_entries) > MAX_SPEAKERS:
        raise CatalogError(f"'voices' maksimal {MAX_SPEAKERS} pembicara")
    entries: list[CatalogEntry] = []
    by_key: dict[str, CatalogEntry] = {}
    warnings: list[str] = []

    def skip(number: int, reason: str) -> None:
        warnings.append(f"Entri #{number} di {CATALOG_FILENAME} dilewati: {reason}.")

    for number, raw in enumerate(raw_entries, start=1):
        if not isinstance(raw, dict):
            skip(number, "harus berupa objek {id, name}")
            continue
        raw_id, raw_name = raw.get("id"), raw.get("name")
        if isinstance(raw_id, bool) or not isinstance(raw_id, (str, int)):
            skip(number, "'id' wajib berupa teks atau angka")
            continue
        speaker_id = canonical_speaker(raw_id)
        if not SPEAKER_ID_RE.fullmatch(speaker_id):
            skip(number, f"'id' {raw_id!r} tidak valid (huruf, angka, '-' atau '_', maks. 64)")
            continue
        written_name = raw_name.strip() if isinstance(raw_name, str) else ""
        name = written_name.lower()  # kunci pencocokan; dicocokkan tanpa peduli kapitalisasi
        if not SPEAKER_NAME_RE.fullmatch(name):
            skip(number, f"'name' {raw_name!r} tidak valid (huruf, angka, '-' atau '_', maks. 40)")
            continue
        folder_value = raw.get("folder")
        # Folder di volume peka kapitalisasi: default-nya nama PERSIS seperti ditulis di catalog.json.
        folder = folder_value.strip() if isinstance(folder_value, str) and folder_value.strip() else written_name
        if not FOLDER_RE.fullmatch(folder):
            skip(number, f"'folder' {folder_value!r} tidak valid (satu nama subfolder, tanpa '/')")
            continue
        clash = sorted({key for key in (speaker_id.lower(), name) if key in by_key})
        if clash:
            skip(number, f"id/nama {', '.join(clash)} sudah dipakai entri sebelumnya (tanpa peduli kapitalisasi)")
            continue
        entry = CatalogEntry(id=speaker_id, name=name, label=_label(raw.get("label")), folder=folder,
                             index=number - 1)
        entries.append(entry)
        by_key[speaker_id.lower()] = entry
        by_key[name] = entry
    if not entries:
        raise CatalogError("tidak ada entri pembicara yang valid (" + "; ".join(warnings) + ")")
    default_value = data.get("default")
    if default_value is None or (isinstance(default_value, str) and not default_value.strip()):
        default = entries[0]
    else:
        if isinstance(default_value, bool) or not isinstance(default_value, (str, int)):
            raise CatalogError("'default' harus berupa id atau nama pembicara")
        found = by_key.get(speaker_key(default_value))
        if found is None:
            raise CatalogError(f"'default' {default_value!r} tidak cocok dengan id/nama pembicara mana pun")
        default = found
    default.is_default = True
    return entries, default, warnings


def _taken_keys(data: dict[str, Any]) -> list[Any]:
    taken: list[Any] = []
    for raw in data.get("voices") or []:
        if isinstance(raw, dict):
            taken.extend(value for value in (raw.get("id"), raw.get("name")) if isinstance(value, (str, int)))
    return taken


def add_speaker(
    data: dict[str, Any] | None,
    name: str,
    *,
    label: str | None = None,
    folder: str | None = None,
    make_default: bool = False,
    rng: Any = None,
) -> tuple[dict[str, Any], str]:
    """Tambah pembicara dengan voice_id baru dari generator. Mengembalikan (isi katalog baru, voice_id)."""
    data = json.loads(json.dumps(data)) if data else {"voices": []}
    if not isinstance(data, dict) or not isinstance(data.get("voices", []), list):
        raise CatalogError("katalog harus objek dengan list 'voices'")
    data.setdefault("voices", [])
    written_name = str(name or "").strip()
    clean_name = written_name.lower()
    if not SPEAKER_NAME_RE.fullmatch(clean_name):
        raise CatalogError(f"nama {name!r} tidak valid (huruf, angka, '-' atau '_', maks. 40)")
    clean_folder = str(folder or "").strip()
    if clean_folder and not FOLDER_RE.fullmatch(clean_folder):
        raise CatalogError(f"folder {folder!r} tidak valid (satu nama subfolder: huruf, angka, '-' atau '_')")
    had_entries = bool(data["voices"])
    if had_entries:
        parse_catalog(data)  # katalog yang sudah rusak jangan ditambah diam-diam
    taken = _taken_keys(data)
    if clean_name in {speaker_key(item) for item in taken}:
        raise CatalogError(f"nama atau id '{clean_name}' sudah ada di katalog")
    new_id = generate_voice_id(taken + [clean_name], rng=rng)
    entry: dict[str, Any] = {"id": new_id, "name": clean_name}
    if label and label.strip():
        entry["label"] = label.strip()[:100]
    # Sama dengan parse_catalog: tanpa --folder, folder = nama persis seperti ditulis (volume peka kapitalisasi).
    clean_folder = clean_folder or written_name
    if not FOLDER_RE.fullmatch(clean_folder):
        raise CatalogError(f"folder {clean_folder!r} tidak valid (satu nama subfolder: huruf, angka, '-' atau '_')")
    if clean_folder != clean_name:
        entry["folder"] = clean_folder
    data["voices"].append(entry)
    # Default hanya diubah bila diminta, atau katalog baru dibuat. Tanpa kunci "default" worker memakai entri
    # pertama, jadi menambah pembicara tidak boleh diam-diam mengganti default.
    if make_default or not had_entries:
        data["default"] = new_id
    entries, _, warnings = parse_catalog(data)
    if not any(e.id == new_id for e in entries):
        raise CatalogError("pembicara baru akan dilewati worker: " + "; ".join(warnings))
    return data, new_id


def regenerate_id(data: dict[str, Any], who: Any, *, rng: Any = None) -> tuple[dict[str, Any], str, str]:
    """Beri pembicara (dicari lewat id atau nama) voice_id baru dari generator; 'default' ikut diperbarui.
    Mengembalikan (isi katalog baru, id lama, id baru)."""
    data = json.loads(json.dumps(data))
    entries, _, _ = parse_catalog(data)
    active_before = [e.index for e in entries]
    key = speaker_key(who)
    # Hanya entri yang memang dipakai worker (entri rusak dilewati worker, jadi tidak boleh "berhasil" diubah).
    match = next((e for e in entries if key in (e.id.lower(), e.name)), None)
    if match is None:
        raise CatalogError(f"pembicara '{canonical_speaker(who)}' tidak ada di katalog (atau entrinya tidak valid)")
    target = data["voices"][match.index]
    old_id = match.id
    new_id = generate_voice_id(_taken_keys(data), rng=rng)
    target["id"] = new_id
    if data.get("default") is not None and speaker_key(data["default"]) == old_id.lower():
        data["default"] = new_id
    after, _, _ = parse_catalog(data)
    # Entri duplikat yang tadinya dilewati bisa "hidup lagi" begitu id lama hilang, lalu id lama menunjuk suara
    # orang lain. Tolak: perbaiki atau hapus entri yang dilewati dulu.
    if [e.index for e in after] != active_before or any(old_id.lower() in (e.id.lower(), e.name) for e in after):
        raise CatalogError(
            f"mengganti id '{old_id}' akan mengaktifkan entri lain yang sekarang dilewati (duplikat id/nama). "
            "Hapus atau perbaiki entri itu dulu (lihat peringatan dari 'check')."
        )
    return data, old_id, new_id


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _read(path: Path, missing_ok: bool = False) -> dict[str, Any] | None:
    if not path.is_file():
        if missing_ok:
            return None
        raise CatalogError(f"file {path} tidak ditemukan")
    raw = path.read_bytes()
    if len(raw) > MAX_CATALOG_BYTES:
        raise CatalogError(f"{path} lebih dari {MAX_CATALOG_BYTES // 1024} KB")
    try:
        return json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise CatalogError(f"{path} bukan JSON valid: {exc}") from exc


def _write(path: Path, data: dict[str, Any]) -> None:
    ordered = {"default": data.get("default"), "voices": data.get("voices", [])}
    ordered.update({k: v for k, v in data.items() if k not in ordered})
    lines = ["{", f'  "default": {json.dumps(ordered["default"], ensure_ascii=False)},', '  "voices": [']
    voices = ordered["voices"]
    for index, entry in enumerate(voices):
        comma = "," if index < len(voices) - 1 else ""
        lines.append(f"    {json.dumps(entry, ensure_ascii=False)}{comma}")
    lines.append("  ]" + ("," if len(ordered) > 2 else ""))
    extras = [k for k in ordered if k not in ("default", "voices")]
    for index, key in enumerate(extras):
        comma = "," if index < len(extras) - 1 else ""
        lines.append(f"  {json.dumps(key)}: {json.dumps(ordered[key], ensure_ascii=False)}{comma}")
    lines.append("}")
    text = "\n".join(lines) + "\n"
    json.loads(text)  # sanity
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.part")
    try:
        partial.write_text(text, encoding="utf-8")
        os.replace(partial, path)
    except OSError:
        partial.unlink(missing_ok=True)
        raise


def _folder_styles(folder: Path) -> tuple[list[str], set[str]]:
    """Gaya audio + stem transkrip di satu folder, dengan aturan yang sama dengan ``tts_engine.VoiceRegistry``
    (ekstensi dan nama file tanpa peduli kapitalisasi; nama gaya harus huruf kecil/angka/-/_)."""
    if not folder.is_dir():
        return [], set()
    files = [p for p in folder.iterdir() if p.is_file()]
    styles = sorted({p.stem.lower() for p in files if p.suffix.lower() in AUDIO_EXTS
                     and SPEAKER_NAME_RE.fullmatch(p.stem.lower())})
    texts = {p.stem.lower() for p in files if p.suffix.lower() == ".txt"}
    return styles, texts


def _describe(data: Any, voices_dir: Path | None) -> int:
    entries, default, warnings = parse_catalog(data)
    for entry in entries:
        marks = ["default"] if entry.is_default else []
        if not is_generated_voice_id(entry.id):
            marks.append("id bukan format generator")
        folder_note = ""
        if voices_dir is not None:
            folder = voices_dir / entry.folder
            styles, texts = _folder_styles(folder)
            if "default" not in styles:
                warnings.append(
                    f"{entry.name}: {folder} belum berisi default (.wav/.flac/.ogg/.mp3); job pembicara ini akan gagal."
                )
            missing_txt = [style for style in styles if style not in texts]
            if missing_txt:
                warnings.append(f"{entry.name}: transkrip .txt belum ada untuk {', '.join(missing_txt)}.")
            folder_note = f"  gaya: {', '.join(styles) or '(kosong)'}"
        label = f" ({entry.label})" if entry.label else ""
        print(f"{entry.id}\t{entry.name}{label}\tfolder={entry.folder}"
              f"{'  [' + ', '.join(marks) + ']' if marks else ''}{folder_note}")
    for message in warnings:
        print(f"! {message}")
    print(f"OK: {len(entries)} pembicara, default {default.id} ({default.name}).")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kelola katalog pembicara voices/catalog.json (voice_id acak).")
    sub = parser.add_subparsers(dest="command", required=True)
    new_id = sub.add_parser("new-id", help="Cetak voice_id baru (8 huruf acak besar+kecil)")
    new_id.add_argument("--catalog", help="catalog.json agar id baru dijamin tidak bentrok")
    new_id.add_argument("-n", "--count", type=int, default=1, help="Jumlah id (default 1)")
    add = sub.add_parser("add", help="Tambah pembicara dengan voice_id baru (file dibuat bila belum ada)")
    add.add_argument("catalog")
    add.add_argument("--name", required=True, help="Nama pembicara = nama subfolder, mis. fandi2")
    add.add_argument("--label", help="Nama tampilan, mis. Fandi")
    add.add_argument("--folder", help="Subfolder bila beda dengan --name")
    add.add_argument("--default", action="store_true", help="Jadikan pembicara default")
    regen = sub.add_parser("regen-id", help="Ganti voice_id seorang pembicara dengan id baru dari generator")
    regen.add_argument("catalog")
    regen.add_argument("--name", required=True, help="Nama atau id pembicara yang diganti id-nya")
    check = sub.add_parser("check", help="Validasi katalog dengan aturan yang sama seperti worker")
    check.add_argument("catalog")
    check.add_argument("--voices-dir", help="Folder voices/ lokal untuk mengecek isi tiap subfolder")
    args = parser.parse_args(argv)
    try:
        if args.command == "new-id":
            taken: list[Any] = []
            if args.catalog:
                existing = _read(Path(args.catalog), missing_ok=True)
                taken = _taken_keys(existing) if isinstance(existing, dict) else []
            for _ in range(max(1, args.count)):
                value = generate_voice_id(taken)
                taken.append(value)
                print(value)
            return 0
        path = Path(args.catalog)
        if args.command == "add":
            data, voice_id = add_speaker(_read(path, missing_ok=True), args.name, label=args.label,
                                         folder=args.folder, make_default=args.default)
            _write(path, data)
            print(f"Ditambahkan: {args.name.strip().lower()} -> voice_id {voice_id} ({path})")
            return _describe(data, None)
        if args.command == "regen-id":
            data, old_id, new_id_value = regenerate_id(_read(path), args.name)
            _write(path, data)
            print(f"voice_id diganti: {old_id} -> {new_id_value} ({path})")
            return _describe(data, None)
        return _describe(_read(path), Path(args.voices_dir) if args.voices_dir else None)
    except CatalogError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"ERROR: {exc.strerror or exc} ({getattr(exc, 'filename', '') or ''})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
