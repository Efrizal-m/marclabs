#!/usr/bin/env python3
"""Jaga agar file bersama di gpu/ dan cpu/ tetap identik (stdlib saja, Python 3.10+).

Folder gpu/ dan cpu/ sengaja berdiri sendiri (masing-masing bisa disalin atau di-deploy tanpa folder
lain), jadi beberapa file ada dalam dua salinan. Ubah file bersama di SATU folder, lalu salin:

    python sync_shared.py                            # sama dengan --check
    python sync_shared.py --check                    # bandingkan sha256; exit 1 bila ada yang beda/hilang
    python sync_shared.py --copy-from gpu            # salin gpu/ -> cpu/ (hanya yang berbeda), lalu cek ulang
    python sync_shared.py --copy-from cpu            # salin cpu/ -> gpu/
    python sync_shared.py --copy-from gpu --dry-run  # tampilkan saja file yang akan disalin

Exit code: 0 = semua identik, 1 = ada yang beda/hilang/gagal disalin, 2 = salah pemakaian.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

FOLDERS = ("gpu", "cpu")

# Path relatif terhadap gpu/ dan cpu/. Isinya harus identik byte demi byte di kedua folder.
SHARED_FILES = (
    "script_parser.py",
    "audio_utils.py",
    "lexicon.example.json",
    "examples/naskah_contoh.txt",
    "examples/segments_contoh.json",
    "voices/default.txt",
    "voices/santai.txt",
    "voices/semangat.txt",
    "voices/serius.txt",
    "voices/pelan.txt",
    "tests/test_script_parser.py",
    "tests/test_audio_utils.py",
)

STATUS_SAME = "sama"
STATUS_DIFF = "beda"
STATUS_MISSING = "hilang"


def file_sha256(path: Path) -> str | None:
    """sha256 (hex) isi file, atau None bila file tidak ada."""
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def compare(root: Path) -> list[tuple[str, str, dict[str, str | None]]]:
    """Return ``[(path relatif, status, {folder: sha256 | None})]`` untuk setiap file bersama."""
    rows = []
    for rel in SHARED_FILES:
        hashes = {folder: file_sha256(root / folder / rel) for folder in FOLDERS}
        if any(value is None for value in hashes.values()):
            status = STATUS_MISSING
        elif len(set(hashes.values())) == 1:
            status = STATUS_SAME
        else:
            status = STATUS_DIFF
        rows.append((rel, status, hashes))
    return rows


def check(root: Path) -> int:
    """Cetak status setiap file bersama. Return 0 bila semua identik, 1 bila tidak."""
    rows = compare(root)
    width = max(len(rel) for rel in SHARED_FILES)
    for rel, status, hashes in rows:
        if status == STATUS_SAME:
            detail = f"sha256 {hashes[FOLDERS[0]][:12]}"
        elif status == STATUS_DIFF:
            detail = "  ".join(f"{folder}={hashes[folder][:12]}" for folder in FOLDERS)
        else:
            missing = [f"{folder}/" for folder in FOLDERS if hashes[folder] is None]
            detail = "tidak ada di " + ", ".join(missing)
        print(f"{status.upper():<7} {rel:<{width}}  {detail}")
    counts = {status: sum(1 for _, s, _ in rows if s == status) for status in (STATUS_SAME, STATUS_DIFF, STATUS_MISSING)}
    ok = counts[STATUS_DIFF] == 0 and counts[STATUS_MISSING] == 0
    print(
        f"Ringkasan: {counts[STATUS_SAME]} sama, {counts[STATUS_DIFF]} beda, {counts[STATUS_MISSING]} hilang "
        f"-> {'OK' if ok else 'GAGAL'}"
    )
    if not ok:
        print("Perbaiki dari folder yang isinya benar: python sync_shared.py --copy-from gpu  (atau --copy-from cpu)")
    return 0 if ok else 1


def copy_atomic(src: Path, dst: Path) -> None:
    """Salin isi ``src`` ke ``dst`` lewat file sementara + os.replace (tidak pernah setengah tertulis)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    data = src.read_bytes()
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=dst.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        try:
            shutil.copymode(src, tmp_name)
        except OSError:
            pass  # mis. share \\wsl.localhost dari Windows: izin file tidak penting untuk isi
        os.replace(tmp_name, dst)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def copy_from(root: Path, source: str, *, dry_run: bool = False) -> int:
    """Salin file bersama yang berbeda/hilang dari ``source`` ke folder lainnya. Return exit code."""
    target = FOLDERS[1] if source == FOLDERS[0] else FOLDERS[0]
    changed: list[str] = []
    failed: list[str] = []
    for rel in SHARED_FILES:
        src = root / source / rel
        dst = root / target / rel
        src_hash = file_sha256(src)
        if src_hash is None:
            print(f"HILANG  {source}/{rel} (sumber tidak ada; {target}/{rel} tidak diubah)")
            failed.append(rel)
            continue
        if file_sha256(dst) == src_hash:
            continue
        if not dry_run:
            try:
                copy_atomic(src, dst)
            except OSError as exc:
                print(f"GAGAL   {source}/{rel} -> {target}/{rel}: {exc}")
                failed.append(rel)
                continue
        changed.append(rel)
        print(f"{'AKAN DISALIN' if dry_run else 'DISALIN'}  {source}/{rel} -> {target}/{rel}")
    if not changed:
        print(f"Tidak ada yang perlu disalin: file bersama di {target}/ sudah sama dengan {source}/.")
    else:
        verb = "akan disalin" if dry_run else "disalin"
        print(f"{len(changed)} file {verb} dari {source}/ ke {target}/.")
    if dry_run:
        return 1 if (changed or failed) else 0
    print()
    result = check(root)
    return 1 if failed else result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cek / salin file bersama antara gpu/ dan cpu/ (harus identik byte demi byte).",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Bandingkan sha256 (default); exit 1 bila ada yang beda/hilang")
    mode.add_argument(
        "--copy-from",
        choices=FOLDERS,
        help="Salin file yang berbeda dari folder ini ke folder lainnya, lalu cek ulang",
    )
    parser.add_argument("--dry-run", action="store_true", help="Dengan --copy-from: tampilkan saja, jangan salin")
    parser.add_argument(
        "--root",
        help="Folder proyek yang berisi gpu/ dan cpu/ (default: folder script ini)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.dry_run and not args.copy_from:
        parser.error("--dry-run hanya bisa dipakai bersama --copy-from")
    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parent
    missing_folders = [folder for folder in FOLDERS if not (root / folder).is_dir()]
    if missing_folders:
        print(f"Folder tidak ditemukan di {root}: {', '.join(missing_folders)}", file=sys.stderr)
        return 1
    if args.copy_from:
        return copy_from(root, args.copy_from, dry_run=args.dry_run)
    return check(root)


if __name__ == "__main__":
    sys.exit(main())
