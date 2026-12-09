"""Uji generator voice_id (8 huruf acak besar+kecil) dan CLI voice_catalog.py (stdlib only)."""

from __future__ import annotations

import contextlib
import io
import json
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import voice_catalog as vc  # noqa: E402


class Scripted:
    """rng palsu: mengeluarkan huruf dari daftar kandidat secara berurutan (untuk menguji penolakan bentrok)."""

    def __init__(self, words):
        self.letters = iter("".join(words))

    def choice(self, _alphabet):
        return next(self.letters)


class GeneratorTest(unittest.TestCase):
    def test_format_is_eight_mixed_case_letters(self):
        seen = set()
        for _ in range(2000):
            value = vc.generate_voice_id()
            self.assertRegex(value, r"^[A-Za-z]{8}$")
            self.assertTrue(any(c.isupper() for c in value) and any(c.islower() for c in value), value)
            self.assertTrue(vc.is_generated_voice_id(value))
            seen.add(value.lower())
        self.assertEqual(len(seen), 2000)  # tidak ada duplikat (tanpa peduli kapitalisasi)

    def test_is_generated_voice_id(self):
        for good in ("kPqRzXaB", "Abcdefgh", "aBCDEFGH"):
            self.assertTrue(vc.is_generated_voice_id(good), good)
        for bad in ("abcdefgh", "ABCDEFGH", "kPqRzXa", "kPqRzXaBc", "kPqRz1aB", "12345", "", None, "kPq_zXaB",
                    "kPqRzXaB\n", " kPqRzXaB", 12345678):
            self.assertFalse(vc.is_generated_voice_id(bad), bad)

    def test_avoids_taken_ids_and_names_case_insensitively(self):
        value = vc.generate_voice_id(["kpqrzxab", "Fandi2ab", None],
                                     rng=Scripted(["KpQrZxAb", "abcdefgh", "FaNdIzAb", "TmWzLcQe"]))
        self.assertEqual(value, "FaNdIzAb")  # KpQrZxAb bentrok dengan id lain, abcdefgh bukan campuran
        value = vc.generate_voice_id(["faNDizab"], rng=Scripted(["FaNdIzAb", "TmWzLcQe"]))
        self.assertEqual(value, "TmWzLcQe")  # bentrok dengan nama/id lain tanpa peduli kapitalisasi

    def test_seeded_rng_is_reproducible(self):
        a = vc.generate_voice_id(rng=random.Random(7))
        b = vc.generate_voice_id(rng=random.Random(7))
        self.assertEqual(a, b)


class CatalogFunctionsTest(unittest.TestCase):
    def test_parse_preserves_id_case_and_rejects_case_clashes(self):
        entries, default, warnings = vc.parse_catalog({
            "default": "tmwzlcqe",
            "voices": [
                {"id": "kPqRzXaB", "name": "Efrizal1", "label": "  Efrizal  "},
                {"id": "TmWzLcQe", "name": "fandi2", "folder": "Fandi-2"},
                {"id": "KPQRZXAB", "name": "kembar"},
            ],
        })
        self.assertEqual([(e.id, e.name, e.label, e.folder) for e in entries],
                         [("kPqRzXaB", "efrizal1", "Efrizal", "Efrizal1"), ("TmWzLcQe", "fandi2", None, "Fandi-2")])
        # nama dicocokkan dalam huruf kecil, tetapi folder default = nama persis seperti ditulis (volume peka huruf)
        self.assertEqual(default.id, "TmWzLcQe")
        self.assertEqual(len(warnings), 1)
        self.assertIn("kpqrzxab", warnings[0])

    def test_add_speaker_generates_id_and_sets_default_when_first(self):
        data, first = vc.add_speaker(None, "Efrizal1", label="Efrizal", rng=random.Random(1))
        self.assertTrue(vc.is_generated_voice_id(first))
        # nama disimpan huruf kecil; folder = nama persis seperti ditulis (sama dengan aturan parse_catalog)
        self.assertEqual(data, {"voices": [{"id": first, "name": "efrizal1", "label": "Efrizal", "folder": "Efrizal1"}],
                                "default": first})
        self.assertEqual(vc.parse_catalog(data)[0][0].folder, "Efrizal1")
        data, second = vc.add_speaker(data, "fandi2", folder="rekaman-fandi", rng=random.Random(2))
        self.assertNotEqual(first.lower(), second.lower())
        self.assertEqual(data["default"], first)  # default tidak berubah tanpa make_default
        self.assertEqual(data["voices"][1], {"id": second, "name": "fandi2", "folder": "rekaman-fandi"})
        data, third = vc.add_speaker(data, "baru", make_default=True)
        self.assertEqual(data["default"], third)
        for bad_name in ("fandi2", "FANDI2", first.lower(), "nama spasi", ""):
            with self.subTest(bad_name=bad_name):
                with self.assertRaises(vc.CatalogError):
                    vc.add_speaker(data, bad_name)

    def test_regenerate_id_updates_default(self):
        data = {"default": "12345", "voices": [{"id": "12345", "name": "efrizal1"}, {"id": "TmWzLcQe", "name": "fandi2"}]}
        new_data, old_id, new_id = vc.regenerate_id(data, "EFRIZAL1")
        self.assertEqual(old_id, "12345")
        self.assertTrue(vc.is_generated_voice_id(new_id))
        self.assertEqual(new_data["default"], new_id)
        self.assertEqual(new_data["voices"][0]["id"], new_id)
        self.assertEqual(data["voices"][0]["id"], "12345")  # input tidak diubah
        by_name = {"default": "fandi2", "voices": data["voices"]}
        again, _, other = vc.regenerate_id(by_name, "tmwzlcqe")
        self.assertEqual(again["default"], "fandi2")  # default berupa nama tetap valid
        self.assertEqual(again["voices"][1]["id"], other)
        with self.assertRaises(vc.CatalogError):
            vc.regenerate_id(data, "hantu")


class CatalogEdgeCaseTest(unittest.TestCase):
    """Regresi dari review: perilaku add/regen-id yang tidak boleh mengejutkan."""

    BASE = {"voices": [{"id": "kPqRzXaB", "name": "efrizal1"}, {"id": "TmWzLcQe", "name": "fandi2"}]}

    def test_add_keeps_implicit_default(self):
        data, new_id = vc.add_speaker(self.BASE, "budi")
        self.assertNotIn("default", data)  # worker tetap memakai entri pertama
        self.assertEqual(vc.parse_catalog(data)[1].name, "efrizal1")
        data, _ = vc.add_speaker(self.BASE, "budi", make_default=True)
        self.assertEqual(vc.parse_catalog(data)[1].name, "budi")

    def test_add_and_regen_avoid_collisions(self):
        # Kandidat pertama bentrok dengan id fandi2 (beda kapitalisasi) -> generator mengambil kandidat berikutnya.
        data, new_id = vc.add_speaker(self.BASE, "budi", rng=Scripted(["tMwZlCqE", "BuDiBaRu"]))
        self.assertEqual(new_id, "BuDiBaRu")
        data, old_id, regen = vc.regenerate_id(self.BASE, "efrizal1", rng=Scripted(["TMWZLCQe", "kPqRzXaB", "NeWiDbAr"]))
        # kandidat 1 bentrok dengan id fandi2, kandidat 2 = id lama efrizal1 sendiri (juga dianggap terpakai)
        self.assertEqual((old_id, regen), ("kPqRzXaB", "NeWiDbAr"))

    def test_add_rejects_bad_folder_and_broken_catalog(self):
        for folder in ("../luar", "a/b", "spasi folder"):
            with self.subTest(folder=folder):
                with self.assertRaises(vc.CatalogError):
                    vc.add_speaker(self.BASE, "budi", folder=folder)
        with self.assertRaises(vc.CatalogError):
            vc.add_speaker({"voices": [{"id": "x y", "name": "rusak"}]}, "budi")

    def test_regen_only_targets_entries_the_worker_uses(self):
        data = {"voices": [{"id": "kPqRzXaB", "name": "efrizal1"}, {"name": "tanpaid"}, {"id": "x y", "name": "rusak"}]}
        for who in ("tanpaid", "rusak", "x y"):
            with self.subTest(who=who):
                with self.assertRaises(vc.CatalogError):  # bukan KeyError, dan tidak "berhasil" diam-diam
                    vc.regenerate_id(data, who)

    def test_regen_refuses_to_revive_a_skipped_duplicate(self):
        data = {"default": "AbcdEfgh", "voices": [{"id": "AbcdEfgh", "name": "efrizal1"},
                                                    {"id": "ABCDEFGH", "name": "fandi2"}]}
        self.assertEqual([e.name for e in vc.parse_catalog(data)[0]], ["efrizal1"])  # fandi2 dilewati (duplikat)
        with self.assertRaises(vc.CatalogError) as ctx:
            vc.regenerate_id(data, "efrizal1")
        self.assertIn("dilewati", str(ctx.exception))

    def test_check_uses_worker_file_rules(self):
        folder = Path(tempfile.mkdtemp(prefix="voice-check-"))
        try:
            (folder / "efrizal1").mkdir()
            (folder / "efrizal1" / "Default.WAV").write_bytes(b"RIFF")
            (folder / "efrizal1" / "DEFAULT.TXT").write_text("Halo.", encoding="utf-8")
            (folder / "efrizal1" / "santai.flac").write_bytes(b"fLaC")
            (folder / "efrizal1" / "santai.txt").write_text("Halo.", encoding="utf-8")
            catalog = folder / "catalog.json"
            catalog.write_text(json.dumps({"voices": [{"id": "kPqRzXaB", "name": "efrizal1"}]}), encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = vc.main(["check", str(catalog), "--voices-dir", str(folder)])
            self.assertEqual(code, 0)
            self.assertIn("gaya: default, santai", out.getvalue())
            self.assertNotIn("! ", out.getvalue())  # tidak ada peringatan palsu
        finally:
            shutil.rmtree(folder, ignore_errors=True)


class CliTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="voice-catalog-cli-"))
        self.catalog = self.dir / "catalog.json"

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def run_cli(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = vc.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_new_id(self):
        code, out, _ = self.run_cli("new-id", "-n", "3")
        ids = out.split()
        self.assertEqual(code, 0)
        self.assertEqual(len(ids), 3)
        self.assertTrue(all(vc.is_generated_voice_id(i) for i in ids))

    def test_add_regen_check_flow(self):
        code, out, err = self.run_cli("add", str(self.catalog), "--name", "efrizal1", "--label", "Efrizal")
        self.assertEqual(code, 0, err)
        data = json.loads(self.catalog.read_text(encoding="utf-8"))
        first = data["voices"][0]["id"]
        self.assertEqual(data["default"], first)
        self.assertIn(first, out)
        code, _, err = self.run_cli("add", str(self.catalog), "--name", "fandi2")
        self.assertEqual(code, 0, err)
        code, _, err = self.run_cli("add", str(self.catalog), "--name", "FANDI2")
        self.assertEqual(code, 1)
        self.assertIn("sudah ada", err)
        code, out, err = self.run_cli("regen-id", str(self.catalog), "--name", "efrizal1")
        self.assertEqual(code, 0, err)
        data = json.loads(self.catalog.read_text(encoding="utf-8"))
        self.assertNotEqual(data["voices"][0]["id"], first)
        self.assertEqual(data["default"], data["voices"][0]["id"])
        voices = self.dir / "voices"
        (voices / "efrizal1").mkdir(parents=True)
        (voices / "efrizal1" / "default.wav").write_bytes(b"RIFF")
        code, out, err = self.run_cli("check", str(self.catalog), "--voices-dir", str(voices))
        self.assertEqual(code, 0, err)
        self.assertIn("OK: 2 pembicara", out)
        self.assertIn("! efrizal1: transkrip .txt belum ada untuk default.", out)
        self.assertIn("! fandi2: ", out)
        self.assertIn("belum berisi default", out.split("! fandi2: ", 1)[1])

    def test_check_reports_broken_file_and_legacy_ids(self):
        self.catalog.write_text("{rusak", encoding="utf-8")
        code, _, err = self.run_cli("check", str(self.catalog))
        self.assertEqual(code, 1)
        self.assertIn("bukan JSON", err)
        self.catalog.write_text(json.dumps({"default": "12345", "voices": [{"id": "12345", "name": "efrizal1"}]}),
                                encoding="utf-8")
        code, out, _ = self.run_cli("check", str(self.catalog))
        self.assertEqual(code, 0)
        self.assertIn("id bukan format generator", out)


    def test_os_errors_are_reported_without_traceback_or_part_file(self):
        blocker = self.dir / "bukan-folder"
        blocker.write_text("x", encoding="utf-8")
        target = blocker / "catalog.json"
        code, _, err = self.run_cli("add", str(target), "--name", "efrizal1")
        self.assertEqual(code, 1)
        self.assertIn("ERROR", err)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["bukan-folder"])


if __name__ == "__main__":
    unittest.main()
