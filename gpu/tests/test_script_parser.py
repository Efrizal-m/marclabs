"""Unit test script_parser (stdlib only): python -m unittest discover -s tests -v"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from script_parser import (  # noqa: E402
    DEFAULT_EMOTIONS,
    ParserConfig,
    ScriptParseError,
    canonical_emotion,
    format_preview,
    load_lexicon_file,
    normalize_text_id,
    number_to_words_id,
    parse_segments,
    parse_tagged_script,
    split_into_chunks,
)

CANONICAL = (
    "[semangat] Pernah kepikiran enggak sih kenapa harga server bisa beda jauh? [jeda 1.2s] "
    "[serius] Di video ini kita bedah hitungannya satu per satu."
)


class NumberWordsTest(unittest.TestCase):
    def test_examples(self):
        cases = {
            0: "nol", 1: "satu", 10: "sepuluh", 11: "sebelas", 12: "dua belas", 19: "sembilan belas",
            20: "dua puluh", 21: "dua puluh satu", 100: "seratus", 101: "seratus satu", 110: "seratus sepuluh",
            111: "seratus sebelas", 200: "dua ratus", 999: "sembilan ratus sembilan puluh sembilan",
            1000: "seribu", 1001: "seribu satu", 1100: "seribu seratus", 2000: "dua ribu",
            11000: "sebelas ribu", 100000: "seratus ribu", 1000000: "satu juta",
            1500000: "satu juta lima ratus ribu", 10**9: "satu miliar", 10**12: "satu triliun",
            1945: "seribu sembilan ratus empat puluh lima", 2024: "dua ribu dua puluh empat",
        }
        for n, words in cases.items():
            with self.subTest(n=n):
                self.assertEqual(number_to_words_id(n), words)

    def test_negative_and_large(self):
        self.assertEqual(number_to_words_id(-5), "minus lima")
        self.assertTrue(number_to_words_id(999999999999999).startswith("sembilan ratus sembilan puluh sembilan triliun"))
        self.assertEqual(number_to_words_id(10**15), "satu nol nol nol nol nol nol nol nol nol nol nol nol nol nol nol")

    def test_type_error(self):
        with self.assertRaises(TypeError):
            number_to_words_id(True)  # type: ignore[arg-type]


class NormalizeTest(unittest.TestCase):
    def check(self, cases):
        for src, expected in cases.items():
            with self.subTest(src=src):
                self.assertEqual(normalize_text_id(src), expected)

    def test_currency(self):
        self.check({
            "Harganya Rp15.000 per bulan": "Harganya lima belas ribu rupiah per bulan",
            "Rp 15.000 saja": "lima belas ribu rupiah saja",
            "Rp. 15.000,- saja": "lima belas ribu rupiah saja",
            "IDR 15.000": "lima belas ribu rupiah",
            "Rp15.000,00": "lima belas ribu rupiah",
            "Rp 1,5 juta": "satu koma lima juta rupiah",
            "Rp2 M": "dua miliar rupiah",
            "Rp 3 T": "tiga triliun rupiah",
            "Rp 500 rb": "lima ratus ribu rupiah",
            "Rp 2 jt": "dua juta rupiah",
            "Rp 50K": "lima puluh ribu rupiah",
            "$5": "lima dolar",
            "US$ 5": "lima dolar",
            "USD 5": "lima dolar",
            "5 USD": "lima dolar",
            "EUR 5": "lima euro",
            "€5": "lima euro",
            "$5M dan $2B": "lima juta dolar dan dua miliar dolar",
        })

    def test_percent_ordinal_time_date(self):
        self.check({
            "Diskon 50%!": "Diskon lima puluh persen!",
            "naik 2,5%": "naik dua koma lima persen",
            "ke-1": "pertama",
            "Ke-1": "Pertama",
            "ke-2": "kedua",
            "ke-21": "kedua puluh satu",
            "ke-100": "keseratus",
            "abad ke-21": "abad kedua puluh satu",
            "pukul 10:30": "pukul sepuluh lewat tiga puluh menit",
            "07:00": "tujuh",
            "pukul 10.30": "pukul sepuluh lewat tiga puluh menit",
            "17/08/1945": "tujuh belas Agustus seribu sembilan ratus empat puluh lima",
        })

    def test_phone_range_thousands_decimal(self):
        self.check({
            "0812-3456-7890": "nol delapan satu dua, tiga empat lima enam, tujuh delapan sembilan nol",
            "+62 812 3456 7890": "plus enam dua, delapan satu dua, tiga empat lima enam, tujuh delapan sembilan nol",
            "10-20 menit": "sepuluh sampai dua puluh menit",
            "2020–2024": "dua ribu dua puluh sampai dua ribu dua puluh empat",
            "1.000.000": "satu juta",
            "1,000,000": "satu juta",
            "Sekitar 1.500 orang": "Sekitar seribu lima ratus orang",
            "3,14": "tiga koma satu empat",
            "2.5": "dua koma lima",
            "0,5 detik": "nol koma lima detik",
            "versi 2.0": "versi dua titik nol",
            "v2.0": "versi dua titik nol",
            "suhu -5 derajat": "suhu minus lima derajat",
            "2x lebih cepat": "dua kali lebih cepat",
            "10K subscriber": "sepuluh ribu subscriber",
            "007": "nol nol tujuh",
            "1.2.3": "satu titik dua titik tiga",
            "Rp10.000-20.000": "sepuluh ribu sampai dua puluh ribu rupiah",
        })

    def test_units(self):
        self.check({
            "16GB": "enam belas gigabait",
            "16 GB": "enam belas gigabait",
            "3,5 GHz": "tiga koma lima gigahertz",
            "100 km/jam": "seratus kilometer per jam",
            "25°C": "dua puluh lima derajat Celsius",
            "2 jt": "dua juta",
            "500 rb": "lima ratus ribu",
        })

    def test_abbreviations_acronyms_symbols(self):
        self.check({
            "yg dgn utk": "yang dengan untuk",
            "buah, sayur, dll. Lalu kita": "buah, sayur, dan lain-lain. Lalu kita",
            "dsb": "dan sebagainya",
            "A vs B": "A versus B",
            "1 s.d. 5": "satu sampai dengan lima",
            "No. 5": "nomor lima",
            "PT BUMN": "pe te be u em en",
            "KTP saya": "ka te pe saya",
            "GPU API AI": "GPU API AI",
            "A & B": "A dan B",
            "2+2=4": "dua plus dua sama dengan empat",
            "~5 menit": "sekitar lima menit",
            "±10%": "kurang lebih sepuluh persen",
        })

    def test_brackets_emoji_punctuation_markdown(self):
        self.check({
            "harga (sekitar 5 dolar) itu": "harga, sekitar lima dolar, itu",
            "(Catatan) awal": "Catatan, awal",
            "Keren \U0001F525\U0001F525 banget!!!": "Keren banget!",
            "Apa?! Serius??": "Apa? Serius?",
            "kata ,lalu": "kata, lalu",
            "Halo,dunia": "Halo, dunia",
            "**tebal** dan *miring*": "tebal dan miring",
            "- poin satu\n- poin dua": "poin satu, poin dua",
            "Kunjungi marclabs.id sekarang.": "Kunjungi marclabs titik id sekarang.",
            "Buka https://www.contoh.com/harga ya": "Buka contoh titik com garis miring harga ya",
            "email halo@marclabs.id": "email halo et marclabs titik id",
            "COVID-19": "COVID sembilan belas",
        })
        for src in ("(awal) teks", "a (b) c", "{x}", "((ganda))"):
            self.assertNotIn("(", normalize_text_id(src))
            self.assertNotIn("{", normalize_text_id(src))

    def test_plain_words_untouched(self):
        text = "menit kemarin bahasa Jakarta Apple COVID sih enggak"
        self.assertEqual(normalize_text_id(text), text)

    def test_lexicon_precedence(self):
        lexicon = {"GPU": "ji pi yu", "RTX 4090": "ar ti eks empat puluh sembilan puluh", "voice over": "vois over"}
        self.assertEqual(
            normalize_text_id("GPU RTX 4090 dan RTX4090 serta gpu", lexicon),
            "ji pi yu ar ti eks empat puluh sembilan puluh dan ar ti eks empat puluh sembilan puluh serta gpu",
        )
        self.assertEqual(normalize_text_id("Voice Over dan voice over", lexicon), "vois over dan vois over")
        self.assertEqual(normalize_text_id("PT kami", {"PT": "pete"}), "pete kami")

    def test_lexicon_uppercase_keys_do_not_touch_indonesian_words(self):
        lexicon = {"API": "e pi ai", "AI": "e ai"}
        self.assertEqual(normalize_text_id("Naik kereta api, semangat berapi-api.", lexicon),
                         "Naik kereta api, semangat berapi-api.")
        self.assertEqual(normalize_text_id("Pakai API dan AI.", lexicon), "Pakai e pi ai dan e ai.")

    def test_no_digits_and_idempotent(self):
        samples = [
            "Harga Rp15.000, diskon 50%, hemat 2x, 16GB, jam 10:30, ke-3, 1.500.000 dan 3,14 serta 0812-3456-7890.",
            "Tahun 2024 dan 1945, RTX4090, v2.0, $5M.",
        ]
        for sample in samples:
            once = normalize_text_id(sample)
            self.assertIsNone(re.search(r"\d", once), once)
            self.assertEqual(normalize_text_id(once), once)


class ReviewRegressionTest(unittest.TestCase):
    """Kasus nyata dari review adversarial (harus tetap benar)."""

    def check(self, cases, lexicon=None):
        for src, expected in cases.items():
            with self.subTest(src=src):
                self.assertEqual(normalize_text_id(src, lexicon), expected)

    def test_currency_and_percent_ranges(self):
        self.check({
            "Harga Rp 5-10 juta.": "Harga lima sampai sepuluh juta rupiah.",
            "Harga Rp 10.000 - Rp 20.000.": "Harga sepuluh ribu sampai dua puluh ribu rupiah.",
            "Harga Rp10.000-Rp20.000.": "Harga sepuluh ribu sampai dua puluh ribu rupiah.",
            "Antara Rp 3 juta – Rp 5 juta.": "Antara tiga juta sampai lima juta rupiah.",
            "$5-10 juta": "lima sampai sepuluh juta dolar",
            "Naik 5%-10%.": "Naik lima sampai sepuluh persen.",
            "Diskon 10 %-20 %.": "Diskon sepuluh sampai dua puluh persen.",
            "Diskon 10% sampai 20%.": "Diskon sepuluh sampai dua puluh persen.",
        })

    def test_slash_per_fraction_and_24_7(self):
        self.check({
            "Langganan Rp 99rb/bln.": "Langganan sembilan puluh sembilan ribu rupiah per bulan.",
            "Harga Rp 50.000/bulan.": "Harga lima puluh ribu rupiah per bulan.",
            "Sewa $0.39/jam.": "Sewa nol koma tiga sembilan dolar per jam.",
            "Layanan 24/7.": "Layanan dua puluh empat jam sehari, tujuh hari seminggu.",
            "Ambil 1/2 bagian.": "Ambil setengah bagian.",
            "Jumlahnya 3/4.": "Jumlahnya tiga perempat.",
            "Dua per tiga: 2/3.": "Dua per tiga: dua per tiga.",
            "Rating 4.5/5.": "Rating empat koma lima dari lima.",
            "Pria/wanita dan/atau anak.": "Pria atau wanita dan atau anak.",
        })

    def test_dates_decimals_and_foreign_money(self):
        self.check({
            "Pada 17/08/1945.": "Pada tujuh belas Agustus seribu sembilan ratus empat puluh lima.",
            "Promo berakhir 31/12/2024.": "Promo berakhir tiga puluh satu Desember dua ribu dua puluh empat.",
            "Tanggal 17-08-1945.": "Tanggal tujuh belas Agustus seribu sembilan ratus empat puluh lima.",
            "Rilis 2025-01-15.": "Rilis lima belas Januari dua ribu dua puluh lima.",
            "Biaya $0.025/jam.": "Biaya nol koma nol dua lima dolar per jam.",
            "Learning rate 0.001.": "Learning rate nol koma nol nol satu.",
            "Harga $1,299 di Amerika.": "Harga seribu dua ratus sembilan puluh sembilan dolar di Amerika.",
            "Harga $1,599.99.": "Harga seribu lima ratus sembilan puluh sembilan koma sembilan sembilan dolar.",
            "USD 1,500": "seribu lima ratus dolar",
        })

    def test_min_max_time_duration_ratio(self):
        self.check({
            "Makasih min.": "Makasih min.",
            "Beli iPhone 15 Pro Max. Harganya mahal.": "Beli iPhone lima belas Pro Max. Harganya mahal.",
            "Min. 5 orang.": "minimal lima orang.",
            "Live jam 19.00-21.00 WIB.": "Live jam sembilan belas sampai dua puluh satu we i be.",
            "Mulai 08.00-17.00 WIB.": "Mulai pukul delapan sampai tujuh belas we i be.",
            "Mulai 19.00 WIB ya.": "Mulai pukul sembilan belas we i be ya.",
            "pukul 13.00 s.d. 15.00": "pukul tiga belas sampai lima belas",
            "Di menit 5:30 kita bahas.": "Di menit lima detik tiga puluh kita bahas.",
            "Video 10:24 menit.": "Video sepuluh menit dua puluh empat detik.",
            "Rasio 16:9.": "Rasio enam belas banding sembilan.",
            "Durasi 1:30:45.": "Durasi satu jam tiga puluh menit empat puluh lima detik.",
        })

    def test_k_m_versions_and_lists(self):
        self.check({
            "Resolusi 4K 60fps.": "Resolusi empat K enam puluh ef pe es.",
            "Video 4K HDR.": "Video empat K HDR.",
            "Sudah 1.2M views.": "Sudah satu koma dua juta views.",
            "Kamera 50MP.": "Kamera lima puluh megapiksel.",
            "Python 3.12 dan versi 2.0.": "Python tiga titik dua belas dan versi dua titik nol.",
            "- poin satu\n- poin dua": "poin satu, poin dua",
            "bayar per detik saat GPU\nbenar-benar bekerja.": "bayar per detik saat GPU benar-benar bekerja.",
        })
        self.assertEqual(normalize_text_id("Python 3.12", {"Python": "paiton"}), "paiton tiga titik dua belas")

    def test_pause_continuation_heuristics(self):
        cases = {
            "Harganya cuma [jeda 1s] 50 ribu!": "Harganya cuma,",
            "Pemenangnya adalah [jeda 1s] RTX 4090!": "Pemenangnya adalah,",
            "Kita pakai [jeda 0.5s] GPU yang murah.": "Kita pakai,",
            "Kita ke [jeda 1s] Jakarta.": "Kita ke,",
            "Kalimat pertama [jeda 0.5s] Kalimat kedua": "Kalimat pertama.",
        }
        for script, first in cases.items():
            with self.subTest(script=script):
                self.assertEqual(parse_tagged_script(script).segments[0].text, first)

    def test_descriptive_pause_tags(self):
        result = parse_tagged_script("Halo. [jeda sebentar] Lagi. [jeda panjang] Akhir. [jeda .5s] X. [jeda 1 menit] Y.")
        self.assertEqual([s.pause_after for s in result.segments], [0.5, 1.5, 0.5, 10.0, 0.0])
        result2 = parse_tagged_script("[emosi semangat] Halo! [santai!] Lagi.")
        self.assertEqual([s.emotion for s in result2.segments], ["semangat", "santai"])

    def test_hard_split_never_inside_number(self):
        long = "Harganya Rp 1.234.567.890.123 dan juga Rp 9.876.543.210.987 " * 3
        chunks = parse_tagged_script(long).segments[0].chunks
        scale_words = ("ribu,", "juta,", "miliar,", "triliun,", "rupiah,", "dan,", "juga,")
        for chunk in chunks:
            self.assertLessEqual(len(chunk.text), 200)
        for chunk in chunks[:-1]:
            self.assertTrue(chunk.text.endswith(scale_words), chunk.text[-40:])


class TaggedScriptTest(unittest.TestCase):
    def test_canonical_example(self):
        result = parse_tagged_script(CANONICAL)
        self.assertEqual(len(result.segments), 2)
        first, second = result.segments
        self.assertEqual((first.emotion, first.text, first.pause_after),
                         ("semangat", "Pernah kepikiran enggak sih kenapa harga server bisa beda jauh?", 1.2))
        self.assertEqual((second.emotion, second.text, second.pause_after),
                         ("serius", "Di video ini kita bedah hitungannya satu per satu.", 0.0))
        self.assertEqual([s.index for s in result.segments], [0, 1])
        self.assertEqual(result.warnings, [])

    def test_pause_variants(self):
        cases = {
            "[jeda 0.5s]": 0.5, "[jeda 2s]": 2.0, "[jeda 1,5 detik]": 1.5, "[jeda 500ms]": 0.5,
            "[jeda: 1s]": 1.0, "[jeda]": 0.5, "[pause 1s]": 1.0, "[hening 2s]": 2.0, "[Jeda 3 Detik]": 3.0,
            "[break 250 ms]": 0.25, "[diam 1]": 1.0,
        }
        for tag, seconds in cases.items():
            with self.subTest(tag=tag):
                result = parse_tagged_script(f"Satu. {tag} Dua.")
                self.assertAlmostEqual(result.segments[0].pause_after, seconds)

    def test_pause_clamped(self):
        result = parse_tagged_script("Satu. [jeda 30s] Dua.", ParserConfig(max_pause=10.0))
        self.assertAlmostEqual(result.segments[0].pause_after, 10.0)
        self.assertTrue(any("melebihi batas" in w for w in result.warnings))

    def test_leading_and_consecutive_pauses(self):
        result = parse_tagged_script("[jeda 1s] [jeda 0.5s] Halo. [jeda 1s][jeda 2s] Lagi.")
        self.assertEqual(result.segments[0].text, "")
        self.assertAlmostEqual(result.segments[0].pause_after, 1.5)
        self.assertEqual(result.segments[1].text, "Halo.")
        self.assertAlmostEqual(result.segments[1].pause_after, 3.0)
        self.assertEqual(result.segments[1].chunks[0].text, "Halo.")
        self.assertEqual(result.segments[0].chunks, [])

    def test_emotion_switch_without_pause_and_closing(self):
        result = parse_tagged_script("[santai] Satu. [serius] Dua. [/serius] Tiga. [semangat] Empat. [/] Lima.")
        self.assertEqual([s.emotion for s in result.segments], ["santai", "serius", "default", "semangat", "default"])
        # Ganti emosi di akhir kalimat tanpa tag jeda -> jeda kalimat otomatis (0,3 s); segmen terakhir 0.
        self.assertEqual([s.pause_after for s in result.segments], [0.3, 0.3, 0.3, 0.3, 0.0])

    def test_explicit_zero_pause_is_respected(self):
        result = parse_tagged_script("[santai] Satu. [jeda 0s] [serius] Dua.")
        self.assertEqual([s.pause_after for s in result.segments], [0.0, 0.0])
        structured = parse_segments([{"text": "Satu.", "pause_after": 0}, {"text": "Dua."}])
        self.assertEqual([s.pause_after for s in structured.segments], [0.0, 0.0])
        implicit = parse_segments([{"text": "Satu."}, {"text": "Dua."}])
        self.assertEqual([s.pause_after for s in implicit.segments], [0.3, 0.0])

    def test_keyed_and_alias_tags(self):
        result = parse_tagged_script("[emosi: santai] A. [gaya: serius] B. [excited] C. [slow] D. [Semangat] E.")
        self.assertEqual([s.emotion for s in result.segments], ["santai", "serius", "semangat", "pelan", "semangat"])

    def test_unknown_tags_removed(self):
        result = parse_tagged_script("Harga [B-roll: grafik harga] naik [musik masuk] terus.")
        self.assertEqual(len(result.segments), 1)
        self.assertEqual(result.segments[0].text, "Harga naik terus.")
        self.assertEqual(len(result.warnings), 2)

    def test_known_emotions_filter(self):
        known = set(DEFAULT_EMOTIONS) | {"marah"}
        result = parse_tagged_script("[santai] A. [laughing] B. [marah] C.", ParserConfig(known_emotions=known))
        self.assertEqual([s.emotion for s in result.segments], ["santai", "marah"])
        self.assertEqual(result.segments[0].text, "A. B.")
        self.assertTrue(any("[laughing]" in w for w in result.warnings))

    def test_any_word_tag_without_known(self):
        result = parse_tagged_script("[marah] Kenapa begini?")
        self.assertEqual(result.segments[0].emotion, "marah")

    def test_paragraph_pause(self):
        script = "[santai] Paragraf satu.\n\nParagraf dua.\nMasih paragraf dua."
        result = parse_tagged_script(script, ParserConfig(paragraph_pause=0.6))
        self.assertEqual(len(result.segments), 2)
        self.assertAlmostEqual(result.segments[0].pause_after, 0.6)
        self.assertEqual(result.segments[1].emotion, "santai")
        result0 = parse_tagged_script(script, ParserConfig(paragraph_pause=0.0))
        self.assertEqual(len(result0.segments), 1)

    def test_no_paragraph_pause_after_explicit_pause_or_at_start(self):
        result = parse_tagged_script("\n\nSatu. [jeda 1s]\n\nDua.\n\n")
        self.assertEqual(result.segments[0].text, "Satu.")
        self.assertAlmostEqual(result.segments[0].pause_after, 1.0)
        self.assertAlmostEqual(result.segments[-1].pause_after, 0.0)

    def test_mid_sentence_punctuation_rule(self):
        result = parse_tagged_script("Di video ini kita bedah [jeda 0.5s] hitungannya satu per satu")
        self.assertEqual(result.segments[0].text, "Di video ini kita bedah,")
        self.assertEqual(result.segments[1].text, "hitungannya satu per satu.")
        result2 = parse_tagged_script("Kalimat pertama [jeda 0.5s] Kalimat kedua")
        self.assertEqual(result2.segments[0].text, "Kalimat pertama.")

    def test_empty_script(self):
        for script in ("", "   ", "[jeda 1s]", "[semangat] [jeda 2s] \U0001F525"):
            with self.subTest(script=script):
                with self.assertRaises(ScriptParseError):
                    parse_tagged_script(script)
        with self.assertRaises(ScriptParseError):
            parse_tagged_script(123)  # type: ignore[arg-type]

    def test_normalize_false_still_safe(self):
        result = parse_tagged_script("(Halo) harga 15.000 {x}", ParserConfig(normalize=False))
        text = result.segments[0].text
        self.assertNotIn("(", text)
        self.assertNotIn("{", text)
        self.assertIn("15.000", text)

    def test_chunks_attached(self):
        long = " ".join(f"Kalimat nomor {i} cukup panjang untuk diuji." for i in range(1, 30))
        result = parse_tagged_script(long, ParserConfig(max_chars_per_chunk=120))
        seg = result.segments[0]
        self.assertGreater(len(seg.chunks), 3)
        self.assertTrue(all(len(c.text) <= 120 for c in seg.chunks))
        self.assertEqual(seg.chunks[-1].pause_after, 0.0)
        self.assertGreater(result.chunk_count, 3)
        self.assertGreater(result.total_chars, 100)


class StructuredSegmentsTest(unittest.TestCase):
    def test_basic_and_aliases(self):
        items = [
            {"text": "Halo semuanya!", "emotion": "semangat", "pause_after": 0.5},
            {"text": "Ini bagian santai.", "emosi": "santai", "jeda": 1},
            {"text": "Bagian serius.", "emotion": "serius", "pause": 0.25},
            {"text": "Penutup.", "jeda_setelah": 0.0},
        ]
        result = parse_segments(items)
        self.assertEqual([s.emotion for s in result.segments], ["semangat", "santai", "serius", "default"])
        self.assertEqual([s.pause_after for s in result.segments], [0.5, 1.0, 0.25, 0.0])

    def test_validation_errors(self):
        bad = [
            ([], "tidak kosong"),
            ("x", "tidak kosong"),
            ([{"text": "a"}, "b"], "#2"),
            ([{"emotion": "santai"}], "#1"),
            ([{"text": 5}], "#1"),
            ([{"text": "a"}, {"text": "b", "pause_after": "1s"}], "#2"),
            ([{"text": "a", "pause_after": -1}], "#1"),
            ([{"text": "a", "emotion": 3}], "#1"),
        ]
        for items, needle in bad:
            with self.subTest(items=items):
                with self.assertRaises(ScriptParseError) as ctx:
                    parse_segments(items)  # type: ignore[arg-type]
                self.assertIn(needle, str(ctx.exception))

    def test_pause_clamp_inline_tags_pure_pause_and_empty(self):
        items = [
            {"text": "Satu [jeda 0.5s] dua.", "emotion": "santai", "pause_after": 99},
            {"text": "", "pause_after": 1.5},
            {"text": "   "},
            {"text": "[serius] Tiga."},
        ]
        result = parse_segments(items, ParserConfig(max_pause=10))
        self.assertEqual([s.emotion for s in result.segments], ["santai", "santai", "serius"])
        self.assertAlmostEqual(result.segments[0].pause_after, 0.5)
        self.assertAlmostEqual(result.segments[1].pause_after, 11.5)
        self.assertTrue(any("melebihi batas" in w for w in result.warnings))
        self.assertTrue(any("#3" in w for w in result.warnings))

    def test_unknown_emotion_falls_back(self):
        result = parse_segments([{"text": "Halo.", "emotion": "marah"}], ParserConfig(known_emotions=set(DEFAULT_EMOTIONS)))
        self.assertEqual(result.segments[0].emotion, "default")
        self.assertTrue(result.warnings)


class ChunkingTest(unittest.TestCase):
    def test_packing(self):
        chunks = split_into_chunks("Satu dua tiga. Empat lima enam! Tujuh delapan?", max_chars=200)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].pause_after, 0.0)

    def test_sentence_boundaries_and_pauses(self):
        text = "Ini kalimat pertama yang cukup panjang. Ini kalimat kedua yang juga panjang. Ketiga."
        chunks = split_into_chunks(text, max_chars=45, sentence_pause=0.3)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(all(c.pause_after in (0.3, 0.0) for c in chunks))
        self.assertEqual(chunks[-1].pause_after, 0.0)

    def test_long_sentence_split_at_commas_then_words(self):
        clause = "kata " * 30
        text = f"Bagian awal, bagian kedua yang agak panjang, {clause.strip()} akhir kalimat."
        chunks = split_into_chunks(text, max_chars=60, sentence_pause=0.3, clause_pause=0.15, hard_split_pause=0.05)
        self.assertTrue(all(len(c.text) <= 60 for c in chunks))
        self.assertTrue(all(c.text and c.text[-1] in ".!?,;:" for c in chunks))
        pauses = {c.pause_after for c in chunks[:-1]}
        self.assertIn(0.15, pauses)
        self.assertIn(0.05, pauses)
        self.assertEqual(chunks[-1].pause_after, 0.0)

    def test_single_long_word(self):
        word = "a" * 80
        chunks = split_into_chunks(f"Pendek. {word}", max_chars=60)
        self.assertTrue(any(word in c.text for c in chunks))

    def test_empty_and_speed(self):
        self.assertEqual(split_into_chunks(""), [])
        self.assertEqual(split_into_chunks("..."), [])
        text = ("Ini kalimat contoh untuk menguji kecepatan pemotongan teks, cukup panjang. " * 40)[:3000]
        start = time.perf_counter()
        chunks = split_into_chunks(text, max_chars=200)
        self.assertLess(time.perf_counter() - start, 0.5)
        self.assertTrue(all(len(c.text) <= 200 for c in chunks))


class LexiconAndPreviewTest(unittest.TestCase):
    def test_load_lexicon(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "tidak-ada.json"
            self.assertEqual(load_lexicon_file(missing), {})
            good = Path(tmp) / "lex.json"
            good.write_text(json.dumps({"GPU": "ji pi yu", " AI ": " e ai "}), encoding="utf-8")
            self.assertEqual(load_lexicon_file(good), {"GPU": "ji pi yu", "AI": "e ai"})
            bad = Path(tmp) / "bad.json"
            bad.write_text("{tidak valid", encoding="utf-8")
            with self.assertRaises(ScriptParseError):
                load_lexicon_file(bad)
            wrong = Path(tmp) / "wrong.json"
            wrong.write_text(json.dumps({"GPU": 1}), encoding="utf-8")
            with self.assertRaises(ScriptParseError):
                load_lexicon_file(wrong)
            listy = Path(tmp) / "list.json"
            listy.write_text("[1, 2]", encoding="utf-8")
            with self.assertRaises(ScriptParseError):
                load_lexicon_file(listy)

    def test_preview_and_dict(self):
        result = parse_tagged_script(CANONICAL)
        preview = format_preview(result)
        self.assertIn("semangat", preview)
        self.assertIn("serius", preview)
        self.assertIn("1.20", preview)
        data = result.to_dict()
        json.dumps(data)
        self.assertEqual(data["segments"][0]["pause_after"], 1.2)

    def test_canonical_emotion(self):
        self.assertEqual(canonical_emotion(" Excited "), "semangat")
        self.assertEqual(canonical_emotion("MARAH"), "marah")
        self.assertEqual(canonical_emotion(None), "")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
