"""Parser naskah bertag + normalisasi teks Bahasa Indonesia + chunking untuk TTS (VoxCPM2).

Modul ini murni stdlib (tanpa dependensi pihak ketiga) sehingga dipakai bersama oleh
worker RunPod (``handler.py``) dan client Windows (``client_local.py --preview``).

Dua format input:

1. Naskah mentah bertag (output Claude), contoh::

       [semangat] Pernah kepikiran enggak sih? [jeda 1.2s] [serius] Di video ini ...

   - Tag emosi ``[santai]``, ``[semangat]``, ``[serius]``, ``[pelan]``, ``[default]`` (+ alias),
     bentuk ``[emosi: santai]``, dan tag penutup ``[/santai]`` / ``[/]`` (kembali ke default).
   - Tag jeda ``[jeda 0.5s]``, ``[jeda 2 detik]``, ``[jeda 500ms]``, ``[jeda sebentar]``, ``[jeda]``.
   - Tag pembicara ``[suara: fandi2]`` / ``[suara: kPqRzXaB]`` (nama atau voice_id; alias ``voice``,
     ``voice_id``, ``pembicara``, ``speaker``; wajib memakai ``:`` atau ``=``) mengganti pembicara untuk teks
     sesudahnya; ``[/suara]`` kembali ke pembicara job. Parser hanya mencatat nilainya apa adanya
     (``Segment.speaker``); pencocokan ke katalog suara (tanpa peduli kapitalisasi) dilakukan pemanggil.
     Gaya/emosi tidak berubah saat pembicara berganti.
   - Tag lain (mis. ``[B-roll: ...]``) dibuang dengan peringatan.
   - Baris kosong (pergantian paragraf) = jeda implisit ``paragraph_pause``.
   - Pergantian emosi tanpa tag jeda di akhir kalimat otomatis diberi jeda kalimat.

2. Segmen terstruktur: list ``{"text", "emotion", "pause_after", "speaker"}`` (``speaker`` opsional).

Hasilnya ``ParseResult`` berisi ``Segment`` yang teksnya sudah dinormalisasi dan dipecah
menjadi ``Chunk`` pendek (default <= 200 karakter) agar inferensi VoxCPM2 stabil.
"""

from __future__ import annotations

import json
import logging
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger("tts.script_parser")

__all__ = [
    "DEFAULT_EMOTIONS",
    "EMOTION_ALIASES",
    "ScriptParseError",
    "Chunk",
    "Segment",
    "ParseResult",
    "ParserConfig",
    "canonical_emotion",
    "canonical_speaker",
    "parse_tagged_script",
    "parse_segments",
    "normalize_text_id",
    "number_to_words_id",
    "split_into_chunks",
    "load_lexicon_file",
    "format_preview",
]

# ---------------------------------------------------------------------------
# Konstanta emosi
# ---------------------------------------------------------------------------

DEFAULT_EMOTIONS: tuple[str, ...] = ("default", "santai", "semangat", "serius", "pelan")

EMOTION_ALIASES: dict[str, str] = {
    # default
    "default": "default", "normal": "default", "netral": "default", "biasa": "default",
    "standar": "default", "standard": "default", "neutral": "default",
    # santai
    "santai": "santai", "casual": "santai", "rileks": "santai", "relaks": "santai",
    "chill": "santai", "relax": "santai", "relaxed": "santai",
    # semangat
    "semangat": "semangat", "excited": "semangat", "antusias": "semangat", "energik": "semangat",
    "hype": "semangat", "energetic": "semangat", "ceria": "semangat",
    # serius
    "serius": "serius", "serious": "serius", "tegas": "serius", "formal": "serius",
    # pelan
    "pelan": "pelan", "slow": "pelan", "lambat": "pelan", "perlahan": "pelan",
    "tenang": "pelan", "calm": "pelan",
}

_ELLIPSIS = chr(0x2026)
_TERMINAL_PUNCT = "." + "!?" + _ELLIPSIS
_ANY_END_PUNCT = _TERMINAL_PUNCT + ",;:"


class ScriptParseError(ValueError):
    """Input naskah tidak valid (pesan berbahasa Indonesia)."""


# ---------------------------------------------------------------------------
# Model data
# ---------------------------------------------------------------------------


@dataclass
class Chunk:
    """Potongan teks untuk satu kali inferensi TTS."""

    text: str
    pause_after: float

    def to_dict(self) -> dict:
        return {"text": self.text, "pause_after": round(self.pause_after, 3)}


@dataclass
class Segment:
    """Satu segmen naskah dengan satu emosi/suara referensi."""

    index: int
    emotion: str
    text: str
    raw_text: str
    pause_after: float
    chunks: list[Chunk] = field(default_factory=list)
    # Pembicara dari tag ``[suara: ...]`` (kapitalisasi asli); None = pembicara job.
    speaker: str | None = None

    def to_dict(self) -> dict:
        data = {
            "index": self.index,
            "emotion": self.emotion,
            "text": self.text,
            "raw_text": self.raw_text,
            "pause_after": round(self.pause_after, 3),
            "chunks": [chunk.to_dict() for chunk in self.chunks],
        }
        if self.speaker is not None:
            data["speaker"] = self.speaker
        return data


@dataclass
class ParseResult:
    """Hasil parsing: daftar segmen + peringatan."""

    segments: list[Segment]
    warnings: list[str]

    @property
    def total_chars(self) -> int:
        return sum(len(seg.text) for seg in self.segments)

    @property
    def total_pause(self) -> float:
        total = 0.0
        for seg in self.segments:
            total += seg.pause_after
            total += sum(chunk.pause_after for chunk in seg.chunks)
        return total

    @property
    def chunk_count(self) -> int:
        return sum(len(seg.chunks) for seg in self.segments)

    @property
    def speakers(self) -> list[str]:
        """Pembicara dari tag ``[suara: ...]`` pada segmen yang bersuara (unik, urutan kemunculan)."""
        seen: list[str] = []
        for seg in self.segments:
            if seg.text and seg.speaker is not None and seg.speaker not in seen:
                seen.append(seg.speaker)
        return seen

    def to_dict(self) -> dict:
        data = {
            "segments": [seg.to_dict() for seg in self.segments],
            "warnings": list(self.warnings),
            "total_chars": self.total_chars,
            "total_pause": round(self.total_pause, 3),
            "chunk_count": self.chunk_count,
        }
        speakers = self.speakers
        if speakers:
            data["speakers"] = speakers
        return data


@dataclass
class ParserConfig:
    """Konfigurasi parser (nilai default = rekomendasi untuk VoxCPM2)."""

    default_emotion: str = "default"
    known_emotions: set[str] | None = None
    normalize: bool = True
    lexicon: dict[str, str] | None = None
    max_chars_per_chunk: int = 200
    sentence_pause: float = 0.30
    clause_pause: float = 0.15
    hard_split_pause: float = 0.05
    paragraph_pause: float = 0.60
    default_pause: float = 0.50
    max_pause: float = 10.0


# ---------------------------------------------------------------------------
# Angka -> kata (Bahasa Indonesia)
# ---------------------------------------------------------------------------

_DIGIT_WORDS = ("nol", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan")
_BASE_WORDS = _DIGIT_WORDS + ("sepuluh", "sebelas")
_SCALES = ((10**12, "triliun"), (10**9, "miliar"), (10**6, "juta"), (10**3, "ribu"))
_MAX_SPOKEN_INT = 10**15
_MONTHS = (
    "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
)


def _below_thousand(n: int) -> str:
    """1..999 -> kata (0 -> string kosong)."""
    if n <= 0:
        return ""
    if n < 12:
        return _BASE_WORDS[n]
    if n < 20:
        return f"{_BASE_WORDS[n - 10]} belas"
    if n < 100:
        tens, rest = divmod(n, 10)
        words = f"{_BASE_WORDS[tens]} puluh"
        return f"{words} {_below_thousand(rest)}" if rest else words
    hundreds, rest = divmod(n, 100)
    words = "seratus" if hundreds == 1 else f"{_BASE_WORDS[hundreds]} ratus"
    return f"{words} {_below_thousand(rest)}" if rest else words


def _digits_to_words(digits: str) -> str:
    """'0812' -> 'nol delapan satu dua' (dibaca per digit)."""
    return " ".join(_DIGIT_WORDS[int(ch)] for ch in digits if ch.isdigit())


def number_to_words_id(n: int) -> str:
    """Bilangan bulat -> kata Bahasa Indonesia (mis. 1945 -> 'seribu sembilan ratus empat puluh lima').

    Negatif -> 'minus ...'. Nilai >= 10**15 dibaca per digit.
    """
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("number_to_words_id hanya menerima bilangan bulat (int).")
    if n < 0:
        return f"minus {number_to_words_id(-n)}"
    if n == 0:
        return "nol"
    if n >= _MAX_SPOKEN_INT:
        return _digits_to_words(str(n))
    parts: list[str] = []
    rest = n
    for value, word in _SCALES:
        count, rest = divmod(rest, value)
        if count:
            parts.append("seribu" if (word == "ribu" and count == 1) else f"{_below_thousand(count)} {word}")
    if rest:
        parts.append(_below_thousand(rest))
    return " ".join(parts)


def _ordinal_id(n: int) -> str:
    """Bilangan tingkat: 1 -> 'pertama', 2 -> 'kedua', 21 -> 'kedua puluh satu'."""
    if n == 1:
        return "pertama"
    return "ke" + number_to_words_id(n)


def _int_token_words(digits: str) -> str:
    """String digit -> kata; diawali nol (panjang > 1) atau terlalu besar -> per digit."""
    if len(digits) > 1 and digits.startswith("0"):
        return _digits_to_words(digits)
    value = int(digits)
    if value >= _MAX_SPOKEN_INT:
        return _digits_to_words(digits)
    return number_to_words_id(value)


def _with_fraction(int_part: str, frac: str, drop_zero_fraction: bool = False) -> str:
    words = _int_token_words(int_part or "0")
    if frac and not (drop_zero_fraction and set(frac) <= {"0"}):
        words += " koma " + _digits_to_words(frac)
    return words


# Kelompok ribuan tidak pernah diawali angka 0 ("0.025" adalah desimal, bukan ribuan).
_TOKEN_ID_THOUSANDS = re.compile(r"[1-9]\d{0,2}(?:\.\d{3})+(?:,\d+)?")
_TOKEN_EN_THOUSANDS = re.compile(r"[1-9]\d{0,2}(?:,\d{3}){2,}(?:\.\d+)?")
_TOKEN_US_THOUSANDS = re.compile(r"[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?")
_TOKEN_DECIMAL = re.compile(r"\d+[.,]\d+")
_TOKEN_DOTTED = re.compile(r"\d+(?:\.\d+){2,}")


def _number_token_to_words(token: str, drop_zero_fraction: bool = False) -> str:
    """Token angka (format Indonesia/Inggris) -> kata.

    '1.500.000' -> juta; '15.000,50' -> '... koma lima nol'; '1,000,000' -> satu juta;
    '3,14' / '2.5' / '0.025' -> desimal ('koma'); '1.2.3' -> 'satu titik dua titik tiga'.
    """
    if token.isdigit():
        return _int_token_words(token)
    if _TOKEN_ID_THOUSANDS.fullmatch(token):
        int_part, _, frac = token.partition(",")
        return _with_fraction(int_part.replace(".", ""), frac, drop_zero_fraction)
    if _TOKEN_EN_THOUSANDS.fullmatch(token):
        int_part, _, frac = token.partition(".")
        return _with_fraction(int_part.replace(",", ""), frac, drop_zero_fraction)
    if _TOKEN_DECIMAL.fullmatch(token):
        int_part, frac = re.split(r"[.,]", token, maxsplit=1)
        return _with_fraction(int_part, frac, drop_zero_fraction)
    if _TOKEN_DOTTED.fullmatch(token):
        return " titik ".join(_int_token_words(part) for part in token.split("."))
    # Pola lain (mis. '1,2,3'): baca tiap kelompok angka, pemisah jadi koma/titik.
    out = re.sub(r"\d+", lambda m: _int_token_words(m.group(0)), token)
    out = out.replace(",", ", ").replace(".", " titik ")
    return re.sub(r"\s+", " ", out).strip()


def _us_amount_words(token: str) -> str:
    """Nominal mata uang asing: '1,299' / '1,599.99' memakai format AS (koma = ribuan)."""
    if _TOKEN_US_THOUSANDS.fullmatch(token):
        int_part, _, frac = token.partition(".")
        return _with_fraction(int_part.replace(",", ""), frac, drop_zero_fraction=True)
    return _number_token_to_words(token, drop_zero_fraction=True)


# ---------------------------------------------------------------------------
# Normalisasi teks Bahasa Indonesia
# ---------------------------------------------------------------------------

_PRE_NFKC_MAP = {
    "km²": " kilometer persegi", "m²": " meter persegi", "cm²": " sentimeter persegi",
    "²": " kuadrat", "³": " pangkat tiga", "½": " setengah", "¼": " seperempat", "¾": " tiga perempat",
    "℃": "°C", "℉": "°F", "№": "No.",
}
# Karakter khusus ditulis dengan chr() agar tidak ada karakter tak terlihat di source.
_CHAR_MAP = {
    chr(0x2018): "'", chr(0x2019): "'", chr(0x201A): "'", chr(0x201B): "'", chr(0x2032): "'",
    chr(0x201C): '"', chr(0x201D): '"', chr(0x201E): '"', chr(0x201F): '"', chr(0x2033): '"',
    chr(0x00AB): '"', chr(0x00BB): '"',
    chr(0x2026): "...", chr(0x2212): "-", chr(0x2010): "-", chr(0x2011): "-",
    chr(0x00D7): "x", chr(0x2044): "/", chr(0x2215): "/",
    chr(0x00A0): " ", chr(0x2007): " ", chr(0x2009): " ", chr(0x200A): " ", chr(0x202F): " ", chr(0x3000): " ",
    chr(0x200B): "", chr(0x200C): "", chr(0x200D): "", chr(0xFEFF): "", chr(0x2060): "",
    chr(0xFF08): "(", chr(0xFF09): ")",
}
_EN_DASH = chr(0x2013)
_EM_DASHES = chr(0x2014) + chr(0x2015)
_EURO = chr(0x20AC)

_LETTER_NAMES = {
    "A": "a", "B": "be", "C": "ce", "D": "de", "E": "e", "F": "ef", "G": "ge", "H": "ha", "I": "i",
    "J": "je", "K": "ka", "L": "el", "M": "em", "N": "en", "O": "o", "P": "pe", "Q": "ki", "R": "er",
    "S": "es", "T": "te", "U": "u", "V": "ve", "W": "we", "X": "eks", "Y": "ye", "Z": "zet",
}
_SPELLED_ACRONYMS = (
    "PT", "CV", "RI", "DKI", "DPR", "MPR", "KPK", "BUMN", "UMKM", "KTP", "NIK", "STNK",
    "BPJS", "PPN", "NPWP", "ATM", "HP", "WIB", "WITA", "WIT",
)

_ABBREVIATIONS = {
    "yg": "yang", "dgn": "dengan", "utk": "untuk", "tdk": "tidak", "sdh": "sudah", "blm": "belum",
    "krn": "karena", "dlm": "dalam", "dll": "dan lain-lain", "dsb": "dan sebagainya",
    "dst": "dan seterusnya", "tsb": "tersebut", "spt": "seperti", "sbg": "sebagai", "kpd": "kepada",
    "thd": "terhadap", "jg": "juga", "bbrp": "beberapa", "skrg": "sekarang", "tgl": "tanggal",
    "thn": "tahun", "bln": "bulan", "hlm": "halaman", "dkk": "dan kawan-kawan",
}

_UNITS = {
    "km/jam": "kilometer per jam", "km/h": "kilometer per jam", "m/s": "meter per detik",
    "gbps": "gigabit per detik", "mbps": "megabit per detik", "kbps": "kilobit per detik",
    "gb": "gigabait", "mb": "megabait", "tb": "terabait", "kb": "kilobait",
    "ghz": "gigahertz", "mhz": "megahertz", "khz": "kilohertz", "hz": "hertz",
    "kwh": "kilowatt jam", "kw": "kilowatt", "mah": "miliampere jam", "mp": "megapiksel",
    "km": "kilometer", "kg": "kilogram", "cm": "sentimeter", "mm": "milimeter", "ml": "mililiter",
    "ms": "milidetik", "°c": "derajat Celsius", "°f": "derajat Fahrenheit",
    "jt": "juta", "rb": "ribu", "fps": "ef pe es",
}

# Kata satuan/waktu setelah '/' yang dibaca "per" (Rp 99rb/bulan -> ... per bulan).
_PER_UNITS = (
    "jam", "hari", "bulan", "tahun", "minggu", "pekan", "detik", "menit", "malam", "orang", "unit",
    "pcs", "buah", "porsi", "kg", "gram", "liter", "token", "kata", "karakter", "video", "episode",
    "akun", "user", "pengguna", "kali", "lembar", "halaman", "kamar", "paket", "gb", "tb", "mb",
    "gigabait", "terabait", "megabait", "kilometer", "km",
)

# --- regex (dikompilasi sekali) ---
_RE_NUM = r"(?:[1-9]\d{0,2}(?:\.\d{3})+(?:,\d+)?|[1-9]\d{0,2}(?:,\d{3}){2,}(?:\.\d+)?|\d+(?:[.,]\d+)?)"
_RE_NUM_US = r"(?:[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?|[1-9]\d{0,2}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?)"
_RANGE_SEP = r"[ \t]*(?:-|sampai(?:[ \t]+dengan)?|hingga)[ \t]*"

_MD_BOLD_RE = re.compile(r"(\*\*|__)(.+?)\1", re.S)
_MD_EMPH_RE = re.compile(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])", re.S)
_MD_HEADING_RE = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]*", re.M)
_MD_QUOTE_RE = re.compile(r"^[ \t]{0,3}>[ \t]?", re.M)
_MD_BULLET_RE = re.compile(r"^[ \t]*[-*•●▪◦][ \t]+", re.M)
_MD_NUMBERED_RE = re.compile(r"^[ \t]*(\d{1,3})[.)][ \t]+", re.M)

_EMAIL_RE = re.compile(r"(?<![\w.+-])([\w.+-]+)@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)")
_URL_RE = re.compile(r"(?i)(?<![\w@])(?:https?://|www\.)[^\s<>\"']+")
_DOMAIN_RE = re.compile(
    r"(?i)(?<![\w@.])[a-z0-9][a-z0-9-]*(?:\.[a-z0-9-]+)*"
    r"\.(?:com|net|org|id|io|ai|app|dev|co|tv|me|info|biz|xyz|site|online|store|tech|blog|my)"
    r"(?![\w-])(?:/[^\s]*)?"
)

_SD_RE = re.compile(r"(?i)(?<![\w.])s\.\s?d\.?(?![\w])|(?<![\w])s/d(?![\w])")
_AN_RE = re.compile(r"(?i)(?<![\w.])a\.\s?n\.(?![\w])")
_U_SLASH_RE = re.compile(r"(?i)(?<![\w])u/(?=\s|\w)")
_NOMOR_RE = re.compile(r"(?<![\w])(?:No|NO|no)\.\s?(?=\d)")
_TITLE_RE = re.compile(r"(?<![\w])(Prof|Bpk|Sdr)\.(?=\s|$)")
_TITLES = {"prof": "Profesor", "bpk": "Bapak", "sdr": "Saudara"}
_MINMAX_RE = re.compile(r"(?<![\w])(Min|min|Maks|maks|Max|max)\.[ \t]?(?=\d)")
_MINMAX = {"min": "minimal", "maks": "maksimal", "max": "maksimal"}
_ABBR_RE = re.compile(
    r"(?i)(?<![\w.])(" + "|".join(sorted(map(re.escape, _ABBREVIATIONS), key=len, reverse=True)) + r")(\.)?(?![\w])"
)
_VS_RE = re.compile(r"(?<![\w])(?:vs|Vs|VS)\.?(?=\s)")
_ACRONYM_RE = re.compile(r"(?<![\w])(" + "|".join(sorted(_SPELLED_ACRONYMS, key=len, reverse=True)) + r")(?![\w])")

_PHONE_RE = re.compile(r"(?<![\w+.,])(?:\+62[ \t-]?|0)\d{2,4}(?:[ \t-]?\d{2,5}){1,4}(?![\w])")
_DATE_RE = re.compile(r"(?<![\d/.-])(\d{1,2})[/-](\d{1,2})[/-](\d{4})(?!\d|[/.-]\d)")
_ISO_DATE_RE = re.compile(r"(?<![\d/.-])(\d{4})-(\d{1,2})-(\d{1,2})(?!\d|[/.-]\d)")
_HMS_RE = re.compile(r"(?<![\d:.,])(\d{1,2}):([0-5]\d):([0-5]\d)(?![\d:])")
_DURATION_CTX_RE = re.compile(r"(?i)(?<![\w])(menit|durasi|timestamp)([ \t]+(?:ke[ \t]+)?)(\d{1,3}):([0-5]\d)(?![\d:])")
_DURATION_SUFFIX_RE = re.compile(r"(?<![\d:.,])(\d{1,3}):([0-5]\d)[ \t]+(?:menit|mnt)(?![\w])")
_TIME_RANGE_RE = re.compile(
    r"(?i)(?<![\w.,])(?:(pukul|jam)[ \t]+)?([01]?\d|2[0-4])([.:])([0-5]\d)" + _RANGE_SEP
    + r"(?:(?:pukul|jam)[ \t]+)?([01]?\d|2[0-4])([.:])([0-5]\d)(?!\d|[.,]\d)"
)
_TIME_TZ_RE = re.compile(
    r"(?<![\w.,:])(?:((?i:pukul|jam))[ \t]+)?([01]?\d|2[0-4])[.:]([0-5]\d)(?=[ \t]*(?:WIB|WITA|WIT)(?![\w]))"
)
_TIME_CTX_RE = re.compile(r"(?i)(?<![\w])(pukul|jam)\s+([01]?\d|2[0-4])[.:]([0-5]\d)(?!\d)")
_TIME_RE = re.compile(r"(?<![\d:.,])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])")
_RATIO_RE = re.compile(r"(?<![\d:.,])(\d{1,3}):(\d{1,3})(?![\d:])")
_TWENTY_FOUR_SEVEN_RE = re.compile(r"(?<![\d/])24[ \t]*/[ \t]*7(?![\d/])")

_RP_PREFIX = r"(?<![\w])(?i:rp\.?|idr)[ \t]?"
_RP_SCALE_OPT = r"(?:[ \t]?((?i:ribu|rb|juta|jt|miliar|milyar|triliun)|M|T|K|k)(?![\w]))?"
_RP_RANGE_RE = re.compile(
    _RP_PREFIX + "(" + _RE_NUM + r")(?:,-)?" + _RP_SCALE_OPT + _RANGE_SEP
    + r"(?:(?i:rp\.?|idr)[ \t]?)?(" + _RE_NUM + r")(?:,-)?" + _RP_SCALE_OPT
)
_RP_RE = re.compile(_RP_PREFIX + "(" + _RE_NUM + r")(?:,-)?" + _RP_SCALE_OPT)
_USD_PREFIX = r"(?:(?<![A-Za-z])(?:US\$|USD)[ \t]?|\$[ \t]?)"
_USD_SCALE_OPT = r"(?:[ \t]?((?i:ribu|juta|miliar|triliun|million|billion)|K|k|M|B|bn)(?![\w]))?"
_USD_RANGE_RE = re.compile(
    _USD_PREFIX + "(" + _RE_NUM_US + ")" + _USD_SCALE_OPT + _RANGE_SEP
    + "(?:" + _USD_PREFIX + ")?(" + _RE_NUM_US + ")" + _USD_SCALE_OPT
)
_USD_PREFIX_RE = re.compile(_USD_PREFIX + "(" + _RE_NUM_US + ")" + _USD_SCALE_OPT)
_USD_SUFFIX_RE = re.compile(r"(?<![\w.,])(" + _RE_NUM_US + r")[ \t]?(?:USD|usd)(?![\w])")
_EUR_RE = re.compile(
    "(?:" + _EURO + r"[ \t]?|(?<![A-Za-z])EUR[ \t]?)(" + _RE_NUM_US + r")"
    r"|(?<![\w.,])(" + _RE_NUM_US + r")[ \t]?(?:" + _EURO + r"|EUR(?![\w]))"
)
_PERCENT_RANGE_RE = re.compile(r"(?<![\w.,%])(" + _RE_NUM + r")[ \t]?%?" + _RANGE_SEP + "(" + _RE_NUM + r")[ \t]?%")
_PERCENT_RE = re.compile(r"(?<![\w.,%])(-?)(" + _RE_NUM + r")[ \t]?%")
_RANGE_RE = re.compile(r"(?<![\d.,])(\d+(?:[.,]\d+)*)[ \t]?-[ \t]?(\d+(?:[.,]\d+)*)(?![\w-]|[.,]\d)")
_FRACTION_RE = re.compile(r"(?<![\w/.,])(\d{1,3}(?:[.,]\d+)?)[ \t]?/[ \t]?(\d{1,3})(?![\d/]|[.,]\d)")
_SPECIAL_FRACTIONS = {("1", "2"): "setengah", ("1", "4"): "seperempat", ("3", "4"): "tiga perempat"}
_VERSION_RE = re.compile(
    r"(?i)(?<![\w])(versi|ver\.?|v|python|node(?:js)?|android|ios|windows|macos|ubuntu|php|java|laravel"
    r"|cuda|pytorch|torch|chrome|firefox)[ \t]?(\d+(?:\.\d+)+)(?![\w]|\.\d)"
)
_ORDINAL_RE = re.compile(r"(?<![\w])([Kk])e-(\d{1,6})(?!\d)")
_DIMENSION_RE = re.compile(r"(?<![\w.,])(\d+)[ \t]?[xX][ \t]?(\d+)(?![\w])")
_MULT_RE = re.compile(r"(?<![\w.,])(\d+(?:[.,]\d+)?)[ \t]?[xX](?![\w])")
_COUNT_SCALE_RE = re.compile(
    r"(?i)(?<![\w.,-])(" + _RE_NUM + r")[ \t]?([kmb])(?=[ \t]+(?:views?|subscribers?|subs|followers?|pengikut"
    r"|penonton|tayangan|likes?|downloads?|unduhan|pengguna|users?|pelanggan)(?![\w]))"
)
_COUNT_SCALES = {"k": "ribu", "m": "juta", "b": "miliar"}
_RESOLUTION_RE = re.compile(r"(?<![\w.,-])([1-9]\d?)[ \t]?K(?![\w])")
_K_RE = re.compile(r"(?<![\w.,-])(\d+(?:[.,]\d+)?)[ \t]?[kK](?![\w])")
_UNIT_RE = re.compile(
    r"(?i)(?<![\w.,])(\d+(?:[.,]\d+)?)[ \t]?("
    + "|".join(sorted(map(re.escape, _UNITS), key=len, reverse=True))
    + r")(?![\w])"
)
_WATT_RE = re.compile(r"(?<![\w.,])(\d+(?:[.,]\d+)?)[ \t]?W(?![\w])")
_LETTER_DIGIT_RE = re.compile(r"(?<=[A-Za-z])-?(?=\d)")
_DIGIT_LETTER_RE = re.compile(r"(?<=\d)(?=[A-Za-z])")
_NEGATIVE_RE = re.compile(r"(?<![\w.,])-(?=\d)")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_SLASH_PER_RE = re.compile(
    r"(?i)(?<=\w)[ \t]*/[ \t]*(?=(?:" + "|".join(_PER_UNITS) + r")(?![\w]))"
)

_USD_SCALES = {"k": "ribu", "ribu": "ribu", "m": "juta", "juta": "juta", "million": "juta",
               "b": "miliar", "bn": "miliar", "billion": "miliar", "miliar": "miliar", "triliun": "triliun"}
_RP_SCALES = {"k": "ribu", "ribu": "ribu", "rb": "ribu", "juta": "juta", "jt": "juta",
              "m": "miliar", "miliar": "miliar", "milyar": "miliar", "t": "triliun", "triliun": "triliun"}


def _lexicon_key_pattern(key: str) -> str:
    """Spasi di kunci leksikon cocok dengan 0+ spasi ('RTX 4090' juga cocok 'RTX4090')."""
    return r"\s*".join(re.escape(part) for part in key.split())


def _apply_lexicon(text: str, lexicon: dict[str, str] | None) -> str:
    """Ganti kata sesuai leksikon (whole-word, kunci terpanjang lebih dulu).

    Kunci yang mengandung huruf besar (mis. "API", "GPU", "YouTube") dicocokkan PERSIS
    (case-sensitive) agar tidak mengubah kata Indonesia biasa seperti "kereta api".
    Kunci huruf kecil semua (mis. "voice over") dicocokkan tanpa peduli kapitalisasi.
    """
    if not lexicon:
        return text
    entries = {str(k).strip(): str(v) for k, v in lexicon.items() if str(k).strip()}
    if not entries:
        return text
    exact: dict[str, str] = {}
    folded: dict[str, str] = {}
    alternatives: list[str] = []
    for key in sorted(entries, key=len, reverse=True):
        compact = re.sub(r"\s+", "", key)
        if key == key.lower():
            folded[compact.lower()] = entries[key]
            alternatives.append("(?i:" + _lexicon_key_pattern(key) + ")")
        else:
            exact[compact] = entries[key]
            alternatives.append("(?:" + _lexicon_key_pattern(key) + ")")
    pattern = re.compile(r"(?<![\w])(" + "|".join(alternatives) + r")(?![\w])")

    def replace(m: re.Match) -> str:
        compact = re.sub(r"\s+", "", m.group(1))
        if compact in exact:
            return exact[compact]
        return folded.get(compact.lower(), m.group(1))

    return pattern.sub(replace, text)


def _unicode_cleanup(text: str) -> str:
    for src, dst in _PRE_NFKC_MAP.items():
        text = text.replace(src, dst)
    text = unicodedata.normalize("NFKC", text)
    text = "".join(_CHAR_MAP.get(ch, ch) for ch in text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # en dash di antara angka -> tanda rentang; en dash lain -> " - " (rentang nominal/jeda);
    # em dash -> jeda koma.
    text = re.sub(r"(?<=\d)[ \t]*" + _EN_DASH + r"[ \t]*(?=\d)", "-", text)
    text = re.sub(r"[ \t]*" + _EN_DASH + r"[ \t]*", " - ", text)
    text = re.sub(r"[ \t]*[" + _EM_DASHES + r"]+[ \t]*", ", ", text)
    return text


_LIST_ITEM_NEXT_RE = re.compile(r"(?<=[^\s.,!?;:])[ \t]*\n(?=[ \t]*(?:[-*•●▪◦]|\d{1,3}[.)])[ \t]+)")


def _strip_markdown(text: str) -> str:
    # Item list berikutnya -> akhiri baris sebelumnya dengan koma (jeda singkat antar-item).
    text = _LIST_ITEM_NEXT_RE.sub(",\n", text)
    text = _MD_BOLD_RE.sub(r"\2", text)
    text = _MD_EMPH_RE.sub(r"\1", text)
    text = text.replace("`", "")
    text = _MD_HEADING_RE.sub("", text)
    text = _MD_QUOTE_RE.sub("", text)
    text = _MD_BULLET_RE.sub("", text)
    text = _MD_NUMBERED_RE.sub(lambda m: number_to_words_id(int(m.group(1))) + ", ", text)
    return text


def _brackets_to_commas(text: str) -> str:
    """'(' ')' '{' '}' -> koma (mencegah mode voice-design VoxCPM2); '[' ']' sisa -> spasi."""
    text = re.sub(r"[(){}]", ", ", text)
    return re.sub(r"[\[\]]", " ", text)


def _speak_address(address: str) -> str:
    address = re.sub(r"(?i)^(?:https?://)?(?:www\.)?", "", address)
    address = address.rstrip("/")
    address = address.replace(".", " titik ").replace("/", " garis miring ")
    address = address.replace("_", " garis bawah ").replace("-", " strip ")
    address = re.sub(r"[?=&#%:+]", " ", address)
    return f" {address} "


def _normalize_addresses(text: str) -> str:
    text = _EMAIL_RE.sub(lambda m: f" {m.group(1).replace('.', ' titik ')} et {_speak_address(m.group(2)).strip()} ", text)

    def url_repl(m: re.Match) -> str:
        url = m.group(0)
        trailing = ""
        while url and url[-1] in ".,!?;:)":
            trailing = url[-1] + trailing
            url = url[:-1]
        return _speak_address(url) + trailing

    text = _URL_RE.sub(url_repl, text)
    return _DOMAIN_RE.sub(url_repl, text)


def _sentence_end_follows(text: str, pos: int) -> bool:
    rest = text[pos:]
    return rest.strip() == "" or re.match(r"\s+[A-Z\"']", rest) is not None


def _expand_abbreviations(text: str) -> str:
    text = _SD_RE.sub(" sampai dengan ", text)
    text = _AN_RE.sub(" atas nama ", text)
    text = _U_SLASH_RE.sub("untuk ", text)
    text = _NOMOR_RE.sub("nomor ", text)
    text = _TITLE_RE.sub(lambda m: _TITLES[m.group(1).lower()], text)
    text = _MINMAX_RE.sub(lambda m: _MINMAX[m.group(1).lower()] + " ", text)
    text = _VS_RE.sub("versus", text)

    def abbr_repl(m: re.Match) -> str:
        word = _ABBREVIATIONS[m.group(1).lower()]
        if m.group(1)[0].isupper():
            word = word[0].upper() + word[1:]
        if m.group(2) and _sentence_end_follows(m.string, m.end()):
            word += "."
        return word

    return _ABBR_RE.sub(abbr_repl, text)


def _spell_acronyms(text: str) -> str:
    """PT -> 'pe te', WIB -> 'we i be' (dijalankan SETELAH angka agar 'pukul 19.00 WIB' terdeteksi)."""
    return _ACRONYM_RE.sub(lambda m: " ".join(_LETTER_NAMES[ch] for ch in m.group(1)), text)


def _phone_repl(m: re.Match) -> str:
    raw = m.group(0)
    digits = re.sub(r"\D", "", raw)
    is_intl = raw.startswith("+62")
    if (is_intl and len(digits) < 10) or (not is_intl and len(digits) < 8):
        return raw
    body = raw[3:] if is_intl else raw
    groups = [g for g in re.split(r"[ \t-]+", body.strip()) if g]
    spoken = ", ".join(_digits_to_words(g) for g in groups)
    return (" plus enam dua, " if is_intl else " ") + spoken + " "


def _spoken_date(day: int, month: int, year: str) -> str | None:
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return None
    return f" {number_to_words_id(day)} {_MONTHS[month - 1]} {_int_token_words(year)} "


def _date_repl(m: re.Match) -> str:
    return _spoken_date(int(m.group(1)), int(m.group(2)), m.group(3)) or m.group(0)


def _iso_date_repl(m: re.Match) -> str:
    return _spoken_date(int(m.group(3)), int(m.group(2)), m.group(1)) or m.group(0)


def _clock_words(hour: str, minute: str) -> str:
    h_words = number_to_words_id(int(hour))
    if int(minute) == 0:
        return h_words
    return f"{h_words} lewat {number_to_words_id(int(minute))} menit"


def _hms_repl(m: re.Match) -> str:
    hours, minutes, seconds = (int(x) for x in m.groups())
    before = m.string[max(0, m.start() - 8):m.start()].lower()
    if re.search(r"(?:pukul|jam)\s*$", before):
        words = _clock_words(m.group(1), m.group(2))
        return f"{words} {number_to_words_id(seconds)} detik" if seconds else words
    parts = []
    if hours:
        parts.append(f"{number_to_words_id(hours)} jam")
    if minutes:
        parts.append(f"{number_to_words_id(minutes)} menit")
    if seconds or not parts:
        parts.append(f"{number_to_words_id(seconds)} detik")
    return " ".join(parts)


def _duration_ctx_repl(m: re.Match) -> str:
    context, minutes, seconds = m.group(1), int(m.group(3)), int(m.group(4))
    if context.lower() == "menit":
        spoken = f"{context} {number_to_words_id(minutes)}"
        return spoken + (f" detik {number_to_words_id(seconds)}" if seconds else "")
    spoken = f"{number_to_words_id(minutes)} menit" + (f" {number_to_words_id(seconds)} detik" if seconds else "")
    return f"{context} {spoken}"


def _duration_suffix_repl(m: re.Match) -> str:
    minutes, seconds = int(m.group(1)), int(m.group(2))
    return f"{number_to_words_id(minutes)} menit" + (f" {number_to_words_id(seconds)} detik" if seconds else "")


def _time_range_repl(m: re.Match) -> str:
    prefix, hour1, sep1, minute1, hour2, sep2, minute2 = m.groups()
    tail = m.string[m.end():m.end() + 12]
    has_timezone = re.match(r"[ \t]*(?:WIB|WITA|WIT)(?![\w])", tail) is not None
    if not (prefix or has_timezone or (sep1 == ":" and sep2 == ":")):
        return m.group(0)
    lead = f"{prefix} " if prefix else "pukul "
    return f" {lead}{_clock_words(hour1, minute1)} sampai {_clock_words(hour2, minute2)} "


def _time_tz_repl(m: re.Match) -> str:
    return f" {m.group(1) or 'pukul'} {_clock_words(m.group(2), m.group(3))} "


def _ordinal_repl(m: re.Match) -> str:
    """'ke-1' -> 'pertama', 'Ke-3' -> 'Ketiga' (kapitalisasi huruf pertama dipertahankan)."""
    words = _ordinal_id(int(m.group(2)))
    return words[0].upper() + words[1:] if m.group(1).isupper() else words


def _scaled_amount(number: str, scale: str | None, scales: dict[str, str], us_format: bool = False) -> str:
    words = _us_amount_words(number) if us_format else _number_token_to_words(number, drop_zero_fraction=True)
    if scale:
        scale_word = scales.get(scale.lower())
        if scale_word:
            words += f" {scale_word}"
    return words


def _fraction_repl(m: re.Match) -> str:
    numerator, denominator = m.group(1), m.group(2)
    special = _SPECIAL_FRACTIONS.get((numerator, denominator))
    if special:
        return f" {special} "
    connector = "dari" if (denominator in ("5", "10", "100") or "." in numerator or "," in numerator) else "per"
    return f" {_number_token_to_words(numerator)} {connector} {_number_token_to_words(denominator)} "


def _version_repl(m: re.Match) -> str:
    name = m.group(1)
    lead = "versi" if name.lower().rstrip(".") in ("versi", "ver", "v") else name
    return f"{lead} " + " titik ".join(_int_token_words(part) for part in m.group(2).split("."))


def _resolution_repl(m: re.Match) -> str:
    """'4K' setelah/ sebelum konteks video dibaca 'empat K', bukan 'empat ribu'."""
    before = m.string[max(0, m.start() - 24):m.start()].lower()
    after = m.string[m.end():m.end() + 24].lower()
    video_before = re.search(r"(?:resolusi|video|monitor|layar|tv|kamera|rekam|merekam|format|kualitas)\W*$", before)
    video_after = re.match(r"\W*(?:\d+\s?fps|video|hdr|uhd|resolusi|monitor|layar|tv|kamera)", after)
    if video_before or video_after:
        return f"{number_to_words_id(int(m.group(1)))} K"
    return m.group(0)


def _normalize_numbers(text: str) -> str:
    text = _PHONE_RE.sub(_phone_repl, text)
    text = _DATE_RE.sub(_date_repl, text)
    text = _ISO_DATE_RE.sub(_iso_date_repl, text)
    text = _HMS_RE.sub(_hms_repl, text)
    text = _DURATION_CTX_RE.sub(_duration_ctx_repl, text)
    text = _DURATION_SUFFIX_RE.sub(_duration_suffix_repl, text)
    text = _TIME_RANGE_RE.sub(_time_range_repl, text)
    text = _TIME_TZ_RE.sub(_time_tz_repl, text)
    text = _TIME_CTX_RE.sub(lambda m: f"{m.group(1)} {_clock_words(m.group(2), m.group(3))}", text)
    text = _TIME_RE.sub(lambda m: _clock_words(m.group(1), m.group(2)), text)
    text = _RATIO_RE.sub(lambda m: f"{_int_token_words(m.group(1))} banding {_int_token_words(m.group(2))}", text)
    text = _TWENTY_FOUR_SEVEN_RE.sub(" dua puluh empat jam sehari, tujuh hari seminggu ", text)
    text = _RP_RANGE_RE.sub(
        lambda m: f" {_scaled_amount(m.group(1), m.group(2), _RP_SCALES)} sampai "
        f"{_scaled_amount(m.group(3), m.group(4), _RP_SCALES)} rupiah ",
        text,
    )
    text = _USD_RANGE_RE.sub(
        lambda m: f" {_scaled_amount(m.group(1), m.group(2), _USD_SCALES, True)} sampai "
        f"{_scaled_amount(m.group(3), m.group(4), _USD_SCALES, True)} dolar ",
        text,
    )
    text = _PERCENT_RANGE_RE.sub(
        lambda m: f" {_number_token_to_words(m.group(1))} sampai {_number_token_to_words(m.group(2))} persen ", text
    )
    text = _RANGE_RE.sub(lambda m: f"{m.group(1)} sampai {m.group(2)}", text)
    text = _RP_RE.sub(lambda m: f" {_scaled_amount(m.group(1), m.group(2), _RP_SCALES)} rupiah ", text)
    text = _USD_PREFIX_RE.sub(lambda m: f" {_scaled_amount(m.group(1), m.group(2), _USD_SCALES, True)} dolar ", text)
    text = _USD_SUFFIX_RE.sub(lambda m: f" {_scaled_amount(m.group(1), None, _USD_SCALES, True)} dolar ", text)
    text = _EUR_RE.sub(lambda m: f" {_scaled_amount(m.group(1) or m.group(2), None, _USD_SCALES, True)} euro ", text)
    text = _PERCENT_RE.sub(
        lambda m: " " + ("minus " if m.group(1) else "") + _number_token_to_words(m.group(2)) + " persen ", text
    )
    text = _FRACTION_RE.sub(_fraction_repl, text)
    text = _ORDINAL_RE.sub(_ordinal_repl, text)
    text = _DIMENSION_RE.sub(lambda m: f"{m.group(1)} kali {m.group(2)}", text)
    text = _MULT_RE.sub(lambda m: f"{m.group(1)} kali", text)
    text = _COUNT_SCALE_RE.sub(
        lambda m: f"{_number_token_to_words(m.group(1))} {_COUNT_SCALES[m.group(2).lower()]}", text
    )
    text = _RESOLUTION_RE.sub(_resolution_repl, text)
    text = _K_RE.sub(lambda m: f"{m.group(1)} ribu", text)
    text = _UNIT_RE.sub(lambda m: f"{m.group(1)} {_UNITS[m.group(2).lower()]}", text)
    text = _WATT_RE.sub(lambda m: f"{m.group(1)} watt", text)
    text = _LETTER_DIGIT_RE.sub(" ", text)
    text = _DIGIT_LETTER_RE.sub(" ", text)
    text = _NEGATIVE_RE.sub("minus ", text)
    return _NUMBER_RE.sub(lambda m: _number_token_to_words(m.group(0)), text)


def _normalize_symbols_pre(text: str) -> str:
    text = re.sub(r"~[ \t]?(?=\d)", "sekitar ", text)
    text = text.replace("±", " kurang lebih ")
    text = re.sub(r"(?<=\d)[ \t]?°(?![CcFf])", " derajat ", text)
    return text


def _normalize_symbols_post(text: str) -> str:
    text = text.replace("&", " dan ")
    text = re.sub(r"(?<=\w)[ \t]*\+[ \t]*(?=\w)", " plus ", text)
    text = text.replace("+", " plus ")
    text = re.sub(r"[ \t]*=[ \t]*", " sama dengan ", text)
    text = re.sub(r"(?i)(?<![\w])dan[ \t]*/[ \t]*atau(?![\w])", "dan atau", text)
    text = _SLASH_PER_RE.sub(" per ", text)
    text = re.sub(r"(?<=\w)[ \t]*/[ \t]*(?=\w)", " atau ", text)
    text = text.replace("%", " persen ")
    text = re.sub(r"(?<![\w])@(?=\w)", " et ", text)
    text = text.replace("#", " ")
    text = text.replace("°", " derajat ")
    text = re.sub(r"[→⇒➡|]", ", ", text)
    return text


def _final_cleanup(text: str) -> str:
    allowed = set(".,!?;:'-")
    text = "".join(ch if (ch.isalnum() or ch.isspace() or ch in allowed) else " " for ch in text)
    # Baris yang hanya dibungkus (lanjut huruf kecil) -> spasi; akhir baris lain (mis. item list) -> koma.
    text = re.sub(r"(?<=\w)[ \t]*\n+[ \t]*(?=[a-z])", " ", text)
    text = re.sub(r"(?<=\w)[ \t]*\n+(?=\s*\w)", ", ", text)
    text = re.sub(r"\s+-+\s+", ", ", text)
    text = re.sub(r"(?<![\w])-+|-+(?![\w])", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"[!?]{2,}", lambda m: "?" if "?" in m.group(0) else "!", text)
    text = re.sub(r"\.{4,}", "...", text)
    text = re.sub(r"(?<!\.)\.\.(?!\.)", ".", text)
    text = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", text)
    text = re.sub(r"[,;:]\s*([.!?])", r"\1", text)
    text = re.sub(r"([.!?])\s*[,;:]+", r"\1", text)
    text = re.sub(r"([,!?;:])(?=[^\s,.!?;:])", r"\1 ", text)
    text = re.sub(r"\.(?=[^\s.,!?;:])", ". ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^[\s,.;:!?'-]+", "", text)
    text = re.sub(r"[\s,;:]+$", "", text)
    return text


def _safety_clean(text: str) -> str:
    """Pembersihan minimum (selalu aktif, juga saat normalize=False)."""
    text = _unicode_cleanup(text)
    text = _brackets_to_commas(text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", text)
    text = re.sub(r"[,;:]\s*([.!?])", r"\1", text)
    text = re.sub(r"^[\s,.;:!?'-]+", "", text.strip())
    return re.sub(r"[\s,;:]+$", "", text)


def normalize_text_id(text: str, lexicon: dict[str, str] | None = None) -> str:
    """Normalisasi ringan teks Bahasa Indonesia agar pelafalan TTS natural.

    Urutan: unicode -> leksikon -> markdown -> kurung jadi koma -> URL/email/domain ->
    singkatan & akronim -> simbol (pra-angka) -> tanggal/jam/durasi/rentang/mata uang/persen/
    pecahan/satuan/angka -> simbol (pasca-angka, mis. '/bulan' -> 'per bulan') -> tanda baca.
    Tidak ada digit yang tersisa.
    """
    if not text:
        return ""
    text = _unicode_cleanup(str(text))
    # Versi dibaca sebelum leksikon agar "Python 3.12" tetap dikenali walau "Python" ada di leksikon.
    text = _VERSION_RE.sub(_version_repl, text)
    text = _apply_lexicon(text, lexicon)
    text = _strip_markdown(text)
    text = _brackets_to_commas(text)
    text = _normalize_addresses(text)
    text = _expand_abbreviations(text)
    text = _normalize_symbols_pre(text)
    text = _normalize_numbers(text)
    text = _spell_acronyms(text)
    text = _normalize_symbols_post(text)
    return _final_cleanup(text)


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

_SENTENCE_RE = re.compile(r"[^.!?]+(?:[.!?]+|$)|[.!?]+")
_CLAUSE_RE = re.compile(r"[^,;:]+(?:[,;:]+|$)|[,;:]+")
# Pemotongan paksa di batas kata tidak boleh membelah angka yang sudah dieja: di antara dua kata
# bilangan hanya boleh dipotong setelah kata skala (ribu/juta/miliar/triliun), dan satuan
# (rupiah/dolar/euro/persen) tidak boleh menjadi awal potongan baru.
_NUMBER_WORDS = frozenset(_BASE_WORDS) | {
    "seratus", "seribu", "puluh", "belas", "ratus", "ribu", "juta", "miliar", "triliun", "koma", "titik",
}
_SCALE_BREAKS = frozenset({"ribu", "juta", "miliar", "triliun"})
_UNIT_WORDS = frozenset({"rupiah", "dolar", "euro", "persen"})


def _bad_break(left: str, right: str) -> bool:
    left_word = left.lower().strip(",.;:!?")
    right_word = right.lower().strip(",.;:!?")
    if right_word in _UNIT_WORDS:
        return True
    return right_word in _NUMBER_WORDS and left_word in _NUMBER_WORDS and left_word not in _SCALE_BREAKS


def _has_speakable(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


def _split_units(text: str, pattern: re.Pattern) -> list[str]:
    """Pisah teks dengan regex, gabungkan potongan tanpa huruf/angka ke potongan sebelumnya."""
    units: list[str] = []
    for piece in pattern.findall(text):
        piece = piece.strip()
        if not piece:
            continue
        if not _has_speakable(piece):
            if units:
                units[-1] += piece
            continue
        units.append(piece)
    return units


def _split_words(text: str, max_chars: int) -> list[str]:
    """Pecah di batas kata (sisakan 1 karakter untuk koma) tanpa memotong di tengah angka."""
    limit = max(10, max_chars - 1)
    pieces: list[str] = []
    current: list[str] = []
    for word in text.split():
        if current and len(" ".join(current + [word])) > limit:
            carry = [word]
            while len(current) > 1 and _bad_break(current[-1], carry[0]):
                carry.insert(0, current.pop())
            pieces.append(" ".join(current))
            current = carry
        else:
            current.append(word)
    if current:
        pieces.append(" ".join(current))
    return pieces


def _split_long_sentence(sentence: str, max_chars: int) -> list[list[str]]:
    out: list[list[str]] = []
    current = ""
    for clause in _split_units(sentence, _CLAUSE_RE):
        if len(clause) > max_chars:
            if current:
                out.append([current, "clause"])
                current = ""
            word_pieces = _split_words(clause, max_chars)
            for piece in word_pieces[:-1]:
                out.append([piece, "hard"])
            out.append([word_pieces[-1], "clause"])
        elif current and len(current) + 1 + len(clause) > max_chars:
            out.append([current, "clause"])
            current = clause
        else:
            current = f"{current} {clause}".strip()
    if current:
        out.append([current, "clause"])
    if out:
        out[-1][1] = "sentence"
    return out


def split_into_chunks(
    text: str,
    max_chars: int = 200,
    sentence_pause: float = 0.30,
    clause_pause: float = 0.15,
    hard_split_pause: float = 0.05,
) -> list[Chunk]:
    """Pecah teks (yang sudah dinormalisasi) menjadi chunk <= max_chars.

    Kalimat dikemas (greedy) ke dalam satu chunk selama muat. Kalimat yang terlalu
    panjang dipecah di koma/titik koma/titik dua, lalu di batas kata (diakhiri koma).
    Jeda antar-chunk mengikuti jenis batasnya; chunk terakhir pause_after = 0.
    """
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text or not _has_speakable(text):
        return []
    limit = max(20, int(max_chars))
    pieces: list[list[str]] = []
    for sentence in _split_units(text, _SENTENCE_RE):
        if len(sentence) <= limit:
            pieces.append([sentence, "sentence"])
        else:
            pieces.extend(_split_long_sentence(sentence, limit))

    packed: list[list[str]] = []
    for piece, boundary in pieces:
        if (
            packed
            and packed[-1][1] == "sentence"
            and boundary == "sentence"
            and len(packed[-1][0]) + 1 + len(piece) <= limit
        ):
            packed[-1][0] = f"{packed[-1][0]} {piece}"
        else:
            packed.append([piece, boundary])

    pause_by_type = {"sentence": sentence_pause, "clause": clause_pause, "hard": hard_split_pause}
    chunks: list[Chunk] = []
    for idx, (piece, boundary) in enumerate(packed):
        piece = piece.strip()
        if piece[-1] not in _ANY_END_PUNCT:
            piece += "," if boundary == "hard" and idx < len(packed) - 1 else "."
        pause = 0.0 if idx == len(packed) - 1 else float(pause_by_type[boundary])
        chunks.append(Chunk(text=piece, pause_after=max(0.0, pause)))
    return chunks


# ---------------------------------------------------------------------------
# Parsing tag
# ---------------------------------------------------------------------------

_TAG_RE = re.compile(r"\[([^\[\]\n]{0,200})\]")
_PAUSE_WORDS = {"sebentar": 0.5, "singkat": 0.5, "pendek": 0.5, "sedang": 1.0, "panjang": 1.5, "lama": 2.0}
_PAUSE_TAG_RE = re.compile(
    r"^(?:jeda|pause|break|hening|diam)\s*[:=]?\s*"
    r"(?:(\d*[.,]?\d+)\s*(ms|milidetik|millisecond|milliseconds|s|sec|secs|second|seconds|det|dtk|detik"
    r"|m|mnt|menit|min|minute|minutes)?\.?"
    r"|(" + "|".join(_PAUSE_WORDS) + r"))?$",
    re.IGNORECASE,
)
_MS_UNITS = ("ms", "milidetik", "millisecond", "milliseconds")
_MINUTE_UNITS = ("m", "mnt", "menit", "min", "minute", "minutes")
_CLOSE_TAG_RE = re.compile(r"^/\s*([A-Za-z0-9_-]*)$")
_KEYED_EMOTION_RE = re.compile(
    r"^(?:emosi|emotion|gaya|mood|nada|tone|style)\s*(?:[:=]\s*|\s+)([A-Za-z0-9_-]+)$", re.IGNORECASE
)
_WORD_TAG_RE = re.compile(r"^[A-Za-z0-9_-]+$")
# Tag pembicara wajib memakai ':' atau '=' agar frasa seperti "[suara pelan]" tidak dianggap nama pembicara.
_SPEAKER_KEYS = r"(?:suara|voice|voice[_-]?id|pembicara|speaker)"
_SPEAKER_TAG_RE = re.compile(r"^" + _SPEAKER_KEYS + r"\s*[:=]\s*([A-Za-z0-9_-]{1,64})$", re.IGNORECASE)
_SPEAKER_CLOSE_RE = re.compile(r"^/\s*" + _SPEAKER_KEYS + r"$", re.IGNORECASE)
_SPEAKER_VALUE_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_PARAGRAPH_RE = re.compile(r"\n[ \t\r\f\v]*\n\s*")
# Kata di akhir potongan yang menandakan kalimat masih berlanjut setelah jeda.
_CONTINUATION_WORDS = frozenset({
    "di", "ke", "dari", "pada", "kepada", "adalah", "ialah", "yaitu", "yakni", "merupakan", "yang", "dan",
    "atau", "serta", "tapi", "tetapi", "namun", "untuk", "buat", "dengan", "cuma", "hanya", "sekitar",
    "sebesar", "seharga", "senilai", "sebanyak", "jadi", "menjadi", "bahwa", "karena", "kalau", "jika",
    "saat", "ketika", "oleh", "sang", "si", "para", "sebuah", "seorang", "tidak", "bukan", "juga", "akan",
    "sudah", "belum", "masih", "harus", "bisa", "dapat", "mau", "ingin", "paling", "lebih", "sangat",
    "seperti", "kayak", "pakai", "memakai", "menggunakan", "punya", "ada", "nya", "the", "a",
})


def canonical_emotion(name: str) -> str:
    """Normalisasi nama emosi/suara: lowercase, strip, terapkan alias."""
    key = str(name or "").strip().lower()
    return EMOTION_ALIASES.get(key, key)


def canonical_speaker(value: Any) -> str:
    """Id/nama pembicara sebagai teks tanpa spasi di tepi; kapitalisasi DIPERTAHANKAN karena voice_id
    berupa huruf besar+kecil (mis. "kPqRzXaB"). Pencocokan ke katalog memakai ``.lower()`` di pemanggil."""
    return str(value).strip()


def _add_warning(warnings: list[str], message: str) -> None:
    if message not in warnings:
        warnings.append(message)


def _fmt_sec(value: float) -> str:
    return f"{value:g}"


@dataclass
class _RawSegment:
    raw_text: str
    emotion: str
    pause_after: float
    explicit_pause: bool = False
    speaker: str | None = None


class _Builder:
    """Mesin status pembentuk segmen dari aliran teks + tag."""

    def __init__(self, config: ParserConfig, warnings: list[str]) -> None:
        self.config = config
        self.warnings = warnings
        self.segments: list[_RawSegment] = []
        self.buffer: list[str] = []
        self.emotion = canonical_emotion(config.default_emotion) or "default"
        self.speaker: str | None = None

    def buffer_has_text(self) -> bool:
        return _has_speakable("".join(self.buffer))

    def add_text(self, text: str) -> None:
        if text:
            self.buffer.append(text)

    def flush(self) -> None:
        raw = "".join(self.buffer)
        self.buffer = []
        if _has_speakable(raw):
            self.segments.append(_RawSegment(raw, self.emotion, 0.0, speaker=self.speaker))

    def set_emotion(self, emotion: str) -> None:
        self.flush()
        self.emotion = emotion

    def set_speaker(self, speaker: str | None) -> None:
        self.flush()
        self.speaker = speaker

    def add_pause(self, seconds: float) -> None:
        self.flush()
        if self.segments:
            self.segments[-1].pause_after += seconds
            self.segments[-1].explicit_pause = True
        else:
            self.segments.append(_RawSegment("", self.emotion, seconds, True, speaker=self.speaker))

    def mark_explicit(self) -> None:
        if self.segments:
            self.segments[-1].explicit_pause = True

    def clamp_pause(self, seconds: float, label: str) -> float:
        if not math.isfinite(seconds) or seconds < 0:
            _add_warning(self.warnings, f"Jeda tidak valid diabaikan: {label}.")
            return 0.0
        if seconds > self.config.max_pause:
            _add_warning(
                self.warnings,
                f"Jeda {_fmt_sec(seconds)} detik pada {label} melebihi batas {_fmt_sec(self.config.max_pause)} detik; "
                f"dipotong menjadi {_fmt_sec(self.config.max_pause)} detik.",
            )
            return float(self.config.max_pause)
        return seconds


def _resolve_tag_emotion(name: str, tag: str, builder: _Builder) -> None:
    emotion = canonical_emotion(name)
    known = builder.config.known_emotions
    if known is not None and emotion not in known:
        _add_warning(builder.warnings, f"Tag tidak dikenal diabaikan: {tag} (suara/emosi '{emotion}' tidak tersedia).")
        return
    builder.set_emotion(emotion)


def _apply_tag(builder: _Builder, tag: str, inner: str) -> None:
    content = inner.strip().rstrip("!.?,;:").strip() or inner.strip()
    pause = _PAUSE_TAG_RE.match(content)
    if pause:
        number, unit, word = pause.group(1), (pause.group(2) or "").lower(), pause.group(3)
        if word:
            seconds = _PAUSE_WORDS[word.lower()]
        elif number is None:
            seconds = float(builder.config.default_pause)
        else:
            seconds = float(number.replace(",", "."))
            if unit in _MS_UNITS:
                seconds /= 1000.0
            elif unit in _MINUTE_UNITS:
                seconds *= 60.0
        builder.add_pause(builder.clamp_pause(seconds, tag))
        return
    if _SPEAKER_CLOSE_RE.match(content):
        builder.set_speaker(None)
        return
    speaker = _SPEAKER_TAG_RE.match(content)
    if speaker:
        builder.set_speaker(canonical_speaker(speaker.group(1)))
        return
    if _CLOSE_TAG_RE.match(content):
        builder.set_emotion(canonical_emotion(builder.config.default_emotion) or "default")
        return
    keyed = _KEYED_EMOTION_RE.match(content)
    if keyed:
        _resolve_tag_emotion(keyed.group(1), tag, builder)
        return
    if _WORD_TAG_RE.match(content):
        _resolve_tag_emotion(content, tag, builder)
        return
    _add_warning(builder.warnings, f"Tag tidak dikenal diabaikan: {tag}")


def _feed_text(builder: _Builder, text: str) -> None:
    if not text:
        return
    parts = _PARAGRAPH_RE.split(text)
    for i, part in enumerate(parts):
        if i > 0:
            if builder.config.paragraph_pause > 0 and builder.buffer_has_text():
                builder.add_pause(float(builder.config.paragraph_pause))
            else:
                builder.add_text("\n")
        builder.add_text(part)


def _feed_tagged(builder: _Builder, script: str) -> None:
    position = 0
    for match in _TAG_RE.finditer(script):
        _feed_text(builder, script[position:match.start()])
        _apply_tag(builder, match.group(0), match.group(1))
        position = match.end()
    _feed_text(builder, script[position:])


def _continues_sentence(prev_raw: str, next_raw: str) -> bool:
    """Apakah teks setelah jeda/ganti emosi masih kelanjutan kalimat sebelumnya?"""
    stripped = next_raw.lstrip(" \t\n\"'*_-")
    if not stripped:
        return False
    first = stripped[0]
    if first.isdigit() or first in "$" + _EURO + "£¥~±":
        return True
    word_match = re.match(r"[^\W\d_][\w'-]*", stripped)
    if word_match is None:
        return False
    word = word_match.group(0)
    if word[0].islower():
        return True
    if word.lower().startswith("rp") and (len(word) == 2 or word[2:3].isdigit()):
        return True
    if len(word) >= 2 and word.isupper():
        return True
    tail = re.findall(r"[\w'-]+", prev_raw.lower())
    return bool(tail) and tail[-1] in _CONTINUATION_WORDS


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _shorten(text: str, limit: int = 60) -> str:
    text = _collapse_ws(text)
    return text if len(text) <= limit else text[: limit - 3] + "..."


@dataclass
class _Item:
    text: str
    raw_text: str
    emotion: str
    pause_after: float
    explicit: bool
    speaker: str | None = None


def _finalize(raw_segments: list[_RawSegment], config: ParserConfig, warnings: list[str]) -> list[Segment]:
    items: list[_Item] = []
    for raw in raw_segments:
        if raw.raw_text and _has_speakable(raw.raw_text):
            text = normalize_text_id(raw.raw_text, config.lexicon) if config.normalize else _safety_clean(raw.raw_text)
            if _has_speakable(text):
                items.append(_Item(text, raw.raw_text, raw.emotion, raw.pause_after, raw.explicit_pause, raw.speaker))
                continue
            _add_warning(warnings, f"Teks tidak bisa diucapkan dan dilewati: '{_shorten(raw.raw_text)}'")
        # segmen hening (atau teks yang hilang setelah normalisasi): gabungkan jedanya
        if items:
            items[-1].pause_after += raw.pause_after
            items[-1].explicit = items[-1].explicit or raw.explicit_pause
        elif raw.pause_after > 0:
            items.append(_Item("", "", raw.emotion, raw.pause_after, True, raw.speaker))

    speakable_idx = [i for i, item in enumerate(items) if item.text]
    if not speakable_idx:
        raise ScriptParseError("Naskah kosong: tidak ada teks yang bisa diucapkan.")
    for pos, idx in enumerate(speakable_idx):
        item = items[idx]
        nxt = items[speakable_idx[pos + 1]] if pos + 1 < len(speakable_idx) else None
        if item.text[-1] not in _ANY_END_PUNCT:
            item.text += "," if (nxt is not None and _continues_sentence(item.raw_text, nxt.raw_text)) else "."
        # Batas segmen tanpa tag jeda (mis. ganti emosi di akhir kalimat) -> jeda alami.
        if nxt is not None and not item.explicit and item.pause_after <= 0:
            last = item.text[-1]
            if last in _TERMINAL_PUNCT:
                item.pause_after = float(config.sentence_pause)
            elif last in ",;:":
                item.pause_after = float(config.clause_pause)

    max_chars = min(600, max(60, int(config.max_chars_per_chunk)))
    segments: list[Segment] = []
    for index, item in enumerate(items):
        chunks = (
            split_into_chunks(item.text, max_chars, config.sentence_pause, config.clause_pause, config.hard_split_pause)
            if item.text
            else []
        )
        segments.append(
            Segment(
                index=index,
                emotion=item.emotion,
                text=item.text,
                raw_text=_collapse_ws(item.raw_text),
                pause_after=round(max(0.0, float(item.pause_after)), 6),
                chunks=chunks,
                speaker=item.speaker,
            )
        )
    return segments


def parse_tagged_script(script: str, config: ParserConfig | None = None) -> ParseResult:
    """Parse naskah mentah bertag menjadi segmen + chunk siap TTS."""
    config = config or ParserConfig()
    if not isinstance(script, str):
        raise ScriptParseError("Naskah ('script') harus berupa teks (string).")
    warnings: list[str] = []
    builder = _Builder(config, warnings)
    _feed_tagged(builder, script.strip())
    builder.flush()
    segments = _finalize(builder.segments, config, warnings)
    return ParseResult(segments=segments, warnings=warnings)


_PAUSE_KEYS = ("pause_after", "jeda", "pause", "jeda_setelah")
_SPEAKER_KEYS_SEGMENT = ("speaker", "suara", "voice_id", "pembicara")


def parse_segments(items: list[dict], config: ParserConfig | None = None) -> ParseResult:
    """Parse input terstruktur ``[{"text", "emotion", "pause_after", "speaker"}, ...]``."""
    config = config or ParserConfig()
    if not isinstance(items, list) or not items:
        raise ScriptParseError("'segments' harus berupa list yang tidak kosong.")
    warnings: list[str] = []
    builder = _Builder(config, warnings)
    default_emotion = canonical_emotion(config.default_emotion) or "default"
    for number, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise ScriptParseError(f"Segmen #{number}: harus berupa objek JSON (dict).")
        if "text" not in item:
            raise ScriptParseError(f"Segmen #{number}: field 'text' wajib diisi.")
        text = item.get("text")
        if text is None:
            text = ""
        if not isinstance(text, str):
            raise ScriptParseError(f"Segmen #{number}: 'text' harus berupa string.")

        emotion_value = item.get("emotion", item.get("emosi"))
        if emotion_value is None or (isinstance(emotion_value, str) and not emotion_value.strip()):
            emotion = default_emotion
        elif not isinstance(emotion_value, str):
            raise ScriptParseError(f"Segmen #{number}: 'emotion' harus berupa string.")
        else:
            emotion = canonical_emotion(emotion_value)
            if config.known_emotions is not None and emotion not in config.known_emotions:
                _add_warning(
                    warnings,
                    f"Segmen #{number}: emosi '{emotion}' tidak tersedia; memakai '{default_emotion}'.",
                )
                emotion = default_emotion

        speaker: str | None = None
        for key in _SPEAKER_KEYS_SEGMENT:
            value = item.get(key)
            if value is None or (isinstance(value, str) and not value.strip()):
                continue
            if isinstance(value, bool) or not isinstance(value, (str, int)):
                raise ScriptParseError(f"Segmen #{number}: '{key}' harus berupa id atau nama pembicara.")
            speaker = canonical_speaker(value)
            if not _SPEAKER_VALUE_RE.match(speaker):
                raise ScriptParseError(
                    f"Segmen #{number}: '{key}' tidak valid ({value!r}); pakai huruf, angka, '_' atau '-'."
                )
            break

        pause = 0.0
        pause_given = False
        for key in _PAUSE_KEYS:
            if key in item and item[key] is not None:
                value = item[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ScriptParseError(f"Segmen #{number}: '{key}' harus berupa angka detik (mis. 0.5).")
                if value < 0:
                    raise ScriptParseError(f"Segmen #{number}: '{key}' tidak boleh negatif.")
                pause = builder.clamp_pause(float(value), f"segmen #{number}")
                pause_given = True
                break

        builder.set_emotion(emotion)
        builder.set_speaker(speaker)
        count_before = len(builder.segments)
        _feed_tagged(builder, text.strip())
        builder.flush()
        produced = len(builder.segments) > count_before
        if pause > 0:
            builder.add_pause(pause)
        elif pause_given and produced:
            builder.mark_explicit()
        elif not produced and not _has_speakable(text):
            _add_warning(warnings, f"Segmen #{number} kosong dan dilewati.")
        builder.emotion = default_emotion
        builder.speaker = None

    segments = _finalize(builder.segments, config, warnings)
    return ParseResult(segments=segments, warnings=warnings)


# ---------------------------------------------------------------------------
# Leksikon & pratinjau
# ---------------------------------------------------------------------------


def load_lexicon_file(path: str | Path) -> dict[str, str]:
    """Muat leksikon JSON ``{"kata": "pelafalan"}``. File tidak ada -> {}."""
    file_path = Path(path)
    if not file_path.is_file():
        return {}
    try:
        data = json.loads(file_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ScriptParseError(f"Leksikon '{file_path}' tidak valid: {exc}") from exc
    if not isinstance(data, dict):
        raise ScriptParseError(f"Leksikon '{file_path}' harus berupa objek JSON {{\"kata\": \"pelafalan\"}}.")
    lexicon: dict[str, str] = {}
    for key, value in data.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ScriptParseError(f"Leksikon '{file_path}': kunci dan nilai harus string (masalah di {key!r}).")
        if key.strip():
            lexicon[key.strip()] = value.strip()
    return lexicon


def format_preview(result: ParseResult) -> str:
    """Pratinjau hasil parsing yang mudah dibaca (dipakai ``client_local.py --preview``)."""
    lines: list[str] = []
    for seg in result.segments:
        if not seg.text:
            lines.append(f"[{seg.index:02d}] (hening) jeda {seg.pause_after:.2f} s")
            continue
        who = f" suara={seg.speaker}" if seg.speaker is not None else ""
        lines.append(
            f"[{seg.index:02d}] emosi={seg.emotion}{who} | {len(seg.chunks)} chunk | jeda setelah {seg.pause_after:.2f} s"
        )
        lines.append(f"     asli : {_shorten(seg.raw_text, 160)}")
        for number, chunk in enumerate(seg.chunks, start=1):
            tail = f"  (+jeda {chunk.pause_after:.2f} s)" if chunk.pause_after else ""
            lines.append(f"     tts{number:>2}: {chunk.text}{tail}")
    estimate = result.total_chars / 14.0 + result.total_pause
    lines.append("")
    lines.append(
        f"Total: {len(result.segments)} segmen, {result.chunk_count} chunk, {result.total_chars} karakter, "
        f"total jeda {result.total_pause:.1f} s, estimasi durasi ±{estimate / 60.0:.1f} menit"
    )
    if result.warnings:
        lines.append("Peringatan:")
        lines.extend(f"  - {warning}" for warning in result.warnings)
    return "\n".join(lines)
