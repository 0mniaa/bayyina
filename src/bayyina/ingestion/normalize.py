"""Text normalisation for Arabic and English.

Two different outputs are kept on purpose:

* display text keeps the author's characters (diacritics included) because that is
  what a user must see when a citation opens the source page;
* search text is folded for matching and embedding: diacritics, tatweel and alef
  variants removed, Arabic-Indic digits mapped to ASCII, Latin lowercased.

Folding search text is what makes "الإيجار" match "الايجار" and "إيجار".
"""

from __future__ import annotations

import re
import statistics
import unicodedata

_ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u08D3-\u08E1]")
_FORMAT_CHARS = re.compile(r"[\u200B-\u200F\u202A-\u202E\u2066-\u2069\uFEFF]")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
_SPACES = re.compile(r"[ \t\u00A0\u2000-\u200A]+")
_BLANK_LINES = re.compile(r"\n{3,}")
# Arabic arrives in two shapes from real PDFs. Base letters (0600-06FF, 0750-077F) are what
# typing produces; Arabic Presentation Forms A (FB50-FDFF) and B (FE70-FEFF) are positional
# glyphs, which is what Egyptian government PDFs and many scans actually carry: in the
# Ministry of Manpower labour law PDF measured for this change, 79,618 of 80,490 Arabic code
# points were presentation forms. Counting only base letters therefore reported a fully
# Arabic document as English as soon as a Latin footer was present.
_ARABIC_LETTERS = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
_LATIN_LETTERS = re.compile(r"[A-Za-z]")

_ARABIC_TO_ASCII_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_PERSIAN_TO_ASCII_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")
_LETTER_FOLD = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ئ": "ي",
        "ؤ": "و",
        "ة": "ه",
        "ﻻ": "لا",
        "ﻷ": "لا",
        "ﻹ": "لا",
    }
)


def reflow_lines(text: str) -> str:
    """Undo word-per-line text layers.

    Some OCR engines write one word per line (tesseract through ocrmypdf does this for
    Arabic). A page whose median line is a handful of characters is that case, not a
    poem: joining it back into one paragraph is what makes the citation readable.
    """
    lines = [line for line in text.split("\n") if line.strip()]
    if len(lines) < 5:
        return text
    if statistics.median(len(line.strip()) for line in lines) >= 16:
        return text
    return " ".join(line.strip() for line in lines)


def display_text(raw: str) -> str:
    """Canonical display form: compatible characters, real spaces, no control noise."""
    text = unicodedata.normalize("NFKC", raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub(" ", text)
    text = _FORMAT_CHARS.sub("", text)
    text = text.replace("\u0640", "")  # tatweel is decoration, not content
    text = _SPACES.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _BLANK_LINES.sub("\n\n", text)
    return text.strip()


def search_text(display: str) -> str:
    """Folded form used for embeddings and BM25 terms."""
    text = unicodedata.normalize("NFKC", display)
    text = _ARABIC_DIACRITICS.sub("", text)
    text = _FORMAT_CHARS.sub("", text)
    text = text.replace("\u0640", "")
    text = text.translate(_LETTER_FOLD)
    text = text.translate(_ARABIC_TO_ASCII_DIGITS).translate(_PERSIAN_TO_ASCII_DIGITS)
    text = text.lower()
    text = _SPACES.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return text.strip()


def detect_language(text: str) -> str:
    """Coarse document language: ar, en, or mixed. Enough to tag and to filter.

    The text is NFKC-normalised first so that presentation-form glyphs are counted as the
    letters they represent. Without that, a page of "ﻗﺎﻧﻭﻥ" scored as no Arabic at all and a
    single Latin footer line was enough to tag the whole document English.
    """
    text = unicodedata.normalize("NFKC", text)
    arabic = len(_ARABIC_LETTERS.findall(text))
    latin = len(_LATIN_LETTERS.findall(text))
    total = arabic + latin
    if total == 0:
        return "unknown"
    ratio = arabic / total
    if ratio >= 0.6:
        return "ar"
    if ratio <= 0.1:
        return "en"
    return "mixed"
