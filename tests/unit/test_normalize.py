from __future__ import annotations

from bayyina.ingestion.normalize import detect_language, display_text, search_text


def test_display_text_keeps_diacritics_and_drops_noise() -> None:
    raw = "الإيجَارُ  رقم ١٢٣\u200f\r\n\r\n\r\nالبند"
    cleaned = display_text(raw)
    assert "َ" in cleaned
    assert "\u200f" not in cleaned
    assert "\n\n\n" not in cleaned


def test_search_text_folds_arabic_variants() -> None:
    assert search_text("الإيجَار") == "الايجار"
    assert search_text("مستشفى") == "مستشفي"
    assert search_text("مدرسة") == "مدرسه"
    assert search_text("١٢٣٤") == "1234"


def test_search_text_lowercases_latin() -> None:
    assert search_text("Lease TERM") == "lease term"


def test_detect_language() -> None:
    assert detect_language("هذا عقد إيجار مكتوب بالعربية") == "ar"
    assert detect_language("This is a lease agreement in English") == "en"
    assert detect_language("عقد Lease agreement مختلط") == "mixed"
    assert detect_language("12345") == "unknown"


# Real text, taken from page 1 of the Egyptian Ministry of Manpower labour law PDF
# (law-12-2003.pdf): positional glyphs from Arabic Presentation Forms-B, not base letters.
PRESENTATION_FORM_PAGE = (
    "1 \n \n ﻗﺎﻧﻭﻥ ﺭﻗﻡ12\n  ﻟﺳﻧﺔ2003\n \nﺑﺈﺻﺩﺍﺭ ﻗﺎﻧﻭﻥ ﺍﻟﻌﻣﻝ \n \n \nﺑﺎﺳﻡ ﺍﻟﺷﻌﺏ \nﺭﺋﻳﺱ ﺍﻟﺟﻣﻬﻭﺭﻳﺔ"
)
LATIN_FOOTER = "\nalamiria.com/ar-eg/archiving-service/Pages/decision-details.aspx\nPage 1 of 49\n"


def test_presentation_forms_fold_to_base_letters() -> None:
    """NFKC is what turns the glyphs a PDF stores into the letters a reader sees."""
    assert display_text("ﻗﺎﻧﻭﻥ ﺭﻗﻡ") == "قانون رقم"
    folded = display_text(PRESENTATION_FORM_PAGE)
    assert "قانون" in folded
    assert not any(0xFB50 <= ord(character) <= 0xFEFF for character in folded)


def test_presentation_form_arabic_is_detected_as_arabic() -> None:
    assert detect_language(PRESENTATION_FORM_PAGE) == "ar"


def test_a_latin_footer_does_not_make_a_presentation_form_page_english() -> None:
    """The reported symptom: 27 Arabic pages tagged `en` because of a Latin footer.

    A real page carries 1200 to 2700 characters, so this repeats the real page to that size.
    The shorter line is checked too: a handful of glyphs plus a footer may come out `mixed`,
    which is honest, but it must never come out `en`.
    """
    page = (PRESENTATION_FORM_PAGE + "\n") * 12
    assert detect_language(page + LATIN_FOOTER) == "ar"
    assert detect_language(PRESENTATION_FORM_PAGE + LATIN_FOOTER) != "en"


def test_mostly_arabic_with_a_little_latin_is_still_arabic() -> None:
    assert detect_language("عقد إيجار شقة سكنية بين الطرفين Lease") == "ar"
