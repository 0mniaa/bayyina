from __future__ import annotations

from bayyina.rag.citations import extract_markers, normalize_markers, strip_invalid, validate_citations


def test_extracts_single_and_grouped_markers() -> None:
    assert extract_markers("نص [1] ثم [2, 3] ثم [1]") == [1, 2, 3]


def test_valid_and_invalid_are_separated() -> None:
    report = validate_citations("see [1] and [7]", source_count=3)
    assert report.valid == [1]
    assert report.invalid == [7]
    assert report.all_valid is False


def test_no_citations_is_reported() -> None:
    report = validate_citations("an answer with no sources", source_count=3)
    assert report.has_citations is False
    assert report.all_valid is False


def test_invalid_markers_are_stripped_and_valid_ones_kept() -> None:
    cleaned = strip_invalid("claim one [1], claim two [9], claim three [2, 9]", source_count=2)
    assert "[1]" in cleaned
    assert "[2]" in cleaned
    assert "[9]" not in cleaned
    assert "claim two , claim three" in cleaned.replace("  ", " ")


def test_zero_and_negative_are_invalid() -> None:
    report = validate_citations("a [0] b [-1]", source_count=2)
    assert report.invalid == [0]


def test_normalize_markers_folds_fullwidth_brackets() -> None:
    """Measured: the English answer came back with a fullwidth 【1】 and no citation was seen."""
    text = "The fee may not exceed EGP 2,000,000【1】."
    assert normalize_markers(text) == "The fee may not exceed EGP 2,000,000[1]."
    assert extract_markers(text) == [1]


def test_normalize_markers_folds_arabic_indic_digits() -> None:
    assert normalize_markers("المادة ٣١ [١، ٢]") == "المادة ٣١ [1, 2]"
    assert extract_markers("المادة ٣١ [١]") == [1]


def test_normalize_markers_leaves_prose_numbers_alone() -> None:
    """Only digits inside a marker are touched: a figure in the answer keeps its script."""
    text = "خلال ٦ أيام عمل [١]"
    assert normalize_markers(text) == "خلال ٦ أيام عمل [1]"


def test_strip_invalid_returns_normalized_text() -> None:
    assert strip_invalid("answer 【1】 and 【7】", 3) == "answer [1] and "
