"""Measured Presidio behaviour on Arabic, and what the custom recognisers add."""

from __future__ import annotations

import pytest

from bayyina.security.pii import PIIRedactor, build_analyzer

ARABIC_TEXT = (
    "اتصل بأحمد محمود على +201001234567 أو 01001234567. "
    "البريد ahmed.mahmoud@example.com والرقم القومي 29801011234567. "
    "بطاقة 4111 1111 1111 1111."
)
ARABIC_INDIC_TEXT = "هاتف ٠١٠٠١٢٣٤٥٦٧ وبطاقة ٤١١١١١١١١١١١١١١١."
ENGLISH_TEXT = "Call Ahmed on +20 100 123 4567 or email ahmed@example.com."


@pytest.fixture(scope="module")
def redactor() -> PIIRedactor:
    return PIIRedactor(build_analyzer())


def test_english_entities_are_found(redactor: PIIRedactor) -> None:
    kinds = {entity.entity_type for entity in redactor.analyze(ENGLISH_TEXT)}
    assert "EMAIL_ADDRESS" in kinds
    assert "PHONE_NUMBER" in kinds


def test_arabic_email_card_phones_and_national_id_are_found(redactor: PIIRedactor) -> None:
    kinds = {entity.entity_type for entity in redactor.analyze(ARABIC_TEXT)}
    assert "EMAIL_ADDRESS" in kinds
    assert "CREDIT_CARD" in kinds
    assert "PHONE_NUMBER" in kinds
    assert "EG_NATIONAL_ID" in kinds


def test_arabic_indic_digits_are_handled(redactor: PIIRedactor) -> None:
    kinds = {entity.entity_type for entity in redactor.analyze(ARABIC_INDIC_TEXT)}
    assert "PHONE_NUMBER" in kinds, "٠١٠٠١٢٣٤٥٦٧ must be caught after digit transliteration"
    assert "CREDIT_CARD" in kinds


def test_known_gap_arabic_person_names_are_not_detected(redactor: PIIRedactor) -> None:
    # documented limitation: no Arabic NER model is bundled, so names are missed
    entities = redactor.analyze("أحمد محمود السيد يسكن في الإسكندرية.")
    assert "PERSON" not in {entity.entity_type for entity in entities}


def test_redaction_replaces_spans_and_keeps_the_rest(redactor: PIIRedactor) -> None:
    redacted, entities = redactor.redact(ENGLISH_TEXT)
    assert entities
    assert "ahmed@example.com" not in redacted
    assert "<EMAIL_ADDRESS>" in redacted
    assert redacted.startswith("Call Ahmed on")


def test_plain_document_text_is_untouched(redactor: PIIRedactor) -> None:
    text = "يلتزم المستأجر بإخطار المالك كتابة قبل ستين يوما من عدم التجديد."
    redacted, entities = redactor.redact(text)
    assert entities == []
    assert redacted == text
