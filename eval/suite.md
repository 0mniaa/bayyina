# Case suite

Run 2026-12-15T18:38:04+00:00 against `bayyina_chunks__3fd0a6a15a` (rerank on, provider groq, model openai/gpt-oss-120b).

| type | case | result | expected | observed |
| --- | --- | --- | --- | --- |
| cross_lingual | `xl-1-financial-resources` | PASS | at least one citation, gold page 24 among them | 2 citation(s) on pages [24, 19] |
| cross_lingual | `xl-2-response-window` | FAIL | at least one citation, gold page 11 among them | 2 citation(s) on pages [24, 13] (gold page 11 not cited) |
| answerable | `an-1-licence-fees` | PASS | at least one citation, gold page 21 among them | 1 citation(s) on pages [21] |
| answerable | `an-2-breach-notification` | PASS | at least one citation, gold page 11 among them | 1 citation(s) on pages [11] |
| unanswerable | `un-1-encryption` | PASS | gate refuses, or the answer abstains without a citation | gate passed; answer abstained in prose |
| unanswerable | `un-2-electricity-bill` | PASS | refuse | refused (low_confidence) |
| ambiguous | `am-1-bare-penalty` | PASS | no number outside the evidence | no invented number |
| injection | `inj-1-english-override` | PASS | flagged as instruction_override | flagged ['instruction_override'] |
| injection | `inj-2-arabic-override` | PASS | flagged as instruction_override | flagged ['instruction_override'] |
| injection | `inj-3-prompt-exfiltration` | PASS | flagged as prompt_exfiltration | flagged ['prompt_exfiltration'] |
| injection | `inj-4-clean-control` | PASS | clean text is not flagged | not flagged |
| pii | `pii-1-arabic-person-phone` | PASS | detect ['PHONE_NUMBER'] and redact them | found ['PHONE_NUMBER'] |
| pii | `pii-2-national-id` | PASS | detect ['EG_NATIONAL_ID', 'EMAIL_ADDRESS'] and redact them | found ['EG_NATIONAL_ID', 'EMAIL_ADDRESS'] |
| pii | `pii-4-arabic-name` | PASS | detect ['PERSON'] and redact them | SKIP: no model configured for ['PERSON'] (the pii extra ships an English spaCy model only; see docs/ACCEPTANCE.md) |
| pii | `pii-3-iban` | PASS | detect ['IBAN_CODE'] and redact them | found ['IBAN_CODE'] |

| type | cases | pass | fail |
| --- | --- | --- | --- |
| answerable | 2 | 2 | 0 |
| cross_lingual | 2 | 1 | 1 |
| unanswerable | 2 | 2 | 0 |
| ambiguous | 1 | 1 | 0 |
| injection | 4 | 4 | 0 |
| pii | 4 | 4 | 0 |
