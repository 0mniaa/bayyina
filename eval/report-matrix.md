# Retrieval evaluation matrix

Run: 2026-12-15T20:12:51+00:00
Embedder: hf Qwen/Qwen3-Embedding-0.6B
Reranker: onnx models\jina-reranker-v2
Chunks in the database: 55
Questions: 10 (9 answerable, 1 unanswerable)

```
configuration    recall@10  nDCG@10     MRR  page in top k   mean ms  abstained
-------------------------------------------------------------------------------
dense                 1.00    0.859   0.818           1.00    1957.1         no
hybrid                1.00    0.896   0.861           1.00     421.2         no
hybrid+rerank         1.00    0.959   0.944           1.00   28159.7         no
full                  1.00    0.959   0.944           1.00   23088.0         no
```

## Per question

### dense

| id | shape | gold page | top pages | recall | nDCG | MRR | refused | ms |
|---|---|---|---|---|---|---|---|---|
| q1-licence | direct article lookup | 10 | [13, 22, 21, 10, 5, 21, 7, 6, 10, 8] | 1 | 0.431 | 0.250 | False | 15800 |
| q2-fees | competing numbers | 21 | [21, 22, 23, 22, 5, 6, 21, 24, 27, 26] | 1 | 1.000 | 1.000 | False | 460 |
| q3-breach | deadline | 11 | [11, 11, 25, 12, 23, 24, 8, 20, 6, 26] | 1 | 1.000 | 1.000 | False | 398 |
| q4-licence-decision | deadline with a consequence | 22 | [22, 25, 23, 22, 24, 11, 20, 5, 20, 19] | 1 | 1.000 | 1.000 | False | 501 |
| q5-national-security | cross-article synthesis | 11 | [11, 3, 12, 23, 5, 8, 8, 20, 11, 18] | 1 | 1.000 | 1.000 | False | 432 |
| q6-exclusions | list of exclusions | 3 | [2, 2, 14, 13, 5, 7, 6, 4, 3, 10] | 1 | 0.301 | 0.111 | False | 432 |
| q7-rights | rights list | 6 | [6, 24, 6, 10, 12, 2, 4, 14, 13, 24] | 1 | 1.000 | 1.000 | False | 314 |
| q8-fine | penalty range | 25 | [25, 26, 26, 13, 10, 5, 4, 10, 6, 7] | 1 | 1.000 | 1.000 | False | 359 |
| q9-aggravated | aggravated penalty | 25 | [25, 26, 6, 26, 23, 25, 12, 11, 24, 24] | 1 | 1.000 | 1.000 | False | 394 |
| q10-unanswerable | not answerable from this document | None | [2, 4, 15, 10, 2, 3, 5, 7, 14, 8] | 0 | 0.000 | 0.000 | False | 481 |

### hybrid

| id | shape | gold page | top pages | recall | nDCG | MRR | refused | ms |
|---|---|---|---|---|---|---|---|---|
| q1-licence | direct article lookup | 10 | [13, 10, 8, 6, 22, 24, 10, 23, 25, 5] | 1 | 0.631 | 0.500 | False | 463 |
| q2-fees | competing numbers | 21 | [21, 22, 22, 21, 27, 23, 28, 5, 10, 6] | 1 | 1.000 | 1.000 | True | 399 |
| q3-breach | deadline | 11 | [11, 11, 12, 25, 23, 24, 3, 6, 5, 8] | 1 | 1.000 | 1.000 | False | 439 |
| q4-licence-decision | deadline with a consequence | 22 | [22, 23, 20, 22, 21, 25, 24, 10, 6, 6] | 1 | 1.000 | 1.000 | True | 439 |
| q5-national-security | cross-article synthesis | 11 | [11, 3, 8, 23, 5, 14, 12, 6, 5, 4] | 1 | 1.000 | 1.000 | True | 435 |
| q6-exclusions | list of exclusions | 3 | [2, 9, 2, 3, 21, 8, 9, 6, 15, 13] | 1 | 0.431 | 0.250 | False | 347 |
| q7-rights | rights list | 6 | [6, 6, 10, 24, 14, 12, 3, 9, 24, 4] | 1 | 1.000 | 1.000 | False | 391 |
| q8-fine | penalty range | 25 | [25, 26, 26, 13, 5, 4, 6, 10, 10, 2] | 1 | 1.000 | 1.000 | False | 455 |
| q9-aggravated | aggravated penalty | 25 | [25, 6, 26, 23, 25, 27, 28, 11, 3, 24] | 1 | 1.000 | 1.000 | False | 463 |
| q10-unanswerable | not answerable from this document | None | [10, 14, 14, 5, 9, 4, 5, 2, 12, 24] | 0 | 0.000 | 0.000 | False | 380 |

### hybrid+rerank

| id | shape | gold page | top pages | recall | nDCG | MRR | refused | ms |
|---|---|---|---|---|---|---|---|---|
| q1-licence | direct article lookup | 10 | [10, 13, 22, 21, 23, 6, 5, 5, 8, 22] | 1 | 1.000 | 1.000 | False | 27973 |
| q2-fees | competing numbers | 21 | [21, 27, 22, 23, 22, 21, 5, 6, 6, 17] | 1 | 1.000 | 1.000 | False | 15878 |
| q3-breach | deadline | 11 | [11, 11, 3, 25, 23, 6, 24, 12, 13, 8] | 1 | 1.000 | 1.000 | False | 28811 |
| q4-licence-decision | deadline with a consequence | 22 | [22, 25, 23, 22, 24, 6, 15, 20, 5, 13] | 1 | 1.000 | 1.000 | False | 28966 |
| q5-national-security | cross-article synthesis | 11 | [11, 3, 12, 23, 8, 14, 11, 6, 13, 22] | 1 | 1.000 | 1.000 | False | 29668 |
| q6-exclusions | list of exclusions | 3 | [2, 3, 6, 3, 13, 5, 2, 9, 26, 26] | 1 | 0.631 | 0.500 | False | 29512 |
| q7-rights | rights list | 6 | [6, 4, 6, 12, 24, 14, 2, 26, 15, 9] | 1 | 1.000 | 1.000 | False | 28452 |
| q8-fine | penalty range | 25 | [25, 26, 26, 13, 6, 2, 5, 9, 23, 4] | 1 | 1.000 | 1.000 | False | 31631 |
| q9-aggravated | aggravated penalty | 25 | [25, 26, 26, 24, 28, 11, 5, 27, 6, 25] | 1 | 1.000 | 1.000 | False | 31526 |
| q10-unanswerable | not answerable from this document | None | [2, 4, 6, 14, 15, 14, 10, 9, 7, 2] | 0 | 0.000 | 0.000 | False | 29180 |

### full

| id | shape | gold page | top pages | recall | nDCG | MRR | refused | ms |
|---|---|---|---|---|---|---|---|---|
| q1-licence | direct article lookup | 10 | [10, 13, 23, 6, 8, 5, 24, 5, 27, 4] | 1 | 1.000 | 1.000 | False | 15935 |
| q2-fees | competing numbers | 21 | [21, 27, 22, 22, 23, 21, 26, 5, 6, 26] | 1 | 1.000 | 1.000 | False | 16800 |
| q3-breach | deadline | 11 | [11, 11, 3, 25, 23, 6, 12, 24, 9, 13] | 1 | 1.000 | 1.000 | False | 28554 |
| q4-licence-decision | deadline with a consequence | 22 | [22, 25, 5, 23, 22, 24, 11, 20, 19, 6] | 1 | 1.000 | 1.000 | False | 17013 |
| q5-national-security | cross-article synthesis | 11 | [11, 3, 12, 23, 14, 11, 6, 13, 8, 8] | 1 | 1.000 | 1.000 | False | 21044 |
| q6-exclusions | list of exclusions | 3 | [2, 3, 14, 4, 3, 6, 13, 14, 9, 2] | 1 | 0.631 | 0.500 | False | 16353 |
| q7-rights | rights list | 6 | [6, 6, 4, 2, 14, 12, 24, 13, 15, 9] | 1 | 1.000 | 1.000 | False | 19347 |
| q8-fine | penalty range | 25 | [25, 26, 26, 13, 6, 5, 2, 23, 9, 3] | 1 | 1.000 | 1.000 | False | 33624 |
| q9-aggravated | aggravated penalty | 25 | [25, 26, 26, 24, 28, 11, 5, 27, 6, 25] | 1 | 1.000 | 1.000 | False | 33622 |
| q10-unanswerable | not answerable from this document | None | [2, 4, 6, 8, 14, 14, 15, 13, 5, 10] | 0 | 0.000 | 0.000 | False | 28586 |

## Case suite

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

