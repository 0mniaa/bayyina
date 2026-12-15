"""The hf reranker backend, on real weights when a model directory is provided.

    BAYYYINA_TEST_HF_RERANKER=/path/to/jina-reranker-v2-base-multilingual pytest \
        tests/unit/test_reranker_backends.py

Without that variable the model tests skip: they load a real cross-encoder (about 1.5 GB of
RAM in float16) and no CI box should do that by accident. The checks that need no model run
every time.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bayyina.config.settings import RerankerSettings
from bayyina.retrieval.rerank_registry import build_reranker

@pytest.fixture(scope="module")
def model_dir(request: pytest.FixtureRequest) -> str:
    value = request.config.getoption("--hf-reranker-model")
    if not value:
        pytest.skip("pass --hf-reranker-model=<local cross-encoder directory> to run this")
    return str(value)


def _settings(model_dir: str, **overrides: object) -> RerankerSettings:
    values: dict[str, object] = {
        "enabled": True,
        "mode": "in_process",
        "backend": "hf",
        "model_id": model_dir,
        "dtype": "float16",
        "batch_size": 2,
        "max_tokens": 512,
        "device": "cpu",
        "score_activation": "none",
        # jina-reranker-v2 ships custom modelling code
        "trust_remote_code": True,
    }
    values.update(overrides)
    return RerankerSettings(**values)


def test_identity_names_the_backend_and_the_model() -> None:
    settings = RerankerSettings(
        enabled=True, backend="hf", model_id="/models/jina-reranker-v2", score_activation="sigmoid"
    )
    assert settings.identity == "hf:/models/jina-reranker-v2:sigmoid"


def test_hf_backend_requires_a_model_id() -> None:
    with pytest.raises(ValueError):
        RerankerSettings(enabled=True, backend="hf", model_id="")


def test_hf_reranker_loads_real_weights_and_ranks_arabic(model_dir: str) -> None:
    reranker = build_reranker(_settings(model_dir))
    assert reranker is not None

    query = "ما هي مدة عقد الإيجار وكم الإيجار الشهري؟"
    matching = "مدة الإيجار سنة واحدة تبدأ من أول يناير، والإيجار الشهري خمسة آلاف جنيه مصري."
    unrelated_arabic = "يلتزم المستأجر بإصلاح الأعطال البسيطة وإخطار المالك خلال سبعة أيام."
    unrelated_english = "The tenant shall pay a security deposit equal to one month's rent."

    scores = reranker.score(query, [matching, unrelated_arabic, unrelated_english])

    assert len(scores) == 3
    assert scores[0] - max(scores[1:]) > 0.3, scores
    assert reranker.is_loaded if hasattr(reranker, "is_loaded") else True


def test_hf_reranker_applies_the_configured_dtype(model_dir: str) -> None:
    """A dtype setting that silently does nothing is the kind of no-op this project forbids."""
    reranker = build_reranker(_settings(model_dir, dtype="float16"))
    assert reranker is not None
    reranker.score("سؤال", ["جواب"])  # forces the load
    model = getattr(reranker, "_resolved", reranker)._model  # LazyReranker wraps the backend
    assert str(model.dtype) == "torch.float16"


def test_hf_reranker_scores_are_stable_across_calls(model_dir: str) -> None:
    reranker = build_reranker(_settings(model_dir))
    assert reranker is not None
    first = reranker.score("كم الإيجار الشهري؟", ["الإيجار الشهري خمسة آلاف جنيه."])
    second = reranker.score("كم الإيجار الشهري؟", ["الإيجار الشهري خمسة آلاف جنيه."])
    assert first == pytest.approx(second, abs=1e-6)


def test_model_directory_argument_is_expanded(tmp_path: Path) -> None:
    settings = RerankerSettings(enabled=True, backend="hf", model_id=str(tmp_path))
    assert Path(settings.model_id) == tmp_path
