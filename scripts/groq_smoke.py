"""Download the ONNX models and OCR language data this project runs on.

Everything lands under models/ so the application never downloads anything at runtime.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

EMBEDDINGS = {
    "repo": "Xenova/bge-m3",
    "target": MODELS / "bge-m3-onnx",
    "files": {
        "onnx/model_int8.onnx": "model_int8.onnx",
        "tokenizer.json": "tokenizer.json",
        "tokenizer_config.json": "tokenizer_config.json",
        "special_tokens_map.json": "special_tokens_map.json",
        "config.json": "config.json",
    },
}

RERANKER = {
    "repo": "jinaai/jina-reranker-v2-base-multilingual",
    "target": MODELS / "jina-reranker-v2",
    "files": {
        "onnx/model_int8.onnx": "model_int8.onnx",
        "tokenizer.json": "tokenizer.json",
        "tokenizer_config.json": "tokenizer_config.json",
        "special_tokens_map.json": "special_tokens_map.json",
        "config.json": "config.json",
    },
}

TESSDATA_BASE = "https://github.com/tesseract-ocr/tessdata_fast/raw/main"
TESSDATA_FILES = ["ara.traineddata", "eng.traineddata", "osd.traineddata"]


def _download(spec: dict, *, force: bool = False) -> None:
    target: Path = spec["target"]
    target.mkdir(parents=True, exist_ok=True)
    for remote, local in spec["files"].items():
        destination = target / local
        if destination.exists() and not force:
            print(f"  have {destination.relative_to(ROOT)}")
            continue
        print(f"  fetch {spec['repo']}/{remote}")
        hf_hub_download(
            repo_id=spec["repo"],
            filename=remote,
            local_dir=str(target),
        )
        downloaded = target / remote
        if downloaded != destination and downloaded.exists():
            downloaded.replace(destination)


def _fetch_tessdata() -> None:
    import urllib.request

    target = MODELS / "tessdata"
    target.mkdir(parents=True, exist_ok=True)
    for name in TESSDATA_FILES:
        destination = target / name
        if destination.exists():
            print(f"  have models/tessdata/{name}")
            continue
        print(f"  fetch tessdata/{name}")
        urllib.request.urlretrieve(f"{TESSDATA_BASE}/{name}", destination)

    # ocrmypdf needs tesseract's configs directory inside TESSDATA_PREFIX
    configs = target / "configs"
    if configs.exists():
        print("  have models/tessdata/configs")
        return
    for candidate in Path("/usr/share").glob("tesseract-ocr/*/tessdata/configs"):
        shutil.copytree(candidate, configs)
        pdf_font = candidate.parent / "pdf.ttf"
        if pdf_font.exists():
            shutil.copy2(pdf_font, target / "pdf.ttf")
        print(f"  copied {candidate}")
        return
    print("  warning: tesseract configs directory not found; ocrmypdf will need it")


def _configured() -> list[str]:
    """Which downloads this configuration actually needs.

    The reranker used to be downloaded unconditionally, which made this script the documented
    fix for a missing reranker even on a machine whose embeddings come from a HF cache and
    whose reranker is switched off. It is now driven by the settings: nothing is downloaded
    for a model the application is not configured to load.
    """
    needed: list[str] = []
    try:
        from bayyina.config.settings import Settings

        settings = Settings()
    except Exception as exc:  # settings need an API key in production; fall back to everything
        print(f"  could not read settings ({exc}); fetching everything")
        return ["embeddings", "reranker", "ocr"]
    if settings.embeddings.backend == "onnx":
        needed.append("embeddings")
    else:
        print(f"  skipping embeddings: backend is {settings.embeddings.backend}, not onnx")
    if settings.reranker.enabled and settings.reranker.backend == "onnx":
        needed.append("reranker")
    else:
        reason = "disabled" if not settings.reranker.enabled else f"backend {settings.reranker.backend}"
        print(f"  skipping reranker: {reason}")
    needed.append("ocr")
    return needed


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Fetch the models this configuration uses")
    parser.add_argument("--only", default="", help="comma list of embeddings,reranker,ocr")
    parser.add_argument("--all", action="store_true", help="fetch every model regardless of settings")
    arguments = parser.parse_args(argv)

    if arguments.all:
        wanted = ["embeddings", "reranker", "ocr"]
    elif arguments.only:
        wanted = [part.strip() for part in arguments.only.split(",") if part.strip()]
    else:
        wanted = _configured()
    unknown = [name for name in wanted if name not in {"embeddings", "reranker", "ocr"}]
    if unknown:
        parser.error(f"unknown target(s): {unknown}")

    if "embeddings" in wanted:
        print("embeddings:")
        _download(EMBEDDINGS)
    if "reranker" in wanted:
        print("reranker:")
        _download(RERANKER)
    if "ocr" in wanted:
        print("ocr language data:")
        _fetch_tessdata()
    total = sum(path.stat().st_size for path in MODELS.rglob("*") if path.is_file())
    print(f"models ready under {MODELS} ({total / 1_000_000:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
