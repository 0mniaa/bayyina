# Bayyina API image. Built for a normal machine; the development host used for this
# project has no container runtime, so this image is not exercised by the test suite.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      tesseract-ocr tesseract-ocr-ara tesseract-ocr-eng \
      ghostscript qpdf curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml README.md ./
COPY requirements.lock ./
RUN uv pip install --system -r requirements.lock

COPY src ./src
COPY scripts ./scripts
RUN uv pip install --system --no-deps -e .

ENV BAYYINA_DATABASE__PATH=/data/bayyina.db \
    BAYYINA_STORAGE__ROOT=/data/storage \
    BAYYINA_STORAGE__ROOT=/data/storage \
    BAYYINA_OCR__TESSDATA_DIR=/usr/share/tesseract-ocr/5/tessdata \
    BAYYINA_VECTORSTORE__URL=http://qdrant:6333

VOLUME ["/data", "/app/models"]
EXPOSE 8000
CMD ["uvicorn", "bayyina.main:app", "--host", "0.0.0.0", "--port", "8000"]
