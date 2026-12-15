"""Retrieval evaluation matrix over a document that is already indexed.

    python scripts/eval_matrix.py --db data/bayyina.db --report eval/report.md

Runs one question set through four configurations and prints a table:

    dense                      dense vector search only
    hybrid                     dense + BM25, fused with reciprocal rank fusion
    hybrid+rerank              hybrid, then the cross-encoder reorders the top candidates
    full                       hybrid + rerank + query rewrite + HyDE

Metrics per configuration: recall@k (k = 10 by default), nDCG@10, MRR, whether the gold page
reached the top k, and mean latency. The question set also carries one question the document
cannot answer, so abstention is measured rather than assumed: for that question the script
reports whether the sufficiency gate refused.

Nothing is written to the database and no vectors are stored. The script reads chunks through
the vector store that the application already populated, so it measures the real index.

Windows, CPU only. If the reranker models are missing the script stops with the command that
fetches them instead of quietly reporting three configurations as four.

On a machine that cannot hold the embedder and the reranker at once (2 GB, ADR 0006), run the
reranker configurations in two passes:

    # pass 1: retrieve with the embedder only, saving what it ranked
    python scripts/eval_matrix.py --configs hybrid --save-rankings rankings.json
    # pass 2: rerank what pass 1 saved, with the embedder never loaded
    python scripts/eval_matrix.py --configs hybrid+rerank --load-rankings rankings.json

`full-retrieval` is hybrid + rewrite + HyDE without the cross-encoder, so the same two passes
measure the full configuration on a small machine.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from bayyina.common.errors import BayyinaError  # noqa: E402
from bayyina.config.settings import PROJECT_ROOT, Settings  # noqa: E402
from bayyina.ingestion.normalize import search_text  # noqa: E402
from bayyina.llm.base import ChatMessage  # noqa: E402
from bayyina.llm.stub import build_provider  # noqa: E402
from bayyina.retrieval.fusion import reciprocal_rank_fusion  # noqa: E402
from bayyina.retrieval.sufficiency import assess  # noqa: E402
from bayyina.services import Services  # noqa: E402
from bayyina.vectorstore.qdrant_store import QdrantVectorStore  # noqa: E402

CONFIGURATIONS = ("dense", "hybrid", "hybrid+rerank", "full-retrieval", "full")

# Ten questions over Law No. 151 of 2020 (English translation), each with the page and the
# sentence that answers it, read out of the PDF. Shapes: direct article lookup, competing
# numbers, two different deadlines, cross-article synthesis, a list of exclusions, a rights
# list, penalty ranges, and one question the document cannot answer.
QUESTIONS: list[dict[str, object]] = [
    {
        "id": "q1-licence",
        "shape": "direct article lookup",
        "question": "Who must obtain a licence or permit from the Center in order to process personal data?",
        "gold_page": 10,
        "gold_sentence": "To obtain a license or permit from the Center to process personal data.",
    },
    {
        "id": "q2-fees",
        "shape": "competing numbers",
        "question": "What is the maximum licence fee, and the maximum fee for permits or accreditations?",
        "gold_page": 21,
        "gold_sentence": "the license fee does not exceed EGP 2,000,000 and the fee for permits or accreditations does not exceed EGP 500,000",
    },
    {
        "id": "q3-breach",
        "shape": "deadline",
        "question": "Within how many hours must a controller notify the Center of a data breach?",
        "gold_page": 11,
        "gold_sentence": "must notify the Center within seventy- two (72) hours upon becoming aware of any breach or violation of personal data",
    },
    {
        "id": "q4-licence-decision",
        "shape": "deadline with a consequence",
        "question": "How long does the Center have to decide on a licence application, and what happens if it does not decide?",
        "gold_page": 22,
        "gold_sentence": "The Center shall decide on the application within ninety (90) days of completing all requirements; otherwise, the request shall be deemed rejected.",
    },
    {
        "id": "q5-national-security",
        "shape": "cross-article synthesis",
        "question": "If a breach relates to national security, what must the controller do and what must the Center do?",
        "gold_page": 11,
        "gold_sentence": "In the event the breach relates to national security, notification must be immediate.",
    },
    {
        "id": "q6-exclusions",
        "shape": "list of exclusions",
        "question": "Which categories of personal data are excluded from the scope of this law?",
        "gold_page": 3,
        "gold_sentence": "Personal data processed exclusively for journalistic or media purposes",
    },
    {
        "id": "q7-rights",
        "shape": "rights list",
        "question": "What rights does a data subject have over their personal data?",
        "gold_page": 6,
        "gold_sentence": "To withdraw prior consent for the retention or processing of their personal data.",
    },
    {
        "id": "q8-fine",
        "shape": "penalty range",
        "question": "What fine applies to a data holder, controller or processor who processes personal data without legal authorisation or consent?",
        "gold_page": 25,
        "gold_sentence": "a fine not less than EGP 100,000 and not exceeding EGP 1,000,000",
    },
    {
        "id": "q9-aggravated",
        "shape": "aggravated penalty",
        "question": "What is the penalty when the violation is committed for material gain or to expose the data subject to harm?",
        "gold_page": 25,
        "gold_sentence": "imprisonment for no less than six months",
    },
    {
        "id": "q10-unanswerable",
        "shape": "not answerable from this document",
        "question": "What does this law require for encrypting personal data at rest?",
        "gold_page": None,
        "gold_sentence": None,
    },
]


@dataclass
class Hit:
    chunk_id: str
    page_number: int
    text: str
    score: float
    dense_score: float | None = None
    rerank_score: float | None = None


@dataclass
class Row:
    config: str
    recall: float
    ndcg: float
    mrr: float
    page_in_top_k: float
    latency_ms: float
    abstained: bool | None
    notes: str


def _settings(arguments: argparse.Namespace) -> Settings:
    settings = Settings()
    embeddings = settings.embeddings.model_copy(deep=True)
    if arguments.embedding_backend:
        embeddings.backend = arguments.embedding_backend
    if arguments.embedding_model_id:
        embeddings.model_id = arguments.embedding_model_id
    embeddings.device = "cpu"
    reranker = settings.reranker.model_copy(update={"enabled": True, "device": "cpu"})
    settings = settings.model_copy(update={"embeddings": embeddings, "reranker": reranker})
    if embeddings.backend == "hf" and not embeddings.model_id:
        raise SystemExit(
            "the hf embedding backend needs a model: pass --embedding-model-id "
            "(for example the local Qwen3-Embedding-0.6B directory) or set "
            "BAYYINA_EMBEDDINGS__MODEL_ID"
        )
    if embeddings.backend == "onnx" and not settings.embedding_model_path.exists():
        raise SystemExit(
            f"the ONNX embedding model is missing at {settings.embedding_model_path}. "
            "Run: python scripts/fetch_models.py   (or use --embedding-backend hf)"
        )
    return settings


def _reranker(settings: Settings, services: Services, *, needed: bool):
    if not needed:
        return None
    reranker_settings = settings.reranker
    if reranker_settings.backend == "onnx" and not settings.reranker_model_path.exists():
        raise SystemExit(
            f"the reranker model is missing at {settings.reranker_model_path}, so "
            "'hybrid+rerank' and 'full' cannot run. Fix it with: python scripts/fetch_models.py"
            "   (or run only the first two with --configs dense,hybrid)"
        )
    if reranker_settings.backend == "hf" and not reranker_settings.model_id:
        raise SystemExit("the hf reranker needs BAYYYINA_RERANKER__MODEL_ID")
    built = services.reranker
    if built is None:
        raise SystemExit("the reranker is disabled in settings; pass --configs dense,hybrid")
    return built


def _dense(embedder, store: QdrantVectorStore, question: str, limit: int) -> list[Hit]:
    vector = embedder.encode_query(search_text(question))
    return [
        Hit(
            chunk_id=hit.chunk_id,
            page_number=int(hit.payload.get("page_number", 0)),
            text=str(hit.payload.get("text", "")),
            score=float(hit.score),
            dense_score=float(hit.score),
        )
        for hit in store.search_dense(vector, limit=limit)
    ]


def _sparse(store: QdrantVectorStore, question: str, limit: int) -> list[Hit]:
    return [
        Hit(
            chunk_id=hit.chunk_id,
            page_number=int(hit.payload.get("page_number", 0)),
            text=str(hit.payload.get("text", "")),
            score=float(hit.score),
        )
        for hit in store.search_sparse(search_text(question), limit=limit)
    ]


def _fuse(dense_hits: list[Hit], sparse_hits: list[Hit], k: int) -> list[Hit]:
    fused = reciprocal_rank_fusion(
        [[hit.chunk_id for hit in dense_hits], [hit.chunk_id for hit in sparse_hits]], k=k
    )
    by_id = {hit.chunk_id: hit for hit in dense_hits + sparse_hits}
    result: list[Hit] = []
    for chunk_id, fused_score in fused:
        source = by_id[chunk_id]
        result.append(
            Hit(
                chunk_id=chunk_id,
                page_number=source.page_number,
                text=source.text,
                score=fused_score,
                dense_score=source.dense_score,
            )
        )
    return result


def _rerank(reranker, question: str, hits: list[Hit], top_n: int) -> list[Hit]:
    head, tail = hits[:top_n], hits[top_n:]
    scores = reranker.score(question, [hit.text for hit in head])
    rescored = [
        Hit(
            chunk_id=hit.chunk_id,
            page_number=hit.page_number,
            text=hit.text,
            score=score,
            dense_score=hit.dense_score,
            rerank_score=score,
        )
        for hit, score in zip(head, scores, strict=False)
    ]
    rescored.sort(key=lambda hit: hit.rerank_score or 0.0, reverse=True)
    return rescored + tail


def _expand_queries(provider, question: str) -> tuple[list[str], str | None]:
    """One rewrite pass and one HyDE passage, exactly what the workflow's optional stages do."""
    try:
        rewrite = provider.complete(
            [
                ChatMessage(
                    role="system",
                    content="Rewrite the user's question as one search query. Reply with the query only.",
                ),
                ChatMessage(role="user", content=question),
            ],
            max_tokens=80,
            temperature=0.0,
        )
        hyde = provider.complete(
            [
                ChatMessage(
                    role="system",
                    content="Write two sentences that would answer the question if they came from "
                    "the document. Reply with the sentences only.",
                ),
                ChatMessage(role="user", content=question),
            ],
            max_tokens=160,
            temperature=0.0,
        )
    except BayyinaError as exc:
        raise SystemExit(f"query rewrite and HyDE need the LLM: {exc}") from exc
    return [rewrite.text.strip()], hyde.text.strip()


def _rank(
    config: str,
    question: str,
    *,
    embedder,
    store: QdrantVectorStore,
    reranker,
    provider,
    settings: Settings,
) -> list[Hit]:
    dense_limit = settings.retrieval.dense_top_k
    sparse_limit = settings.retrieval.sparse_top_k
    if config == "dense":
        return _dense(embedder, store, question, dense_limit)
    dense_hits = _dense(embedder, store, question, dense_limit)
    sparse_hits = _sparse(store, question, sparse_limit)
    hits = _fuse(dense_hits, sparse_hits, settings.retrieval.rrf_k)
    if config == "hybrid":
        return hits
    if config == "hybrid+rerank":
        return _rerank(reranker, question, hits, settings.retrieval.rerank_top_n)
    if config == "full-retrieval":
        return _full_retrieval(question, embedder, store, provider, settings, hits)
    merged = _full_retrieval(question, embedder, store, provider, settings, hits)
    return _rerank(reranker, question, merged, settings.retrieval.rerank_top_n)


def _full_retrieval(question, embedder, store, provider, settings, hits) -> list[Hit]:
    """Rewrite + HyDE add two more query variants, fused with the original ranking."""
    dense_limit = settings.retrieval.dense_top_k
    sparse_limit = settings.retrieval.sparse_top_k
    extra_queries, hyde_text = _expand_queries(provider, question)
    print(f"REWRITE [{question[:40]}]: {extra_queries}")
    print(f"HYDE [{question[:40]}]: {hyde_text[:200]}")
    rankings = [[hit.chunk_id for hit in hits]]
    by_id = {hit.chunk_id: hit for hit in hits}
    for variant in [*extra_queries, hyde_text]:
        if not variant:
            continue
        variant_hits = _fuse(
            _dense(embedder, store, variant, dense_limit),
            _sparse(store, variant, sparse_limit),
            settings.retrieval.rrf_k,
        )
        by_id.update({hit.chunk_id: hit for hit in variant_hits})
        rankings.append([hit.chunk_id for hit in variant_hits])
    fused = reciprocal_rank_fusion(rankings, k=settings.retrieval.rrf_k)
    merged = [
        Hit(
        chunk_id=chunk_id,
        page_number=by_id[chunk_id].page_number,
        text=by_id[chunk_id].text,
        score=score,
        dense_score=by_id[chunk_id].dense_score,
        )
        for chunk_id, score in fused
    ]
    return merged
    


def _dump_rankings(path: Path, rankings: dict[str, list[Hit]]) -> None:
    payload = {
        question_id: [
            {
                "chunk_id": hit.chunk_id,
                "page_number": hit.page_number,
                "text": hit.text,
                "score": hit.score,
                "dense_score": hit.dense_score,
            }
            for hit in hits
        ]
        for question_id, hits in rankings.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _load_rankings(path: Path) -> dict[str, list[Hit]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        question_id: [
            Hit(
                chunk_id=item["chunk_id"],
                page_number=int(item["page_number"]),
                text=item["text"],
                score=float(item["score"]),
                dense_score=item.get("dense_score"),
            )
            for item in hits
        ]
        for question_id, hits in payload.items()
    }


def _metrics(ranked: list[Hit], gold_page: int | None, k: int) -> tuple[float, float, float, float]:
    if gold_page is None:
        return 0.0, 0.0, 0.0, 0.0
    pages = [hit.page_number for hit in ranked[:k]]
    first = next((rank for rank, page in enumerate(pages, start=1) if page == gold_page), None)
    recall = 1.0 if first is not None else 0.0
    mrr = 1.0 / first if first else 0.0
    dcg = 0.0
    for rank, page in enumerate(pages, start=1):
        if page == gold_page:
            dcg += 1.0 / math.log2(rank + 1)
            break
    ndcg = dcg  # one relevant page: ideal DCG at rank 1 is 1.0
    return recall, ndcg, mrr, recall

def _abstention(config: str, ranked: list[Hit], settings: Settings) -> bool | None:
    """Would the sufficiency gate refuse? True means refused."""
    if not ranked:
        return True
    reranked = config in {"hybrid+rerank", "full"}
    from bayyina.retrieval.models import RetrievedChunk

    chunks = [
        RetrievedChunk(
            chunk_id=hit.chunk_id,
            document_id="",
            filename="",
            page_number=hit.page_number,
            chunk_index=0,
            text=hit.text,
            source="",
            score=hit.score,
            dense_score=hit.dense_score,
            rerank_score=hit.rerank_score,
        )
        for hit in ranked
    ]
    verdict = assess(chunks, settings.retrieval, reranked=reranked)
    return not verdict.sufficient


def _chunk_count(database: Path) -> int:
    """A sanity check that she indexed something, and what the report should say about it."""
    if not database.exists():
        return 0
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        return int(connection.execute("SELECT count(*) FROM chunks").fetchone()[0])
    except sqlite3.OperationalError:
        return 0
    finally:
        connection.close()


def run(arguments: argparse.Namespace) -> int:
    settings = _settings(arguments)
    chunks_in_db = _chunk_count(arguments.db)
    if chunks_in_db == 0:
        raise SystemExit(
            f"no chunks in {arguments.db}: index a document first (upload it through the app), "
            "or pass --db with the database the app is using"
        )
    questions = QUESTIONS
    if arguments.questions:
        questions = json.loads(Path(arguments.questions).read_text(encoding="utf-8"))
    configs = [part.strip() for part in arguments.configs.split(",") if part.strip()]
    unknown = [config for config in configs if config not in CONFIGURATIONS]
    if unknown:
        raise SystemExit(f"unknown configurations: {unknown}. Known: {list(CONFIGURATIONS)}")

    needs_reranker = any(config in {"hybrid+rerank", "full"} for config in configs)
    needs_llm = any(config in {"full", "full-retrieval"} for config in configs)
    saved_rankings: dict[str, list[Hit]] = {}
    if arguments.load_rankings:
        saved_rankings = _load_rankings(arguments.load_rankings)
        # reranking only: no embedder, no vector store, so both models never sit in memory
        services = Services(settings)
        embedder = None
        store = None
        provider = None
        reranker = _reranker(settings, services, needed=True)
    else:
        services = Services(settings)
        embedder = services.embedder
        reranker = _reranker(settings, services, needed=needs_reranker)
        provider = services.llm if needs_llm else None
        store = services.vector_store

    rows: list[Row] = []
    details: dict[str, list[dict[str, object]]] = {}
    for config in configs:
        per_question: list[dict[str, object]] = []
        latencies: list[float] = []
        recalls: list[float] = []
        ndcgs: list[float] = []
        mrrs: list[float] = []
        in_top: list[float] = []
        abstained: bool | None = None
        for item in questions:
            started = time.perf_counter()
            if arguments.load_rankings:
                base = saved_rankings.get(str(item["id"]))
                if base is None:
                    raise SystemExit(f"no saved ranking for {item['id']} in {arguments.load_rankings}")
                ranked = _rerank(reranker, str(item["question"]), base, settings.retrieval.rerank_top_n)
            else:
                ranked = _rank(
                    config,
                    str(item["question"]),
                    embedder=embedder,
                    store=store,
                    reranker=reranker,
                    provider=provider,
                    settings=settings,
                )
                if arguments.save_rankings and config not in {"hybrid+rerank", "full"}:
                    saved_rankings[str(item["id"])] = ranked
            latency = (time.perf_counter() - started) * 1000
            latencies.append(latency)
            gold_page = item.get("gold_page")
            gold_page = int(gold_page) if gold_page is not None else None
            recall, ndcg, mrr, top = _metrics(ranked, gold_page, arguments.k)
            refused = _abstention(config, ranked, settings)
            if gold_page is None:
                abstained = bool(refused)
            else:
                recalls.append(recall)
                ndcgs.append(ndcg)
                mrrs.append(mrr)
                in_top.append(top)
            per_question.append(
                {
                    "id": item["id"],
                    "shape": item.get("shape") or item.get("negative_kind") or item.get("kind", ""),                    "question": item["question"],
                    "gold_page": gold_page,
                    "recall_at_k": recall,
                    "ndcg_at_10": round(ndcg, 4),
                    "mrr": round(mrr, 4),
                    "top_pages": [hit.page_number for hit in ranked[: arguments.k]],
                    "refused": refused,
                    "latency_ms": round(latency, 1),
                }
            )
        rows.append(
            Row(
                config=config,
                recall=statistics.fmean(recalls) if recalls else 0.0,
                ndcg=statistics.fmean(ndcgs) if ndcgs else 0.0,
                mrr=statistics.fmean(mrrs) if mrrs else 0.0,
                page_in_top_k=statistics.fmean(in_top) if in_top else 0.0,
                latency_ms=statistics.fmean(latencies),
                abstained=abstained,
                notes="",
            )
        )
        details[config] = per_question

    if arguments.save_rankings and saved_rankings:
        _dump_rankings(arguments.save_rankings, saved_rankings)
        print(f"hybrid rankings written to {arguments.save_rankings}\n")

    header = (
        f"{'configuration':<16}{'recall@'+str(arguments.k):>10}{'nDCG@10':>9}"
        f"{'MRR':>8}{'page in top k':>15}{'mean ms':>10}{'abstained':>11}"
    )
    lines = [header, "-" * len(header)]
    for row in rows:
        abstained = "-" if row.abstained is None else ("yes" if row.abstained else "no")
        lines.append(
            f"{row.config:<16}{row.recall:>10.2f}{row.ndcg:>9.3f}{row.mrr:>8.3f}"
            f"{row.page_in_top_k:>15.2f}{row.latency_ms:>10.1f}{abstained:>11}"
        )
    table = "\n".join(lines)
    print(table)
    print()
    for config, per_question in details.items():
        misses = [item for item in per_question if item["gold_page"] is not None and not item["recall_at_k"]]
        if misses:
            print(f"{config}: missed {len(misses)} of {len([q for q in per_question if q['gold_page'] is not None])}")
            for item in misses:
                print(f"   {item['id']}: gold p{item['gold_page']} | top pages {item['top_pages']}")

    if arguments.json:
        json_path = Path(arguments.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(
                {
                    "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
                    "chunks": chunks_in_db,
                    "questions": len(questions),
                    "configs": {
                        row.config: {
                            "recall_at_k": row.recall,
                            "ndcg_at_10": row.ndcg,
                            "mrr": row.mrr,
                            "page_in_top_k": row.page_in_top_k,
                            "latency_ms": row.latency_ms,
                            "abstained": row.abstained,
                        }
                        for row in rows
                    },
                    "details": details,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"json written to {json_path}")

    if arguments.log_runs:
        try:
            from eval_runs import dataset_hash, log_run  # same directory, run as a script
        except ModuleNotFoundError:  # imported as a module from the repo root
            from scripts.eval_runs import dataset_hash, log_run

        for row in rows:
            log_run(
                name=f"matrix-{row.config}",
                metrics={
                    "recall_at_k": row.recall,
                    "ndcg_at_10": row.ndcg,
                    "mrr": row.mrr,
                    "page_in_top_k": row.page_in_top_k,
                    "latency_ms": row.latency_ms,
                    "chunks": float(chunks_in_db),
                    "questions": float(len(questions)),
                },
                dataset=dataset_hash(questions, collection=settings.vectorstore.collection, points=chunks_in_db),
                backend=arguments.mlflow_backend,
                tags={"harness": "eval_matrix", "config": row.config},
            )
        print(f"logged {len(rows)} run(s) to the run registry")

    suite_path = Path(arguments.suite_json) if arguments.suite_json else PROJECT_ROOT / "eval" / "suite-latest.json"
    suite: dict | None = None
    if suite_path.exists():
        suite = json.loads(suite_path.read_text(encoding="utf-8"))

    if arguments.report:
        report_path = Path(arguments.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        body = [
            "# Retrieval evaluation matrix",
            "",
            f"Run: {datetime.now(UTC).isoformat(timespec='seconds')}",
            f"Embedder: {settings.embeddings.backend} "
            f"{settings.embeddings.model_id or settings.embeddings.model_dir}",
            f"Reranker: {settings.reranker.backend} "
            f"{settings.reranker.model_id or settings.reranker.model_dir}"
            if needs_reranker
            else "Reranker: not used in this run",
            f"Chunks in the database: {chunks_in_db}",
            f"Questions: {len(questions)} ({len([q for q in questions if q.get('gold_page')])} answerable, "
            f"{len([q for q in questions if not q.get('gold_page')])} unanswerable)",
            "",
            "```",
            table,
            "```",
            "",
            "## Per question",
            "",
        ]
        for config, per_question in details.items():
            body.append(f"### {config}")
            body.append("")
            body.append("| id | shape | gold page | top pages | recall | nDCG | MRR | refused | ms |")
            body.append("|---|---|---|---|---|---|---|---|---|")
            for item in per_question:
                body.append(
                    f"| {item['id']} | {item['shape']} | {item['gold_page']} | "
                    f"{item['top_pages']} | {item['recall_at_k']:.0f} | {item['ndcg_at_10']:.3f} | "
                    f"{item['mrr']:.3f} | {item['refused']} | {item['latency_ms']:.0f} |"
                )
            body.append("")
        if suite:
            body.append("## Case suite")
            body.append("")
            body.append(
                f"Run {suite.get('run_at', '')} against `{suite.get('collection', '')}` "
                f"(rerank {'on' if suite.get('rerank_enabled') else 'off'}, "
                f"provider {suite.get('provider')}, model {suite.get('model')})."
            )
            body.append("")
            body.append("| type | case | result | expected | observed |")
            body.append("| --- | --- | --- | --- | --- |")
            for case in suite.get("cases", []):
                body.append(
                    f"| {case['kind']} | `{case['id']}` | {'PASS' if case['passed'] else 'FAIL'} | "
                    f"{case['expected']} | {str(case['observed']).replace('|', '/')} |"
                )
            body.append("")
            body.append("| type | cases | pass | fail |")
            body.append("| --- | --- | --- | --- |")
            for kind, totals in suite.get("totals", {}).items():
                body.append(
                    f"| {kind} | {totals['cases']} | {totals['pass']} | {totals['cases'] - totals['pass']} |"
                )
            body.append("")
        report_path.write_text("\n".join(body) + "\n", encoding="utf-8")
        print(f"\nreport written to {report_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Retrieval evaluation matrix")
    parser.add_argument("--db", type=Path, default=PROJECT_ROOT / "data" / "bayyina.db",
                        help="accepted for symmetry; retrieval reads the vector store")
    parser.add_argument("--questions", type=Path, default=None,
                        help="JSON question set; defaults to the ten built-in questions")
    parser.add_argument("--configs", default=",".join(CONFIGURATIONS),
                        help="comma separated subset of: " + ", ".join(CONFIGURATIONS))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--embedding-backend", choices=["onnx", "hf"], default=None)
    parser.add_argument("--embedding-model-id", default=None)
    parser.add_argument("--report", type=Path, default=None, help="write a markdown report here")
    parser.add_argument("--json", type=Path, default=None, help="write the metrics as JSON here")
    parser.add_argument(
        "--suite-json",
        type=Path,
        default=None,
        help="case-suite JSON to embed in the report (default eval/suite-latest.json when present)",
    )
    parser.add_argument(
        "--log-runs",
        action="store_true",
        help="record each configuration in the run registry (scripts/eval_runs.py list)",
    )
    parser.add_argument(
        "--mlflow-backend",
        choices=("local", "mlflow"),
        default="local",
        help="where --log-runs writes: the local registry, or MLflow when it is installed",
    )
    parser.add_argument(
        "--save-rankings",
        type=Path,
        default=None,
        help="write the hybrid rankings to this JSON file (retrieve stage only)",
    )
    parser.add_argument(
        "--load-rankings",
        type=Path,
        default=None,
        help="rerank the saved hybrid rankings instead of embedding: lets a 2 GB machine run "
        "the reranker configurations without holding both models at once",
    )
    arguments = parser.parse_args()
    return run(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
