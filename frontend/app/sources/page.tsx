"use client";

import { useEffect, useRef, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { useLang } from "@/components/lang";
import { Badge, Button, Card, Empty, ErrorNote, PageHeader, Skeleton } from "@/components/ui";

export default function SourcesPage() {
  const { t, lang } = useLang();
  const [query, setQuery] = useState("إخطار المالك كتابة قبل ستين يوما");
  const search = useMutation({ mutationFn: (q: string) => api.search(q) });
  const autoran = useRef(false);

  useEffect(() => {
    if (autoran.current) return;
    const q = new URLSearchParams(window.location.search).get("q");
    if (!q) return;
    autoran.current = true;
    setQuery(q);
    search.mutate(q);
  }, [search]);

  return (
    <div className="space-y-6">
      <PageHeader
        title={t.sources}
        description={lang === "ar" ? "استرجاع مباشر بلا توليد: كل مقطع بترتيبه في dense وBM25 والنتيجة المدمجة." : "Retrieval without generation: each chunk with its dense and BM25 rank and the fused score."}
        breadcrumb={[t.app, t.sources]}
      />
      <Card>
        <div className="flex flex-col gap-2 sm:flex-row">
          <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder={t.placeholder}
            className="flex-1 rounded-lg border border-[var(--line)] bg-[var(--bg)] px-3 py-2 text-sm outline-none focus:border-[var(--accent)]" />
          <Button onClick={() => search.mutate(query)} disabled={search.isPending}>{t.send}</Button>
        </div>
      </Card>

      {search.isError ? <ErrorNote message={(search.error as Error).message} /> : null}

      {search.isPending ? (
        <Card>
          <Skeleton lines={5} />
        </Card>
      ) : null}

      {!search.data && !search.isPending ? (
        <Card>
          <Empty>
            {lang === "ar"
              ? "لسه مفيش نتائج. اكتب سؤال أو عبارة من المستند واضغط اسأل، وهتشوف المقاطع المسترجعة بترتيب كل واحدة في dense وBM25 والنتيجة المدمجة، وبوابة الكفاية بتقول إن الأدلة كافية ولا لأ."
              : "Nothing retrieved yet. Type a question or a phrase from your documents and press ask: you will see each retrieved chunk with its dense and BM25 rank and the fused score, plus what the sufficiency gate decided."}
          </Empty>
        </Card>
      ) : null}

      {search.data ? (
        <Card>
          <div className="mb-3 flex flex-wrap items-center gap-2 text-xs">
            <Badge tone={search.data.sufficient ? "good" : "warn"}>{search.data.reason}</Badge>
            <span className="text-[var(--muted)]">total <span dir="ltr">{search.data.timings_ms.total ?? 0}</span> ms</span>
            <span className="text-[var(--muted)]">rerank <span dir="ltr">{search.data.timings_ms.rerank ?? 0}</span> ms</span>
          </div>
          <ol className="space-y-3">
            {search.data.results.map((hit, index) => (
              <li key={hit.chunk_id} className="rounded-lg border border-[var(--line)] p-3">
                <div dir="ltr" className="mb-1 flex flex-wrap gap-2 text-xs text-[var(--muted)]">
                  <span className="text-[var(--accent)]">#{index + 1}</span>
                  <span>{hit.filename}</span>
                  <span>· {lang === "ar" ? "صفحة" : "page"} {hit.page_number}</span>
                  <Badge tone={hit.source === "ocr" ? "warn" : "neutral"}>{hit.source}</Badge>
                  <span>dense {hit.dense_rank ?? "-"}</span>
                  <span>bm25 {hit.sparse_rank ?? "-"}</span>
                  <span>fused {hit.fused_score?.toFixed(4) ?? "-"}</span>
                  <span>rerank {hit.rerank_score?.toFixed(3) ?? "-"}</span>
                </div>
                <p className="text-sm leading-7">{hit.text}</p>
              </li>
            ))}
          </ol>
        </Card>
      ) : null}
    </div>
  );
}
