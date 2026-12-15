"use client";

import { type WorkflowResult } from "@/lib/api";
import { useLang } from "@/components/lang";
import { Badge, Empty } from "@/components/ui";

export function CitationsPanel({
  result,
  focus,
  onFocus,
}: {
  result: WorkflowResult | null;
  focus: string | null;
  onFocus: (chunkId: string) => void;
}) {
  const { lang } = useLang();

  if (!result) {
    return <Empty>{lang === "ar" ? "لا استشهادات بعد." : "No citations yet."}</Empty>;
  }

  return (
    <div className="space-y-4">
      {result.citations.length ? (
        <div className="flex flex-wrap gap-2">
          {result.citations.map((citation) => (
            <button
              key={citation.marker}
              onClick={() => onFocus(citation.chunk_id)}
              className={`rounded-md border px-2 py-1 text-xs ${
                focus === citation.chunk_id
                  ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                  : "border-[var(--line)] bg-[var(--panel)] text-[var(--muted)]"
              }`}
            >
              [{citation.marker}] {citation.filename} · {lang === "ar" ? "صفحة" : "page"} {citation.page_number} · {citation.source}
            </button>
          ))}
        </div>
      ) : (
        <Empty>{lang === "ar" ? "الجواب بلا استشهادات." : "The answer cited nothing."}</Empty>
      )}

      <ol className="space-y-3">
        {result.evidence.map((hit, index) => (
          <li
            key={hit.chunk_id}
            id={`evidence-${hit.chunk_id}`}
            className={`rounded-lg border p-3 text-sm ${
              focus === hit.chunk_id ? "border-[var(--accent)] ring-1 ring-[var(--accent)]" : "border-[var(--line)]"
            }`}
          >
            <div dir="ltr" className="mb-1 flex flex-wrap items-center gap-2 text-xs text-[var(--muted)]">
              <span className="text-[var(--accent)]">#{index + 1}</span>
              <span>{hit.filename}</span>
              <span>· p{hit.page_number}</span>
              <Badge tone={hit.source === "ocr" ? "warn" : "neutral"}>{hit.source}</Badge>
              <span>dense {hit.dense_rank ?? "-"}</span>
              <span>bm25 {hit.sparse_rank ?? "-"}</span>
              <span>fused {hit.fused_score?.toFixed(4) ?? "-"}</span>
              <span>rerank {hit.rerank_score?.toFixed(3) ?? "-"}</span>
            </div>
            <p className="leading-7" dir="auto">{hit.text}</p>
            <a
              href={`/documents?doc=${hit.document_id}&chunk=${hit.chunk_id}`}
              className="mt-2 inline-block text-xs text-[var(--accent)]"
            >
              {lang === "ar" ? "افتح المقطع في المستند ←" : "open the chunk in the document →"}
            </a>
          </li>
        ))}
      </ol>
    </div>
  );
}
