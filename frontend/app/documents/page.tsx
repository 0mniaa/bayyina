"use client";

import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { useLang } from "@/components/lang";
import { Badge, Card, Empty, ErrorNote, PageHeader, SectionTitle, Skeleton, Stat } from "@/components/ui";
import { UploadPanel } from "@/components/upload";

export default function DocumentsPage() {
  const { t, lang } = useLang();
  const [selected, setSelected] = useState<string | null>(null);
  const [citedChunk, setCitedChunk] = useState<string | null>(null);
  const documents = useQuery({ queryKey: ["documents"], queryFn: api.documents });
  const chunks = useQuery({
    queryKey: ["chunks", selected],
    queryFn: () => api.chunks(selected as string),
    enabled: Boolean(selected),
  });
  const pages = useQuery({
    queryKey: ["pages", selected],
    queryFn: () => api.pages(selected as string),
    enabled: Boolean(selected),
  });

  // deep links: ?doc=<id> opens a document, ?chunk=<id> marks the chunk a citation pointed at
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const doc = params.get("doc");
    const chunk = params.get("chunk");
    if (doc) setSelected(doc);
    if (chunk) setCitedChunk(chunk);
  }, []);

  useEffect(() => {
    if (!citedChunk || !chunks.data) return;
    document.getElementById(`chunk-${citedChunk}`)?.scrollIntoView({ block: "center" });
  }, [citedChunk, chunks.data]);

  if (documents.isLoading) return <Skeleton lines={6} />;
  if (documents.isError) return <ErrorNote message={(documents.error as Error).message} />;

  const items = documents.data?.items ?? [];
  const totalPages = items.reduce((sum, doc) => sum + (doc.page_count ?? 0), 0);
  const ocrPages = items.reduce((sum, doc) => sum + doc.ocr_pages, 0);

  // Arabic counts need the right form, not just a number glued to a noun.
  const countLabel = (n: number) => {
    if (lang !== "ar") return n === 1 ? "1 document" : `${n} documents`;
    if (n === 0) return "لا مستندات";
    if (n === 1) return "مستند واحد";
    if (n === 2) return "مستندان";
    if (n <= 10) return `${n} مستندات`;
    return `${n} مستندًا`;
  };

  const statusTone = (status: string) =>
    status === "indexed" || status === "chunked" ? "good" : status === "failed" ? "bad" : "warn";

  return (
    <div>
      <PageHeader
        title={t.documents}
        description={lang === "ar" ? "كل مستند يُقرأ، يُقسَّم إلى مقاطع، ويُفهرس. الحالة أسفل الاسم تقول أين وصل." : "Every document is read, chunked and indexed. The pill next to its name says where it got to."}
        breadcrumb={[t.app, t.documents]}
        action={<UploadPanel />}
      />

      <div className="mb-5 grid gap-3 sm:grid-cols-3">
        <Stat
          icon={<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8Z" /><path d="M14 3v5h5" /></svg>}
          value={items.length}
          label={lang === "ar" ? "مستندات" : "documents"}
        />
        <Stat
          icon={<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7"><rect x="4" y="3" width="16" height="18" rx="2" /><path d="M8 8h8M8 12h8M8 16h5" /></svg>}
          value={totalPages}
          label={lang === "ar" ? "صفحات" : "pages"}
        />
        <Stat
          icon={<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7"><path d="M4 7V5h16v2M9 5v14M15 5v14" /><rect x="3" y="19" width="18" height="2" rx="1" /></svg>}
          value={ocrPages}
          label={lang === "ar" ? "صفحات بالـOCR" : "pages via OCR"}
          note={lang === "ar" ? "صفحات بلا طبقة نصية" : "pages without a text layer"}
        />
      </div>

      <Card className="p-0">
        <div className="px-5 pt-4">
          <SectionTitle>
            {lang === "ar" ? "المكتبة" : "Library"}
            <span className="ms-2 text-xs font-normal text-[var(--muted)]">· {countLabel(items.length)}</span>
          </SectionTitle>
        </div>

        {items.length === 0 ? (
          <div className="px-5 pb-5"><Empty>{t.noDocuments}</Empty></div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[420px] sm:min-w-[640px] border-collapse text-sm">
              <thead>
                <tr className="text-[11px] uppercase tracking-wide text-[var(--muted)]">
                  <th className="border-b border-[var(--line)] px-5 py-2 text-start font-medium">{lang === "ar" ? "الملف" : "File"}</th>
                  <th className="border-b border-[var(--line)] px-3 py-2 text-start font-medium">{lang === "ar" ? "الصفحات" : "Pages"}</th>
                  <th className="border-b border-[var(--line)] px-3 py-2 text-start font-medium">{lang === "ar" ? "اللغة" : "Lang"}</th>
                  <th className="hidden border-b border-[var(--line)] px-3 py-2 text-start font-medium sm:table-cell">OCR</th>
                  <th className="border-b border-[var(--line)] px-3 py-2 text-start font-medium">{lang === "ar" ? "الحالة" : "Status"}</th>
                  <th className="hidden border-b border-[var(--line)] px-5 py-2 text-end font-medium md:table-cell">{lang === "ar" ? "أُضيف" : "Added"}</th>
                </tr>
              </thead>
              <tbody>
                {items.map((document) => (
                  <tr
                    key={document.id}
                    onClick={() => setSelected(document.id)}
                    className={`cursor-pointer border-b border-[var(--line)] last:border-0 hover:bg-[var(--bg)] ${
                      selected === document.id ? "bg-[var(--accent-soft)]/50" : ""
                    }`}
                  >
                    <td className="px-5 py-3">
                      <span className="block font-medium" dir="auto">{document.filename}</span>
                      <span className="block text-[11px] text-[var(--muted)]" dir="ltr">
                        {(document.size_bytes / 1024).toFixed(0)} KB
                      </span>
                    </td>
                    <td className="px-3 py-3 text-[var(--muted)]" dir="ltr">{document.page_count ?? 0}</td>
                    <td className="px-3 py-3 text-[var(--muted)]" dir="ltr">{document.language ?? "?"}</td>
                    <td className="hidden px-3 py-3 text-[var(--muted)] sm:table-cell" dir="ltr">{document.ocr_pages}</td>
                    <td className="px-3 py-3"><Badge tone={statusTone(document.status)}>{document.status}</Badge></td>
                    <td className="hidden px-5 py-3 text-end text-[11px] text-[var(--muted)] md:table-cell" dir="ltr">
                      {new Date(document.created_at).toISOString().slice(0, 16).replace("T", " ")}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      {selected ? (
        <div className="mt-5 grid gap-4 lg:grid-cols-2">
          <Card>
            <SectionTitle>{t.pages}</SectionTitle>
            {pages.isLoading ? <Skeleton /> : null}
            <ul className="max-h-[520px] space-y-3 overflow-y-auto pe-1">
              {pages.data?.map((page) => (
                <li key={page.page_number} className="rounded-lg border border-[var(--line)] p-3">
                  <div className="mb-1 flex flex-wrap gap-2 text-[11px] text-[var(--muted)]">
                    <span>{lang === "ar" ? "صفحة" : "page"} <span dir="ltr">{page.page_number}</span></span>
                    <Badge tone={page.ocr_used ? "warn" : "neutral"}>{page.source}</Badge>
                    <span dir="ltr">{page.char_count} chars</span>
                  </div>
                  <p className="line-clamp-4 text-sm leading-7" dir="auto">{page.text}</p>
                  {page.error ? (
                    <p className="mt-2 rounded border border-[var(--bad-soft)] bg-[var(--bad-soft)] p-2 text-xs leading-6 text-[var(--bad)]">
                      {lang === "ar" ? "تعذّر قراءة هذه الصفحة بالـOCR: " : "OCR failed on this page: "}
                      <span dir="ltr">{page.error}</span>
                    </p>
                  ) : null}
                </li>
              ))}
            </ul>
          </Card>
          <Card>
            <SectionTitle>{t.chunks}</SectionTitle>
            {chunks.isLoading ? <Skeleton /> : null}
            <ul className="max-h-[520px] space-y-2 overflow-y-auto pe-1">
              {chunks.data?.map((chunk) => (
                <li
                  key={chunk.id}
                  id={`chunk-${chunk.id}`}
                  className={`rounded-lg border p-3 text-sm ${
                    chunk.id === citedChunk
                      ? "border-[var(--accent)] ring-1 ring-[var(--accent)]"
                      : "border-[var(--line)]"
                  }`}
                >
                  <div className="mb-1 flex flex-wrap items-center gap-2 text-[11px] text-[var(--muted)]">
                    <span dir="ltr">p{chunk.page_number}#{chunk.chunk_index}</span>
                    <span><span dir="ltr">{chunk.char_count}</span> chars</span>
                    <span><span dir="ltr">{chunk.token_count ?? "-"}</span> tokens</span>
                    <Badge tone={chunk.source === "ocr" ? "warn" : "neutral"}>{chunk.source}</Badge>
                    {chunk.id === citedChunk ? <Badge tone="accent">{lang === "ar" ? "مُستشهد به" : "cited"}</Badge> : null}
                  </div>
                  <p className="line-clamp-3 leading-7" dir="auto">{chunk.text}</p>
                </li>
              ))}
            </ul>
          </Card>
        </div>
      ) : null}
    </div>
  );
}
