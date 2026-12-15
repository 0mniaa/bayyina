"use client";

import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { useLang } from "@/components/lang";
import { Badge, Card, PageHeader, Skeleton, Stat } from "@/components/ui";

const icons = {
  documents: (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
      <path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8Z" /><path d="M14 3v5h5" />
    </svg>
  ),
  runs: (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
      <rect x="3" y="3" width="7" height="5" rx="1.5" /><rect x="14" y="16" width="7" height="5" rx="1.5" /><path d="M6.5 8v5a3 3 0 0 0 3 3H14" />
    </svg>
  ),
  refusals: (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
      <circle cx="12" cy="12" r="9" /><path d="M12 8v5M12 16h.01" />
    </svg>
  ),
};

export default function DashboardPage() {
  const { t, lang } = useLang();
  const documents = useQuery({ queryKey: ["documents"], queryFn: api.documents });
  const runs = useQuery({ queryKey: ["runs"], queryFn: api.runs });

  const docCount = documents.data?.items.length ?? 0;
  const runCount = runs.data?.length ?? 0;
  const refused = runs.data?.filter((run) => run.status === "refused").length ?? 0;
  const loading = documents.isLoading || runs.isLoading;

  const quick = [
    {
      href: "/",
      title: lang === "ar" ? "اسأل سؤالاً" : "Ask a question",
      caption: lang === "ar" ? "جواب مع استشهادات وصفحات" : "An answer with citations and pages",
    },
    {
      href: "/documents?upload=1",
      title: lang === "ar" ? "ارفع مستنداً" : "Upload a document",
      caption: lang === "ar" ? "PDF حتى 50 ميجابايت" : "A PDF up to 50 MB",
    },
    {
      href: "/workflow",
      title: lang === "ar" ? "راجع التنفيذ" : "Inspect a run",
      caption: lang === "ar" ? "كل مرحلة ووقتها" : "Every stage and how long it took",
    },
  ];

  const steps =
    lang === "ar"
      ? [
          "ارفع PDF. الصفحات اللي مفيهاش طبقة نصية بتتقرأ بالـOCR.",
          "النص بيتطبّع ويتقسّم لمقاطع بحدود الصفحات.",
          "المقاطع بتتفهرس: dense بـBGE-M3 وsparse بـBM25.",
          "السؤال بيترجع هجين بـRRF، وبوابة الكفاية تقرر: أدلة كافية ولا رفض، والجواب لازم يستشهد بمقطع موجود.",
        ]
      : [
          "Upload a PDF. Pages without a text layer go through OCR.",
          "The text is normalised and split into chunks along page boundaries.",
          "Chunks are indexed: dense with BGE-M3, sparse with BM25.",
          "A question is retrieved hybrid with RRF, the sufficiency gate decides answer or refuse, and every answer must cite a chunk that exists.",
        ];

  return (
    <div>
      <PageHeader
        breadcrumb={[t.app]}
        title={lang === "ar" ? "لوحة البداية" : "Overview"}
        description={lang === "ar" ? "حالة مكتبتك وآخر التنفيذات، ومن هنا تبدأ." : "The state of your library and recent runs. Start here."}
      />

      <Card className="mb-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <p className="text-lg font-semibold text-[var(--accent)]">{t.app}</p>
          <p className="mt-1 text-sm text-[var(--muted)]">{t.tagline}</p>
        </div>
        <Link
          href="/"
          className="inline-flex items-center gap-2 rounded-lg bg-[var(--accent)] px-4 py-2 text-sm font-medium text-[var(--accent-text)]"
        >
          {lang === "ar" ? "اسأل سؤالاً" : "Ask a question"}
          <span aria-hidden>←</span>
        </Link>
      </Card>

      {loading ? (
        <Skeleton lines={4} />
      ) : (
        <div className="mb-5 grid gap-3 sm:grid-cols-3">
          <Stat icon={icons.documents} value={docCount} label={lang === "ar" ? "مستندات مفهرسة" : "documents indexed"} />
          <Stat icon={icons.runs} value={runCount} label={lang === "ar" ? "تنفيذات مسجّلة" : "recorded runs"} />
          <Stat icon={icons.refusals} value={refused} label={lang === "ar" ? "رفض لأدلة غير كافية" : "refused for thin evidence"} />
        </div>
      )}

      <h2 className="mb-3 text-sm font-semibold">{lang === "ar" ? "ابدأ بسرعة" : "Quick actions"}</h2>
      <div className="mb-6 grid gap-3 sm:grid-cols-3">
        {quick.map((item) => (
          <Link key={item.href} href={item.href} className="group">
            <Card className="h-full transition-colors group-hover:border-[var(--accent)]">
              <p className="text-sm font-medium group-hover:text-[var(--accent)]">{item.title}</p>
              <p className="mt-1 text-xs text-[var(--muted)]">{item.caption}</p>
            </Card>
          </Link>
        ))}
      </div>

      <h2 className="mb-3 text-sm font-semibold">{lang === "ar" ? "كيف يعمل" : "How it works"}</h2>
      <Card>
        <ol className="space-y-3">
          {steps.map((step, index) => (
            <li key={step} className="flex gap-3">
              <span className="grid h-6 w-6 shrink-0 place-items-center rounded-full bg-[var(--accent-soft)] text-[11px] font-medium text-[var(--accent)]" dir="ltr">
                {index + 1}
              </span>
              <span className="text-sm leading-7">{step}</span>
            </li>
          ))}
        </ol>
      </Card>

      {documents.isError || runs.isError ? (
        <p className="mt-4 text-xs text-[var(--bad)]" dir="auto">
          {(documents.error as Error)?.message ?? (runs.error as Error)?.message}
        </p>
      ) : null}
      {!loading && docCount === 0 ? (
        <p className="mt-4">
          <Badge tone="warn">{lang === "ar" ? "المكتبة فاضية — ابدأ برفع PDF" : "Empty library - start by uploading a PDF"}</Badge>
        </p>
      ) : null}
    </div>
  );
}
