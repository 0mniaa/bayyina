"use client";

import { useEffect, useState } from "react";
import { type WorkflowEvent, type WorkflowRun } from "@/lib/api";
import { useLang } from "@/components/lang";
import { Badge, Empty } from "@/components/ui";

const STAGE_LABELS: Record<string, { ar: string; en: string }> = {
  query_analysis: { ar: "تحليل السؤال", en: "Query analysis" },
  query_rewrite: { ar: "إعادة صياغة السؤال", en: "Query rewrite" },
  hyde: { ar: "HyDE", en: "HyDE" },
  multi_query: { ar: "أسئلة متعددة", en: "Multi-query" },
  retrieval: { ar: "الاسترجاع", en: "Retrieval" },
  sufficiency: { ar: "بوابة الكفاية", en: "Sufficiency" },
  generation: { ar: "التوليد", en: "Generation" },
  citation_validation: { ar: "التحقق من الاستشهادات", en: "Citation validation" },
  refusal: { ar: "رفض", en: "Refusal" },
};

function label(stage: string, lang: "ar" | "en") {
  return STAGE_LABELS[stage]?.[lang] ?? stage;
}

export function FlowPanel({
  run,
  events,
  active,
}: {
  run: WorkflowRun | null;
  events: WorkflowEvent[];
  active: boolean;
}) {
  const { lang, t } = useLang();
  const [tick, setTick] = useState(0);

  // the travelling pulse only exists while a run is actually in flight
  useEffect(() => {
    if (!active) return;
    const timer = window.setInterval(() => setTick((value) => value + 1), 1200);
    return () => window.clearInterval(timer);
  }, [active]);

  if (!run) {
    return <Empty>{lang === "ar" ? "اسأل سؤالاً ليبدأ التنفيذ هنا." : "Ask a question and the run appears here."}</Empty>;
  }

  const last = events[events.length - 1];
  const failed = run.status === "failed" || events.some((event) => event.status === "failed");

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <Badge tone={run.status === "completed" ? "good" : run.status === "running" ? "warn" : "bad"}>
          {run.status}
        </Badge>
        <span className="text-[var(--muted)]" dir="ltr">
          {run.duration_ms ? `${Math.round(run.duration_ms)} ms` : active ? "…" : "-"}
        </span>
        <span className="text-[var(--muted)]" dir="auto">{run.query}</span>
      </div>

      <ol className="relative space-y-2 ps-5" key={tick}>
        <span className="absolute inset-y-2 start-2 w-px bg-[var(--line)]" aria-hidden />
        {events.map((event, index) => {
          const isLast = index === events.length - 1;
          const running = isLast && run.status === "running";
          return (
            <li key={event.sequence} className="relative">
              <span
                aria-hidden
                className={`absolute -start-3.5 top-2.5 h-2 w-2 rounded-full ${
                  event.status === "failed"
                    ? "bg-[var(--bad)]"
                    : running
                      ? "bg-[var(--warn)] flow-pulse"
                      : "bg-[var(--good)]"
                }`}
              />
              <div
                className={`rounded-lg border px-3 py-2 text-xs ${
                  event.status === "failed"
                    ? "border-[var(--bad)]/40 bg-[var(--bad-soft)]"
                    : running
                      ? "border-[var(--warn)]/40 bg-[var(--warn-soft)]"
                      : "border-[var(--line)]"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm">{label(event.stage, lang)}</span>
                  <span className="text-[var(--muted)]" dir="ltr">
                    {event.duration_ms != null ? `${Math.round(event.duration_ms)} ms` : "…"}
                  </span>
                </div>
                <div className="mt-0.5 flex items-center justify-between gap-2 text-[var(--muted)]">
                  <span dir="ltr">{event.stage}</span>
                  <span>{event.status}</span>
                </div>
              </div>
            </li>
          );
        })}
        {active && last ? (
          <li className="relative">
            <span aria-hidden className="absolute -start-3.5 top-2.5 h-2 w-2 rounded-full bg-[var(--accent)] flow-pulse" />
            <div className="rounded-lg border border-dashed border-[var(--line)] px-3 py-2 text-xs text-[var(--muted)]">
              {lang === "ar" ? "المرحلة التالية قيد التنفيذ…" : "next stage running…"}
            </div>
          </li>
        ) : null}
      </ol>

      {failed && run.error_message ? (
        <p className="rounded-lg border border-[var(--bad)]/40 bg-[var(--bad-soft)] p-2 text-xs text-[var(--bad)]" dir="auto">
          {run.error_message}
        </p>
      ) : null}
      {!events.length && active ? <p className="text-xs text-[var(--muted)]">{t.thinking}</p> : null}
    </div>
  );
}
