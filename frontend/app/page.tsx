"use client";

import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { api, type WorkflowResult } from "@/lib/api";
import { useLang } from "@/components/lang";
import { CitationsPanel } from "@/components/citations";
import { FlowPanel } from "@/components/flow";
import { Badge, Button, Card, Empty, ErrorNote, PageHeader, Skeleton } from "@/components/ui";

type Panel = "citations" | "flow";

type Turn = { id: string; query: string; answer: WorkflowResult | null };

/**
 * Renders [n] markers inside the answer as accent chips, keeping the text itself intact.
 * The bracket and the digits are not always ASCII: a model can answer with 【1】 or [١].
 * Runs stored before the markers were normalised on the server still carry those forms, so
 * the renderer accepts them too.
 */
const MARKER = /[\[【［〔〖]\s*(\d+|[٠-٩۰-۹]+)\s*[\]】］〕〗]/;
function AnswerText({ text }: { text: string }) {
  const parts = text.split(/([\[【［〔〖]\s*(?:\d+|[٠-٩۰-۹]+)\s*[\]】］〕〗])/g);
  return (
    <p dir="auto" className="whitespace-pre-wrap text-[15px] leading-8">
      {parts.map((part, index) => {
        const match = MARKER.exec(part);
        if (!match) return <span key={index}>{part}</span>;
        const marker = match[1].replace(/[٠-٩]/g, (d) => String("٠١٢٣٤٥٦٧٨٩".indexOf(d)))
          .replace(/[۰-۹]/g, (d) => String("۰۱۲۳۴۵۶۷۸۹".indexOf(d)));
        return (
          <span
            key={index}
            className="mx-0.5 inline-flex items-center rounded-md bg-[var(--accent-soft)] px-1.5 py-0.5 align-baseline text-[11px] font-medium text-[var(--accent)]"
            dir="ltr"
          >
            {marker}
          </span>
        );
      })}
    </p>
  );
}

export default function ChatPage() {
  const { t, lang } = useLang();
  const panelPinned = useRef(false);
  const [panel, setPanel] = useState<Panel>("citations");
  const [query, setQuery] = useState("من يتحمل مصاريف إصلاح المصعد؟");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [runId, setRunId] = useState<string | null>(null);
  const [focus, setFocus] = useState<string | null>(null);
  const autoran = useRef(false);

  const start = useMutation({
    mutationFn: (question: string) => api.startWorkflow(question),
    onSuccess: (data, question) => {
      setRunId(data.run_id);
      setTurns((current) => [...current, { id: data.run_id, query: question, answer: null }]);
      if (!panelPinned.current) setPanel("flow");
    },
  });

  const detail = useQuery({
    queryKey: ["run", runId],
    queryFn: () => api.run(runId as string),
    enabled: Boolean(runId),
    refetchInterval: (q) => (q.state.data?.run.status === "running" ? 500 : false),
  });

  const run = detail.data?.run ?? null;
  const events = detail.data?.events ?? [];
  const result = detail.data?.result ?? null;
  const running = run?.status === "running";

  // fold the finished answer into its turn once, then bring the references back
  useEffect(() => {
    if (!runId || !result) return;
    setTurns((current) =>
      current.map((turn) => (turn.id === runId && !turn.answer ? { ...turn, answer: result } : turn)),
    );
    if (run && run.status !== "running" && !panelPinned.current) setPanel("citations");
  }, [runId, result, run]);

  // ?panel=citations|flow opens a panel directly; read after mount so hydration matches SSR
  useEffect(() => {
    const requested = new URLSearchParams(window.location.search).get("panel")
      ?? new URLSearchParams(window.location.search).get("tab");
    if (requested === "citations" || requested === "flow") {
      panelPinned.current = true;
      setPanel(requested);
    }
  }, []);

  useEffect(() => {
    if (autoran.current) return;
    const asked = new URLSearchParams(window.location.search).get("q");
    if (!asked) return;
    autoran.current = true;
    setQuery(asked);
    start.mutate(asked);
  }, [start]);

  const ask = () => {
    if (!query.trim() || start.isPending) return;
    start.mutate(query);
  };

  const panels: { id: Panel; label: string }[] = [
    { id: "citations", label: lang === "ar" ? "المراجع" : "References" },
    { id: "flow", label: lang === "ar" ? "المسار" : "Flow" },
  ];

  return (
    <div>
      <PageHeader
        title={lang === "ar" ? "المحادثة" : "Chat"}
        description={lang === "ar" ? "اسأل عن مستنداتك. كل جواب يحمل مراجعه، وكل مرحلة في التنفيذ ظاهرة." : "Ask your documents. Every answer carries its references, and every stage of the run stays visible."}
        breadcrumb={[t.app, t.chat]}
      />

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(0,1fr)_360px]">
        <div className="flex flex-col">
          <div className="flex-1 space-y-5">
            {turns.length === 0 ? (
              <Empty>
                {lang === "ar"
                  ? "اكتب سؤالك بالأسفل. الرد يظهر هنا، والمراجع والمسار في اللوحة الجانبية."
                  : "Type a question below. The answer lands here; references and the run stay in the side panel."}
              </Empty>
            ) : null}

            {turns.map((turn) => (
              <div key={turn.id} className="space-y-3">
                <div className="flex justify-end">
                  <div className="max-w-[85%] rounded-2xl rounded-br-md bg-[var(--accent)] px-4 py-2.5 text-sm text-[var(--accent-text)]" dir="auto">
                    {turn.query}
                  </div>
                </div>

                {turn.answer ? (
                  <div className="max-w-[92%]">
                    <div className="mb-1.5 flex flex-wrap items-center gap-2">
                      <Badge tone={turn.answer.sufficient ? "good" : "warn"}>
                        {turn.answer.reason ?? (turn.answer.sufficient ? "sufficient" : t.insufficient)}
                      </Badge>
                      {turn.answer.provider ? (
                        <span className="text-[11px] text-[var(--muted)]" dir="ltr">
                          {turn.answer.provider} · {turn.answer.model}
                        </span>
                      ) : null}
                    </div>
                    {turn.answer.answer ? (
                      <AnswerText text={turn.answer.answer} />
                    ) : (
                      <p className="text-sm text-[var(--muted)]">{t.insufficient}</p>
                    )}
                    {turn.answer.citations.length ? (
                      <div className="mt-3 flex flex-wrap gap-2">
                        {turn.answer.citations.map((citation) => (
                          <button
                            key={citation.marker}
                            onClick={() => {
                              setFocus(citation.chunk_id);
                              panelPinned.current = true;
                              setPanel("citations");
                            }}
                            className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--line)] bg-[var(--panel)] px-2 py-1 text-[11px] text-[var(--muted)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                          >
                            <span className="rounded bg-[var(--accent-soft)] px-1 font-medium text-[var(--accent)]" dir="ltr">
                              {citation.marker}
                            </span>
                            <span dir="auto">{citation.filename}</span>
                            <span dir="ltr">p{citation.page_number}</span>
                          </button>
                        ))}
                      </div>
                    ) : null}
                  </div>
                ) : (
                  <div className="max-w-[92%] space-y-2">
                    <Skeleton lines={3} />
                    <p className="text-[11px] text-[var(--muted)]">
                      {lang === "ar" ? "التنفيذ جارٍ — المراحل في اللوحة الجانبية." : "Running - the stages are in the side panel."}
                    </p>
                  </div>
                )}
              </div>
            ))}
          </div>

          {/* composer: one row, primary action on the end side */}
          <div className="sticky bottom-4 mt-6">
            {start.isError ? <div className="mb-2"><ErrorNote message={(start.error as Error).message} /></div> : null}
            <Card className="p-2">
              <div className="flex items-center gap-2">
                <input
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter") ask();
                  }}
                  placeholder={t.placeholder}
                  dir="auto"
                  className="min-w-0 flex-1 rounded-lg border border-transparent bg-transparent px-3 py-2 text-sm outline-none focus:border-[var(--line-strong)]"
                />
                <Button onClick={ask} disabled={start.isPending || !query.trim()}>
                  {start.isPending ? t.thinking : t.send}
                </Button>
              </div>
            </Card>
          </div>
        </div>

        {/* reference panel: last in the DOM, so it lands on the inline-end side in both directions */}
        <Card className="h-fit lg:sticky lg:top-6">
          <div className="mb-3 flex gap-1 rounded-lg bg-[var(--bg)] p-1">
            {panels.map((item) => (
              <button
                key={item.id}
                onClick={() => {
                  panelPinned.current = true;
                  setPanel(item.id);
                }}
                aria-pressed={panel === item.id}
                className={`flex flex-1 items-center justify-center gap-1.5 rounded-md px-3 py-1.5 text-xs ${
                  panel === item.id
                    ? "bg-[var(--panel)] font-medium text-[var(--text)] shadow-[var(--shadow)]"
                    : "text-[var(--muted)]"
                }`}
              >
                {item.label}
                {item.id === "flow" && running ? <span className="h-1.5 w-1.5 rounded-full bg-[var(--warn)] flow-pulse" /> : null}
                {item.id === "citations" && result?.citations.length ? (
                  <span className="text-[var(--accent)]" dir="ltr">{result.citations.length}</span>
                ) : null}
              </button>
            ))}
          </div>

          {/* both stay mounted: switching never loses the run or the references */}
          <div className={panel === "citations" ? "" : "hidden"}>
            <CitationsPanel result={result} focus={focus} onFocus={setFocus} />
          </div>
          <div className={panel === "flow" ? "" : "hidden"}>
            {detail.isLoading ? <Skeleton lines={4} /> : null}
            {detail.isError ? <ErrorNote message={(detail.error as Error).message} /> : null}
            <FlowPanel run={run} events={events} active={Boolean(running)} />
          </div>
        </Card>
      </div>
    </div>
  );
}
