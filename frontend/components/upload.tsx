"use client";

import { useEffect, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { useLang } from "@/components/lang";
import { Badge, Button } from "@/components/ui";

const MAX_BYTES = 50 * 1024 * 1024;

type Phase = "queued" | "uploading" | "processing" | "done" | "failed";

type Item = {
  key: string;
  name: string;
  size: number;
  phase: Phase;
  progress: number;
  documentId?: string;
  status?: string;
  pages?: number | null;
  chunks?: number;
  ocrPages?: number;
  error?: string;
};

type DocumentPayload = {
  id: string;
  filename: string;
  status: string;
  page_count: number | null;
  ocr_pages: number;
  error_message: string | null;
};

function errorMessage(payload: unknown, fallback: string): string {
  if (payload && typeof payload === "object" && "error" in payload) {
    const error = (payload as { error?: { message?: string } }).error;
    if (error?.message) return error.message;
  }
  return fallback;
}

function Step({ index, label, active, done }: { index: number; label: string; active: boolean; done: boolean }) {
  return (
    <div className="flex flex-1 items-center gap-2">
      <span
        className={`grid h-6 w-6 shrink-0 place-items-center rounded-full text-[11px] font-medium ${
          done
            ? "bg-[var(--accent)] text-[var(--accent-text)]"
            : active
              ? "bg-[var(--accent-soft)] text-[var(--accent)] ring-1 ring-[var(--accent)]"
              : "bg-[var(--bg)] text-[var(--muted)] ring-1 ring-[var(--line)]"
        }`}
        dir="ltr"
      >
        {index}
      </span>
      <span className={`text-xs ${active || done ? "text-[var(--text)]" : "text-[var(--muted)]"}`}>{label}</span>
    </div>
  );
}

/**
 * Upload is a three-step dialog: pick files, review them, then process.
 * Nothing is sent to the server until the third step, so a wrong file costs nothing.
 */
export function UploadPanel() {
  const { lang } = useLang();
  const queryClient = useQueryClient();
  const input = useRef<HTMLInputElement>(null);
  const [open, setOpen] = useState(false);
  const [step, setStep] = useState<1 | 2 | 3>(1);
  const [items, setItems] = useState<Item[]>([]);
  const [dragging, setDragging] = useState(false);

  const text = {
    open: lang === "ar" ? "رفع مستند" : "Upload a document",
    title: lang === "ar" ? "رفع مستندات" : "Upload documents",
    hint:
      lang === "ar"
        ? "اسحب ملفات PDF هنا أو اخترها. حتى 50 ميجابايت للملف، ويمكن اختيار عدة ملفات."
        : "Drop PDF files here or pick them. Up to 50 MB per file, several at once.",
    pick: lang === "ar" ? "اختيار ملفات" : "Choose files",
    steps: lang === "ar" ? ["الاختيار", "المراجعة", "المعالجة"] : ["Upload", "Preview", "Process"],
    tooBig: lang === "ar" ? "أكبر من 50 ميجابايت" : "larger than 50 MB",
    notPdf: lang === "ar" ? "ليس ملف PDF" : "not a PDF",
    uploading: lang === "ar" ? "جارٍ الرفع" : "uploading",
    processing: lang === "ar" ? "قيد المعالجة" : "processing",
    done: lang === "ar" ? "تمت الفهرسة" : "indexed",
    failed: lang === "ar" ? "فشل" : "failed",
    pages: lang === "ar" ? "صفحات" : "pages",
    chunks: lang === "ar" ? "مقاطع" : "chunks",
    ocr: lang === "ar" ? "OCR" : "OCR",
    next: lang === "ar" ? "التالي" : "Next",
    back: lang === "ar" ? "رجوع" : "Back",
    process: lang === "ar" ? "ابدأ المعالجة" : "Process",
    close: lang === "ar" ? "إغلاق" : "Close",
    empty: lang === "ar" ? "لم تختر أي ملف بعد." : "No files chosen yet.",
    remove: lang === "ar" ? "إزالة" : "Remove",
  };

  // ?upload=1 opens the dialog directly, for a screenshot and for a deep link
  useEffect(() => {
    if (new URLSearchParams(window.location.search).get("upload") === "1") setOpen(true);
  }, []);

  function patch(key: string, changes: Partial<Item>) {
    setItems((current) => current.map((item) => (item.key === key ? { ...item, ...changes } : item)));
  }

  async function waitForIngest(key: string, documentId: string) {
    const deadline = Date.now() + 10 * 60 * 1000;
    while (Date.now() < deadline) {
      const response = await fetch(`/api/v1/documents/${documentId}`, { cache: "no-store" });
      if (response.ok) {
        const document = (await response.json()) as DocumentPayload;
        if (document.status === "indexed" || document.status === "failed") {
          let chunks = 0;
          if (document.status === "indexed") {
            const chunksResponse = await fetch(
              `/api/v1/documents/${documentId}/chunks?limit=1000`,
              { cache: "no-store" },
            );
            if (chunksResponse.ok) chunks = ((await chunksResponse.json()) as unknown[]).length;
          }
          patch(key, {
            phase: document.status === "indexed" ? "done" : "failed",
            status: document.status,
            pages: document.page_count,
            ocrPages: document.ocr_pages,
            chunks,
            error: document.error_message ?? undefined,
          });
          queryClient.invalidateQueries({ queryKey: ["documents"] });
          return;
        }
      }
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }
    patch(key, {
      phase: "failed",
      error: lang === "ar" ? "انتهت المدة قبل اكتمال المعالجة" : "timed out before ingestion finished",
    });
  }

  function upload(item: Item, file: File) {
    const body = new FormData();
    body.append("file", file, file.name);
    const request = new XMLHttpRequest();
    request.open("POST", "/api/v1/documents");
    request.upload.onprogress = (event) => {
      if (event.lengthComputable) {
        patch(item.key, { progress: Math.round((event.loaded / event.total) * 100) });
      }
    };
    request.onload = () => {
      let payload: unknown = null;
      try {
        payload = JSON.parse(request.responseText);
      } catch {
        payload = null;
      }
      if (request.status === 202 || request.status === 200) {
        const document = (payload as { document?: DocumentPayload } | null)?.document;
        if (!document) {
          patch(item.key, { phase: "failed", error: "unexpected response" });
          return;
        }
        patch(item.key, { phase: "processing", progress: 100, documentId: document.id });
        void waitForIngest(item.key, document.id);
        return;
      }
      patch(item.key, {
        phase: "failed",
        error: errorMessage(payload, `${request.status} ${request.statusText}`),
      });
    };
    request.onerror = () => patch(item.key, { phase: "failed", error: "network error" });
    patch(item.key, { phase: "uploading", progress: 0 });
    request.send(body);
  }

  /** Step one only validates and stages; nothing leaves the browser until step three. */
  function stageWithFiles(files: FileList | File[]) {
    const incoming = Array.from(files);
    const staged: Item[] = incoming.map((file) => {
      const key = `${file.name}-${file.size}-${Math.random().toString(36).slice(2, 8)}`;
      stagedFiles.set(key, file);
      const base: Item = { key, name: file.name, size: file.size, phase: "queued", progress: 0 };
      if (!/\.pdf$/i.test(file.name) && file.type !== "application/pdf") {
        return { ...base, phase: "failed", error: text.notPdf };
      }
      if (file.size > MAX_BYTES) {
        return { ...base, phase: "failed", error: text.tooBig };
      }
      return base;
    });
    setItems((current) => [...current, ...staged]);
    setStep(2);
  }

  /** File objects cannot live in state without React re-wrapping them, so they are kept here. */
  const stagedFiles = useRef(new Map<string, File>()).current;

  function process() {
    const ready = items.filter((item) => item.phase === "queued");
    if (!ready.length) return;
    setStep(3);
    for (const item of ready) {
      const file = stagedFiles.get(item.key);
      if (file) upload(item, file);
    }
  }

  const readyCount = items.filter((item) => item.phase === "queued").length;
  const failedCount = items.filter((item) => item.phase === "failed").length;

  return (
    <>
      <Button onClick={() => setOpen(true)}>
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round">
          <path d="M12 5v14M5 12h14" />
        </svg>
        {text.open}
      </Button>

      {open ? (
        <div className="fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-black/30 p-4 py-10">
          <div className="w-full max-w-xl rounded-xl border border-[var(--line)] bg-[var(--panel)] shadow-lg">
            <div className="flex items-center justify-between border-b border-[var(--line)] px-5 py-3">
              <h2 className="text-sm font-semibold">{text.title}</h2>
              <button onClick={() => setOpen(false)} className="text-xs text-[var(--muted)] hover:text-[var(--text)]">
                {text.close}
              </button>
            </div>

            <div className="flex items-center gap-2 px-5 py-3">
              {text.steps.map((label, index) => (
                <Step
                  key={label}
                  index={index + 1}
                  label={label}
                  active={step === index + 1}
                  done={step > index + 1}
                />
              ))}
            </div>

            <div className="px-5 pb-5">
              {step === 1 ? (
                <div
                  onDragOver={(event) => {
                    event.preventDefault();
                    setDragging(true);
                  }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={(event) => {
                    event.preventDefault();
                    setDragging(false);
                    if (event.dataTransfer?.files) stageWithFiles(event.dataTransfer.files);
                  }}
                  className={`rounded-xl border border-dashed px-4 py-10 text-center ${
                    dragging ? "border-[var(--accent)] bg-[var(--accent-soft)]" : "border-[var(--line-strong)]"
                  }`}
                >
                  <p className="mb-3 text-sm text-[var(--muted)]">{text.hint}</p>
                  <input
                    ref={input}
                    type="file"
                    accept="application/pdf,.pdf"
                    multiple
                    className="hidden"
                    onChange={(event) => {
                      if (event.target.files) stageWithFiles(event.target.files);
                      event.target.value = "";
                    }}
                  />
                  <Button onClick={() => input.current?.click()}>{text.pick}</Button>
                </div>
              ) : null}

              {step === 2 ? (
                <div>
                  {items.length === 0 ? <p className="py-6 text-center text-sm text-[var(--muted)]">{text.empty}</p> : null}
                  <ul className="space-y-2">
                    {items.map((item) => (
                      <li key={item.key} className="flex items-center justify-between gap-3 rounded-lg border border-[var(--line)] px-3 py-2">
                        <span className="min-w-0">
                          <span className="block truncate text-sm" dir="auto">{item.name}</span>
                          <span className="block text-[11px] text-[var(--muted)]" dir="ltr">
                            {(item.size / 1024).toFixed(0)} KB
                          </span>
                        </span>
                        <span className="flex items-center gap-2">
                          {item.error ? <Badge tone="bad">{item.error}</Badge> : null}
                          {item.phase === "queued" ? (
                            <button
                              onClick={() => setItems((current) => current.filter((entry) => entry.key !== item.key))}
                              className="text-[11px] text-[var(--muted)] hover:text-[var(--bad)]"
                            >
                              {text.remove}
                            </button>
                          ) : null}
                        </span>
                      </li>
                    ))}
                  </ul>
                  <div className="mt-4 flex items-center justify-between gap-2">
                    <Button variant="ghost" onClick={() => setStep(1)}>{text.back}</Button>
                    <Button onClick={process} disabled={readyCount === 0}>{text.process}</Button>
                  </div>
                  {failedCount ? (
                    <p className="mt-2 text-[11px] text-[var(--muted)]">
                      {lang === "ar"
                        ? `${failedCount} ملف مستبعد وسيُتجاهل عند المعالجة.`
                        : `${failedCount} file(s) excluded and will be skipped.`}
                    </p>
                  ) : null}
                </div>
              ) : null}

              {step === 3 ? (
                <div>
                  <ul className="space-y-2">
                    {items.map((item) => (
                      <li key={item.key} className="rounded-lg border border-[var(--line)] px-3 py-2 text-xs">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="text-sm" dir="auto">{item.name}</span>
                          <Badge
                            tone={
                              item.phase === "done"
                                ? "good"
                                : item.phase === "failed"
                                  ? "bad"
                                  : item.phase === "processing"
                                    ? "warn"
                                    : "neutral"
                            }
                          >
                            {item.phase === "uploading"
                              ? `${text.uploading} ${item.progress}%`
                              : item.phase === "processing"
                                ? text.processing
                                : item.phase === "done"
                                  ? text.done
                                  : item.phase === "failed"
                                    ? text.failed
                                    : "…"}
                          </Badge>
                        </div>
                        {item.phase === "done" ? (
                          <div className="mt-1 flex flex-wrap gap-2 text-[var(--muted)]">
                            <span>{text.pages} <span dir="ltr">{item.pages ?? 0}</span></span>
                            <span>· {text.chunks} <span dir="ltr">{item.chunks ?? 0}</span></span>
                            <span>· {text.ocr} <span dir="ltr">{item.ocrPages ?? 0}</span></span>
                          </div>
                        ) : null}
                        {item.error ? <p className="mt-1 text-[var(--bad)]" dir="auto">{item.error}</p> : null}
                        {item.phase === "uploading" ? (
                          <div className="mt-1 h-1 rounded bg-[var(--line)]">
                            <div className="h-1 rounded bg-[var(--accent)]" style={{ width: `${item.progress}%` }} />
                          </div>
                        ) : null}
                      </li>
                    ))}
                  </ul>
                  <div className="mt-4 flex items-center justify-between gap-2">
                    <Button variant="ghost" onClick={() => setOpen(false)}>{text.close}</Button>
                    <Button
                      variant="ghost"
                      onClick={() => {
                        setItems([]);
                        setStep(1);
                      }}
                    >
                      {lang === "ar" ? "رفع المزيد" : "Upload more"}
                    </Button>
                  </div>
                </div>
              ) : null}
            </div>
          </div>
        </div>
      ) : null}
    </>
  );
}
