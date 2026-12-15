// same origin: next.config.mjs proxies /api and /health to the FastAPI process
export const API_BASE = "";

export type Document = {
  id: string; filename: string; size_bytes: number; page_count: number | null;
  status: string; language: string | null; ocr_pages: number;
  error_message: string | null; created_at: string; updated_at: string;
};

export type Chunk = {
  id: string; document_id: string; page_number: number; chunk_index: number;
  text: string; char_count: number; token_count: number | null; source: string;
};

export type Page = {
  page_number: number;
  char_count: number;
  source: string;
  ocr_used: boolean;
  text: string;
  error?: string | null;
};

export type SearchHit = {
  chunk_id: string; document_id: string; filename: string; page_number: number;
  chunk_index: number; text: string; source: string; score: number;
  dense_rank: number | null; sparse_rank: number | null;
  fused_score: number | null; rerank_score: number | null;
};

export type Answer = {
  run_id: string; status: string; answer: string | null; sufficient: boolean;
  reason: string | null;
  citations: { marker: number; document_id: string; filename: string; page_number: number; source: string; chunk_id: string }[];
  invalid_citations: number[]; evidence: SearchHit[];
  provider: string | null; model: string | null;
  timings_ms: Record<string, number>; error: string | null;
};

export type WorkflowRun = {
  id: string; workflow: string; query: string; status: string; sufficient: boolean;
  started_at: string;
  finished_at: string | null; duration_ms: number | null;
  error_message: string | null; detail: Record<string, unknown>;
};

export type WorkflowEvent = {
  sequence: number; stage: string; status: string; started_at: string;
  finished_at: string | null; duration_ms: number | null; detail: Record<string, unknown>;
};

export type WorkflowCitation = {
  marker: number;
  chunk_id: string;
  document_id: string;
  filename: string;
  page_number: number;
  source: string;
};

export type WorkflowEvidence = {
  chunk_id: string;
  document_id: string;
  filename: string;
  page_number: number;
  chunk_index: number;
  text: string;
  source: string;
  dense_rank: number | null;
  sparse_rank: number | null;
  fused_score: number | null;
  rerank_score: number | null;
};

export type WorkflowResult = {
  answer: string | null;
  sufficient: boolean;
  reason: string | null;
  provider: string | null;
  model: string | null;
  citations: WorkflowCitation[];
  evidence: WorkflowEvidence[];
  timings_ms: Record<string, number>;
};

export type WorkflowRunDetail = {
  run: WorkflowRun;
  events: WorkflowEvent[];
  result: WorkflowResult | null;
};

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    cache: "no-store",
  });
  if (!response.ok) {
    const body = await response.text();
    throw new Error(`${response.status} ${response.statusText}: ${body.slice(0, 200)}`);
  }
  return (await response.json()) as T;
}

export const api = {
  documents: () => request<{ items: Document[]; total: number }>("/api/v1/documents?limit=50"),
  chunks: (id: string) => request<Chunk[]>(`/api/v1/documents/${id}/chunks?limit=200`),
  pages: (id: string) => request<Page[]>(`/api/v1/documents/${id}/pages`),
  search: (query: string) =>
    request<{ sufficient: boolean; reason: string; results: SearchHit[]; timings_ms: Record<string, number> }>(
      "/api/v1/search", { method: "POST", body: JSON.stringify({ query }) }),
  answer: (query: string) =>
    request<Answer>("/api/v1/workflows/rag", { method: "POST", body: JSON.stringify({ query }) }),
  startWorkflow: (query: string) =>
    request<{ run_id: string; status: string }>("/api/v1/workflows/rag/start", {
      method: "POST",
      body: JSON.stringify({ query }),
    }),
  runs: () => request<WorkflowRun[]>("/api/v1/workflows?limit=25"),
  run: (id: string) => request<WorkflowRunDetail>(`/api/v1/workflows/${id}`),
  health: () => request<{ status: string; checks: Record<string, string> }>("/health/ready?deep=true"),
};
