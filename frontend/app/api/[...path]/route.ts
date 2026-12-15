// Same-origin proxy to FastAPI.
//
// The browser never holds the API key: this handler adds it server-side from the environment,
// which is also why every page keeps working once BAYYINA_API__API_KEY is set. Without it the
// UI would answer 401 on every call and look broken on a first install.

import type { NextRequest } from "next/server";

const API_ORIGIN = process.env.NEXT_API_ORIGIN ?? "http://127.0.0.1:8000";
const API_KEY = process.env.BAYYINA_API__API_KEY ?? process.env.NEXT_API_KEY ?? "";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

async function proxy(request: NextRequest, context: { params: Promise<{ path: string[] }> }) {
  const { path } = await context.params;
  const target = new URL(`${API_ORIGIN}/api/${path.join("/")}`);
  target.search = new URL(request.url).search;

  const headers = new Headers();
  const contentType = request.headers.get("content-type");
  if (contentType) headers.set("content-type", contentType);
  if (API_KEY) headers.set("x-api-key", API_KEY);

  const hasBody = request.method !== "GET" && request.method !== "HEAD";
  const response = await fetch(target, {
    method: request.method,
    headers,
    body: hasBody ? await request.arrayBuffer() : undefined,
    cache: "no-store",
  });

  const passthrough = new Headers();
  const responseType = response.headers.get("content-type");
  if (responseType) passthrough.set("content-type", responseType);
  return new Response(await response.arrayBuffer(), {
    status: response.status,
    headers: passthrough,
  });
}

export const GET = proxy;
export const POST = proxy;
export const PUT = proxy;
export const PATCH = proxy;
export const DELETE = proxy;
