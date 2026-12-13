// One fixed origin: incoming URLs cannot turn this into an open proxy.
export const ORIGIN = "https://khalildh--tern-m5c-public-pilot-web.us-east.modal.run";
const PAGES = new Set(["/", "/llm", "/train-agent", "/train-llm"]);

function unavailable(navigation) {
  const headers = {
    "Cache-Control": "no-store, no-transform",
    "Retry-After": "10",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Content-Type": navigation ? "text/html; charset=utf-8" : "application/json",
  };
  const body = navigation ? `<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="10"><title>Connecting to Tern</title>
<style>body{font:18px/1.6 system-ui;max-width:640px;margin:12vh auto;padding:24px;background:#10141c;color:#eef2fa}button{font:inherit;padding:10px 18px;cursor:pointer}</style>
<h1>Connecting to the training service</h1>
<p>The service may be starting or temporarily unavailable. Starting after an idle period can take a few minutes.</p>
<p>This page checks again automatically. Training has not started on this page.</p>
<button onclick="location.reload()">Check again</button></html>`
    : JSON.stringify({error: "Training service temporarily unavailable. Retry shortly."});
  return new Response(body, {status: 503, headers});
}

export default {
  async fetch(request) {
    if (!["GET", "HEAD", "POST", "OPTIONS"].includes(request.method)) {
      return new Response("Method not allowed", {status: 405,
        headers: {Allow: "GET, HEAD, POST, OPTIONS", "Cache-Control": "no-store"}});
    }
    const incoming = new URL(request.url);
    const target = new URL(ORIGIN);
    target.pathname = incoming.pathname;
    target.search = incoming.search;
    const navigation = request.method === "GET" && PAGES.has(incoming.pathname)
      && (request.headers.get("accept") || "").includes("text/html");
    const headers = new Headers(request.headers);
    headers.delete("host");
    // This public coordinator uses scoped upload tickets, not site sessions.
    // Parent-domain login cookies must not be forwarded to the Modal origin.
    for (const name of ["cookie", "authorization", "proxy-authorization"]) headers.delete(name);
    // Navigation gets a useful waiting page while Modal cold-starts. Never
    // impose this short deadline on model downloads, uploads or API commits.
    const controller = navigation ? new AbortController() : null;
    const timer = controller ? setTimeout(() => controller.abort(), 25000) : null;
    try {
      const upstream = await fetch(new Request(target, request), {
        headers, redirect: "manual", cf: {cacheTtl: 0, cacheEverything: false},
        ...(controller ? {signal: controller.signal} : {}),
      });
      if (navigation && upstream.status >= 500) return unavailable(true);
      const out = new Headers(upstream.headers);
      out.set("Cache-Control", "no-store, no-transform");
      const location = out.get("Location");
      if (location) {
        const next = new URL(location, target);
        if (next.origin === ORIGIN) {
          out.set("Location", incoming.origin + next.pathname + next.search + next.hash);
        }
      }
      // Pass streams directly: checkpoint bodies must never be buffered in
      // the Worker's 128 MiB heap. Preserve byte-count and isolation headers.
      return new Response(upstream.body, {status: upstream.status,
        statusText: upstream.statusText, headers: out});
    } catch {
      return unavailable(navigation);
    } finally {
      if (timer !== null) clearTimeout(timer);
    }
  },
};
