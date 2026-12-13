import test from "node:test";
import assert from "node:assert/strict";
import worker, {ORIGIN} from "./worker.mjs";

test("streams downloads and preserves integrity/isolation headers", async t => {
  const upstream = new Response(new ReadableStream({start(c) {
    c.enqueue(new Uint8Array([0, 1, 255])); c.close();
  }}), {headers: {"X-Tern-Body-Bytes": "3", "Content-Type": "application/octet-stream",
    "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp"}});
  t.mock.method(globalThis, "fetch", async (request, options) => {
    assert.equal(request.url, ORIGIN + "/llm/state/a?part=1%2F2");
    assert.equal(options.redirect, "manual");
    assert.equal(options.cf.cacheTtl, 0);
    assert.equal(options.signal, undefined);
    return upstream;
  });
  const r = await worker.fetch(new Request("https://train.loveofdoing.com/llm/state/a?part=1%2F2"));
  assert.equal(r.body, upstream.body);
  assert.equal(r.headers.get("X-Tern-Body-Bytes"), "3");
  assert.equal(r.headers.get("Cross-Origin-Embedder-Policy"), "require-corp");
  assert.equal(r.headers.get("Cross-Origin-Opener-Policy"), "same-origin");
  assert.equal(r.headers.get("Cache-Control"), "no-store, no-transform");
  assert.deepEqual(new Uint8Array(await r.arrayBuffer()), new Uint8Array([0, 1, 255]));
});

test("forwards upload bytes and range headers only to the fixed origin", async t => {
  const bytes = new Uint8Array([1, 0, 255, 128]);
  t.mock.method(globalThis, "fetch", async (request, options) => {
    assert.equal(new URL(request.url).origin, ORIGIN);
    assert.equal(request.method, "POST");
    assert.equal(options.headers.get("host"), null);
    assert.equal(options.headers.get("cookie"), null);
    assert.equal(options.headers.get("authorization"), null);
    assert.equal(options.headers.get("content-range"), "bytes 0-3/4");
    assert.equal(options.signal, undefined);
    assert.deepEqual(new Uint8Array(await request.arrayBuffer()), bytes);
    return new Response("accepted", {status: 202});
  });
  const r = await worker.fetch(new Request("https://train.loveofdoing.com/api/llm/agent/chunk?target=https://unrelated.invalid", {
    method: "POST", headers: {host: "unrelated.invalid", "Content-Range": "bytes 0-3/4",
      Cookie: "parent-session=private", Authorization: "Bearer unrelated-parent-token"}, body: bytes,
  }));
  assert.equal(r.status, 202);
});

test("rewrites origin redirects back onto the custom domain", async t => {
  t.mock.method(globalThis, "fetch", async () => new Response(null, {status: 302,
    headers: {Location: ORIGIN + "/train-agent?campaign=1#join"}}));
  const r = await worker.fetch(new Request("https://train.loveofdoing.com/"));
  assert.equal(r.headers.get("Location"), "https://train.loveofdoing.com/train-agent?campaign=1#join");
});

test("cold-start navigation gets a retry page without caching", async t => {
  t.mock.method(globalThis, "fetch", async (_, options) => {
    assert.ok(options.signal instanceof AbortSignal);
    return new Response("origin unavailable", {status: 504});
  });
  const r = await worker.fetch(new Request("https://train.loveofdoing.com/train-agent", {
    headers: {Accept: "text/html"},
  }));
  assert.equal(r.status, 503);
  assert.equal(r.headers.get("Retry-After"), "10");
  assert.match(await r.text(), /Training has not started/);
});

test("API errors remain API errors, never an HTML retry page", async t => {
  t.mock.method(globalThis, "fetch", async () => {throw new Error("network unavailable");});
  const r = await worker.fetch(new Request("https://train.loveofdoing.com/api/campaign"));
  assert.equal(r.status, 503);
  assert.match(r.headers.get("Content-Type"), /application\/json/);
  assert.match((await r.json()).error, /temporarily unavailable/);
});

test("does not forward unsupported methods", async t => {
  t.mock.method(globalThis, "fetch", async () => {assert.fail("must not fetch");});
  assert.equal((await worker.fetch(new Request("https://train.loveofdoing.com/", {method: "DELETE"}))).status, 405);
});
