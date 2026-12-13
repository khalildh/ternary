# Public training domain

`https://train.loveofdoing.com` streams the existing Modal public pilot through
the `tern-training-proxy` Cloudflare Worker. Modal continues to serve the site,
coordinate donations, replay updates and apply the quality gate. This does not
use Modal's native custom-domain feature or change the model/training settings.

## Deploy

Requires Node.js and an authenticated Wrangler session with access to the
configured Cloudflare account and `loveofdoing.com` zone. Credentials stay in
Wrangler's local credential store; none are included here.

From the repository root:

```sh
node --test scripts/webgpu_train/cloudflare/worker.test.mjs
WRANGLER_SEND_METRICS=false npx --yes wrangler@4.171.0 deploy --config scripts/webgpu_train/cloudflare/wrangler.jsonc
```

Only the `train` subdomain is attached to the Worker. The apex website is not
changed. Workers.dev and preview URLs are disabled. No storage bindings or paid
plan upgrades are required by this configuration. Existing account billing and
Cloudflare request limits still apply; the domain setup does not alter Modal's
configured $0 net paid spend cap.

## Proxy behavior

- The destination is fixed in `worker.mjs`; request parameters cannot select
  another origin. Redirects are not followed by the Worker.
- Downloads and uploads pass through as streams, without buffering the model
  in the Worker heap. The existing donor uploads its checkpoint in chunks.
- Byte-count and browser-isolation headers are preserved. Responses are not
  cached or transformed; the donor still verifies its pinned artifacts.
- Parent-domain cookies and authorization headers are removed before forwarding
  requests. The public pilot uses scoped upload tickets, not website sessions.
- Same-origin redirects are rewritten to the public domain.
- A page navigation that fails or waits over 25 seconds gets a retry page while
  Modal starts. API requests, uploads and model downloads have no such timeout
  in this Worker (provider limits still apply).

## Verification

The Node tests cover streamed bytes, upload ranges, fixed routing, header
handling, redirects, cold-start page responses and API failures. A live browser
donation additionally checks WebAssembly/WebGPU loading, pinned downloads,
training and checkpoint upload through the public domain. Cloud replay and
quality promotion are separate from successful transport.

Cloudflare rejected the default Python urllib client with error 1010 during
deployment checks. Actual browser navigation and job reservation succeeded;
zone security settings were not weakened to accommodate the diagnostic client.

The new hostname has separate browser storage from the previous Modal or
temporary tunnel hostname. Downloads from those origins cannot be reused here.
