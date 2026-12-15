# Always-on NRL (experimental)

One long-lived process keeps NRL's default PDF graph and its local HF/vLLM models resident on the GPU and serves
many concurrent sessions over REST and MCP. No NIM is required.

Experimental: the package is not exported, its API may change, and it runs as one process per data root on one GPU.

## Design

- **One Ray actor pool per graph stage** (`stages.py`). Pools start once at server start, sized by the planner that
  batch mode uses (`plan_pdf_stages`). Each actor constructs NRL's operator once.
- **Continuous batching at every stage.** A free actor slot takes rows waiting at that stage, round-robin across
  requests, up to the stage's batch size. It tags them with their request (`_req`) and splits the result back. A
  large document cannot hold a small one behind all of its pages.
- **Chunked requests.** A request's rows move in batch-sized chunks, so the pages of one PDF occupy every stage at
  once.
- **Text skips extraction** and goes straight to the embed stage's actors (`Live.passages`, `Live.queries`).
- **Storage** (`server.py`): one LanceDB table per (owner, store). Writes are synchronous and idempotent by `key`,
  and each table is compacted every 100 writes.
- **Not a `GraphIngestor` run mode.** NRL core is unchanged.

## Run

```bash
echo '{"<token>": "<owner>"}' > tokens.json
python -m nemo_retriever.always_on.server --root ./stores --tokens tokens.json --port 8080
```

```bash
curl -H "Authorization: Bearer <token>" -H "Content-Type: application/json" \
  -d '{"items": [{"type": "text", "text": "the invoice is due friday", "key": "inv"}]}' \
  localhost:8080/v1/stores/chat1/items
curl -H "Authorization: Bearer <token>" -H "Content-Type: application/json" \
  -d '{"query": "when is the invoice due"}' localhost:8080/v1/stores/chat1/search
```

The server binds `127.0.0.1` by default. Expose it through a TLS-terminating proxy, not directly.

## Routes

| Route | Body | Returns |
|---|---|---|
| `POST /v1/stores/{store}/items` | `items`: 1–64 of `{"type": "text", "text", "key"?}` or `{"type": "document", "filename", "data_b64"}` | `keys` saved. Text without a `key` is keyed by its hash; document pages are keyed `filename#i`. |
| `POST /v1/stores/{store}/search` | `query`, `top_k` (1–50, default 10) | Hits (`key`, `text`, `source`, `distance`), nearest first |
| `DELETE /v1/stores/{store}` | — | `204` |
| `/mcp` | Streamable HTTP. Send the bearer token and an `X-Store` header. | `save` and `search` tools |
| `GET /health` | — | `200`, or `503` once an actor of any stage cannot be restarted. No token needed. |

Saving an existing `key` replaces that row. Uploading a document again with the same filename replaces its
`filename#i` rows. If the new version has fewer pages, its trailing rows from the old version remain.

## Status codes

| Code | When |
|---|---|
| `401` | Missing or unknown bearer token. Sent before the body is read or an MCP session opens. |
| `413` | The body is over `--max-request-bytes` (default 256 MiB, about 190 MB of PDF after base64). Sent before the body is buffered, with or without `Content-Length`. |
| `422` | Malformed body, two documents with the same filename, or a document that is not valid base64 or not a readable PDF. Nothing from that request is stored. |
| `429` | `--max-inflight` requests (default 256) are running, or their bodies already hold `--max-inflight-bytes` (default 4 GiB). Sent at once with `Retry-After: 1`; the request is not queued. |

## Known gaps

- One GPU and one process per data root. Store locks and open tables live in that process.
- A failed stage call is retried one request at a time, so one bad document fails only its own request. This includes a document that crashes the actor process: Ray restarts the actor and does not retry the crashing call. Each such crash reloads that stage's model, so repeated crashing uploads slow every session down. Two different crashing documents on one actor at the same moment can still fail a third request.
- Pages that fail extraction are dropped from the document's rows without being reported.
