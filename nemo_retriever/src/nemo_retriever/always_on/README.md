# Always-on NRL (experimental)

One long-lived process keeps NRL's default PDF graph and its local HF/vLLM models resident on the GPU and serves
many concurrent sessions over REST and MCP. No NIM is required.

Experimental: the package is not exported, its API may change, and it runs as one process per data root on one GPU.

`retriever memory serve` is the lighter tool for text-only agent memory: it embeds short facts, can use a hosted
embedding endpoint instead of a GPU, and serves them over MCP. This package is for sessions that also add PDFs, and it
keeps the extraction models resident.

## Design

- **One Ray actor pool per graph stage** (`stages.py`). Pools start once at server start, sized by the planner that
  batch mode uses (`plan_pdf_stages`). Each actor constructs NRL's operator once.
- **Continuous batching at every stage.** A free actor slot takes rows waiting at that stage, round-robin across
  requests, up to the stage's batch size. It tags them with their request (`_req`) and splits the result back. A
  large document cannot hold a small one behind all of its pages.
- **Chunked requests.** A request's rows move in batch-sized chunks, so the pages of one PDF occupy every stage at
  once.
- **Text skips extraction** and goes straight to the embed stage's actors (`Live.embed`).
- **Storage** (`server.py`): one LanceDB table per (owner, store). Writes are synchronous and idempotent by `key`,
  and each table is compacted every 100 writes.
- **Not a `GraphIngestor` run mode.** NRL core is unchanged.

## Run

```bash
echo '{"<token>": "<owner>"}' > tokens.json
retriever always-on serve ./stores tokens.json --port 8080
```

```bash
curl -H "Authorization: Bearer <token>" -H "Content-Type: application/json" \
  -d '{"items": [{"type": "text", "text": "the invoice is due friday", "key": "inv"}]}' \
  localhost:8080/v1/stores/chat1/items
curl -H "Authorization: Bearer <token>" -H "Content-Type: application/json" \
  -d '{"query": "when is the invoice due"}' localhost:8080/v1/stores/chat1/search
```

To extract a folder of PDFs into a store, one request per file, and search it from the command line:

```bash
export NRL_ALWAYS_ON_TOKEN=<token>
retriever always-on add reports ./pdfs/*.pdf --concurrency 8
retriever always-on search reports "fuel pump inspection interval"
```

The server binds `127.0.0.1` by default. Expose it through a TLS-terminating proxy, not directly.

## Routes

| Route | Body | Returns |
|---|---|---|
| `POST /v1/stores/{store}/items` | `items`: 1–64 of `{"type": "text", "key", "text"}` or `{"type": "pdf", "filename", "data_b64"}` | Keys saved. PDF pages are keyed `filename#i`. |
| `POST /v1/stores/{store}/search` | `query`, `top_k` (1–50, default 10) | Hits (`key`, `text`, `saved_at`, `seq`, `distance`), nearest first |
| `DELETE /v1/stores/{store}` | — | `204` |
| `POST /v1/stores/{store}/mcp` | MCP streamable HTTP (stateless, JSON replies) | Tools below |
| `GET /health` | — | `200`, or `503` once an actor of any stage cannot be restarted. No token needed. |

Saving an existing `key` replaces that row. Uploading a PDF again with the same filename replaces all of its
`filename#i` rows in one write, so a search sees either the old version or the new one.

## MCP

Each store is its own MCP server at `/v1/stores/{store}/mcp`, behind the same token, limits and status codes as REST.
`save` and `search` take the same arguments and return the same shapes as `retriever memory serve`, so an agent
switches by changing only the URL.

| Tool | Arguments | Returns |
|---|---|---|
| `save` | `text`, optional `key` | `{"key"}`. The same key replaces the fact. Without a key, the text's hash is the key. |
| `search` | `query`, `top_k` (default 10, at most 20) | Hits, nearest first. Among hits that disagree, the larger `seq` is newer. |
| `add_pdf` | `filename`, `data_b64` | Page keys `filename#i`, searchable when it returns |

For `add_pdf`, `--max-request-bytes` limits the entire JSON request, including the base64 PDF and MCP fields.
The default 256 MiB limit fits a PDF of about 190 MiB. Check that any proxy also accepts the encoded request size.

`--open-owner NAME` lets requests without an `Authorization` header act as owner `NAME`, as `retriever memory serve`
does for any caller. Use it only when a single private network, such as one benchmark's containers, can reach the
server.

## Status codes

| Code | When |
|---|---|
| `401` | Missing or unknown bearer token. Sent before the body is read. |
| `411` | No `Content-Length` header. |
| `413` | The REST or MCP request body exceeds `--max-request-bytes` (default 256 MiB). Sent before the body is read. |
| `422` | Malformed body, a repeated key or filename, a text key that is one of a PDF's page keys in the same request, or a PDF that is not valid base64 or not readable. Nothing from that request is stored. |
| `500` | A stage failed on this request's own document, even when run alone. Other requests in the same call are unaffected. |
| `503` | Overloaded, sent at once with `Retry-After: 1`: `--max-requests` (default 256) are in flight, or their bodies already hold `--max-inflight-bytes` (default 4 GiB). From `/health`: an actor that Ray cannot restart, a call stuck for 10 minutes, or a stopped stage worker. `/health` is never refused for load. |

## Known gaps

- One GPU and one process per data root. Store locks and open tables live in that process.
- A failed stage call is retried one request at a time, so one bad document fails only its own request. This includes a document that crashes the actor process: Ray restarts the actor and runs the lost calls once more. Each crashing document reloads that stage's model up to 4 times, so repeated crashing uploads slow every session down.
- Pages that fail extraction are dropped from the document's rows without being reported.
- A call past the 600 s timeout keeps running on its actor, so retries queue behind it. `/health` is already 503 by then.
- No connection cap: requests over `--max-requests` get a cheap 503, but slow uploads each hold a connection. Bind to localhost or put a proxy in front.
- A search that races a delete of the same store can return an empty result or a 500.
