# Always-on NRL (experimental)

One long-lived process keeps NRL's default PDF graph and its local HF/vLLM models resident on the GPU and serves
many concurrent sessions over MCP. No NIM is required.

Experimental: the package is not exported, its API may change, and it runs as one process per data root on one GPU.

`retriever memory serve` is the lighter tool for text-only agent memory: it embeds short facts, can use a hosted
embedding endpoint instead of a GPU, and serves them over MCP. This package is for sessions that also add PDFs, and it
keeps the extraction models resident.

## Design

- **One Ray actor pool per graph stage** (`stages.py`). Pools start once at server start, sized by the planner that
  batch mode uses (`plan_pdf_stages`). Each actor constructs NRL's operator once.
- **Continuous batching at every stage.** A free actor slot takes rows waiting at that stage, round-robin across
  requests, up to the stage's batch size, so rows from many sessions share one call and a large document cannot
  hold a small one behind all of its pages. A failed call is retried one item at a time, so a bad document
  fails only its own request.
- **Text skips extraction** and goes straight to the embed stage's actors.
- **Storage** (`server.py`): one LanceDB table per (owner, store), upserted by key and compacted every 100 writes.
- **Not a `GraphIngestor` run mode.** NRL core is unchanged.

## Run

```bash
echo '{"<token>": "<owner>"}' > tokens.json
retriever always-on serve ./stores tokens.json --port 8080
```

Each store is its own MCP server at `/v1/stores/{store}/mcp` (streamable HTTP, stateless, JSON replies), behind a
bearer token. `save` and `search` take the same arguments and return the same shapes as `retriever memory serve`, so
an agent switches by changing only the URL. This server also caps argument lengths, as listed below.

With `--text-only`, the server loads only the embedder and offers only `save` and `search`. It still batches
every session's text on the embed stage's resident actors.

| Tool | Arguments | Returns |
|---|---|---|
| `save` | `text` (at most 32,768 characters), optional `key` (at most 256) | `{"key"}`. The same key replaces the fact. Without a key, the text's hash is the key. |
| `search` | `query` (at most 8,192 characters), `top_k` (default 10, clamped to 1–20) | Hits (`key`, `text`, `saved_at`, `seq`, `distance`), nearest first. Among hits that disagree, the one with the later `saved_at`, then the higher `seq`, is newer. |
| `add_pdf` | `filename` (at most 256 characters), `data_b64` | Row keys `filename#N`, numbered by extracted element (page text, table, chart), searchable when it returns. An element with no embedding is skipped, so the numbers can have gaps. |

Uploading a PDF again with the same filename replaces all of its `filename#N` rows in one write, so a search sees
either the old version or the new one. A PDF that is unreadable, or from which no page could be extracted, is
rejected and leaves the store unchanged. Don't `save` keys of the form `<filename>#<number>`: a later `add_pdf` of that
filename deletes them.

To extract a folder of PDFs into a store, one `add_pdf` call per file:

```bash
export NRL_ALWAYS_ON_TOKEN=<token>
retriever always-on add reports ./pdfs/*.pdf --concurrency 8
```

## Access and limits

- The server binds `127.0.0.1` by default. Expose it through a TLS-terminating proxy, not directly.
- `--open-owner NAME` lets requests without an `Authorization` header act as owner `NAME`, as `retriever memory
  serve` does for any caller. Use it only when a single private network, such as one benchmark's containers, can
  reach the server.
- `--max-request-bytes` (default 256 MiB, enough for a PDF of about 190 MiB after base64) limits each request,
  including the MCP fields. Check that any proxy accepts the same size.
- `--max-requests` (default 256) caps connections and requests in flight; past it the server answers 503.
- Buffered bodies can reach `--max-requests` × `--max-request-bytes` (about 64 GiB with the defaults); lower either
  flag to fit the host.
- `GET /health` returns 200 while the server is up and below `--max-requests`, and 503 when it is saturated.

| Code | When |
|---|---|
| `401` | Missing or unknown bearer token. Sent before the body is read. |
| `413` | A POST without `Content-Length`, or over `--max-request-bytes`. Sent before the body is read. |
| `422` | A store name that does not match `^[A-Za-z0-9_-]{1,64}$`. |
| `503` | Over `--max-requests`. |

A data root keeps the embedding model it was built with; the server loads its models, then exits instead of serving it with another model.

A `save` text or `search` query longer than the embedding model's input limit returns a tool error instead of being
truncated, as in `retriever memory serve`.

## Known gaps

- One GPU and one process per data root. Store locks and open tables live in that process.
- A document that crashes an actor process makes Ray restart it and reload that stage's model, so repeated
  crashing uploads slow every session down.
- Pages that fail extraction are dropped from the document's rows without being reported.
- A small PDF arriving during a very large upload can wait several seconds to become searchable.
