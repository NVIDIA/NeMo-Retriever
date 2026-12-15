# Always-on NRL (experimental)

One long-lived process keeps NRL's default PDF graph and its local HF/vLLM models resident on the GPU, and
serves many concurrent sessions over REST and MCP. No NIM is required. This is a draft for design review, not a
supported API.

## Design

- **One Ray actor pool per graph stage** (`stages.py`), started once at server start and sized by the same
  planner batch mode uses (`plan_pdf_stages`). Each actor constructs NRL's unchanged operator once.
- **Continuous batching at every stage.** A free actor slot takes rows waiting at that stage round-robin
  across requests, up to the stage's batch size, tags the rows with their request (`_req`), and splits the
  result back. A large document cannot hold a small one behind all of its pages. There is no wait timer, no
  lock around a request, and no per-request planning.
- **Chunked requests.** A request's rows move in batch-sized chunks, so the pages of one PDF occupy every stage
  at once.
- **Text skips extraction** and goes to the embed stage's actors (`Live.passages`, `Live.queries`), so every
  model is loaded once.
- **Typed front door** (`server.py`): a Pydantic discriminated union of `text` and `document` items, one LanceDB
  table per (owner, store), synchronous idempotent writes keyed by `key`, compaction every 100 writes, and an
  immediate `429` when `--max-inflight` requests are already running. A document that is not valid base64 or
  cannot be opened as a PDF is rejected with `422` before it takes pipeline capacity, and nothing from that
  request is stored. A body over `--max-request-bytes` (default 256 MiB) gets `413` before it is buffered.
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

MCP clients connect to `/mcp` with the bearer token and an `X-Store` header and get `save` and `search` tools.

## Status

Measured on one GPU against the PR #2878 live run mode with the same stage plan: 64 PDFs (3,777 pages), 0
errors, and the same rows per document. Benchmarks that warm every arm before timing are in progress; earlier
numbers included #2878's lazy actor start and are not quoted here.

Known gaps: one GPU only, no actor restart policy beyond Ray's `max_restarts`, and the row-explode stage
makes one call per page.
