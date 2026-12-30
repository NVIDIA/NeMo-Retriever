<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# retrieval-bench

Pipeline evaluation framework for document retrieval.

This package depends on `vidore-benchmark` for shared framework modules that are
not vendored in this slim repository snapshot.

## Security note

All model backends load HuggingFace models with `trust_remote_code=True`, which
executes Python code shipped with the model repository. Only use model IDs from
sources you trust.

## Retrieval Pipeline Leaderboards
By March 13, 2026, the Nemo Retriever's Agentic Retrieval Pipeline placed 1st on the [Vidore V3 Retrieval Pipeline Leaderboard](https://huggingface.co/spaces/vidore/vidore-leaderboard) and 2nd on the [BRIGHT reasoning-intensive leaderboard](https://brightbenchmark.github.io/). Check below the pipeline information and results for those leaderboards.

- [Vidore V3 Retrieval Pipeline Leaderboard submission](submissions/vidore_v3_agentic_pipeline.md)
- [BRIGHT reasoning-intensive leaderboard submission](submissions/bright_agentic.md)

## Installation

The base package supports Python 3.9 through 3.13. Install it from the
`retrieval-bench` directory.

```bash
pip install -e .
```

For the vLLM embedding adapter or the Qwen3 reranker, use Linux with Python
3.10 through 3.13 and install the optional `vllm` extra. This extra pins
`vllm==0.23.0`. Only the synchronous Qwen3 `rerank()` wrapper needs
Python 3.11 or later for `asyncio.Runner`. The evaluation pipelines use
`arerank()`.

```bash
pip install -e ".[vllm]"
```

### Model dependencies

The package requires `transformers>=4.56.0`. If your model uses FlashAttention,
install it after the package.

```bash
pip install flash-attn==2.6.3 --no-build-isolation
```

The `nemotron-colembed-vl-8b-v2` model requires a newer transformers release:

```bash
pip install transformers==5.0.0rc0
pip install flash-attn==2.6.3 --no-build-isolation
```

## Dense retrieval

Retrieval-only evaluation with a pluggable backend. The `--backend` flag
selects which retriever to use.

```bash
retrieval-bench evaluate dense-retrieval \
  --dataset-name bright/biology \
  --backend llama-nv-embed-reasoning-3b

retrieval-bench evaluate dense-retrieval \
  --dataset-name browsecomp_plus \
  --backend qwen3-embedding-0.6b

retrieval-bench evaluate dense-retrieval \
  --dataset-name trqa/ecommerce \
  --backend qwen3-embedding-0.6b \
  --split test

retrieval-bench evaluate dense-retrieval \
  --dataset-name vidore/vidore_v3_hr \
  --backend llama-nemotron-embed-vl-1b-v2 \
  --language english

retrieval-bench evaluate dense-retrieval \
  --dataset-name vidore/vidore_v3_hr \
  --backend nemotron-colembed-vl-8b-v2 \
  --language english
```

Backend-specific overrides can be passed via `--pipeline-args` JSON:

```bash
retrieval-bench evaluate dense-retrieval \
  --dataset-name bright/biology \
  --backend llama-nv-embed-reasoning-3b \
  --pipeline-args '{"model_id":"~/checkpoints/my_model","max_scoring_batch_size":2048}'
```

### Multi-rank GPU selection

With the default `cuda` device, workers use their local rank as the GPU index.
When Slurm assigns one GPU per task (`SLURM_GPUS_PER_TASK=1`), a worker whose
`LOCAL_RANK` matches `SLURM_LOCALID` uses `cuda:0` if it sees only one GPU.
With other launchers that isolate one GPU per worker, pass
`--retriever-device cuda:0` explicitly.

### Remote embeddings

To use an OpenAI-compatible NVIDIA NIM embedding endpoint, set both
`EMBEDDING_OPENAI_BASE_URL` and `EMBEDDING_OPENAI_API_KEY` in your environment.
Select the `nim-openai` adapter when you run the evaluation.

```bash
retrieval-bench evaluate dense-retrieval \
  --dataset-name bright/biology \
  --backend llama-nemotron-embed-1b-v2 \
  --backend-adapter nim-openai \
  --pipeline-args '{"deployment_revision":"v2"}'
```

Corpus embeddings and query traces use a deployment fingerprint derived from
the endpoint URL and the optional `deployment_revision` value. The fingerprint
excludes URL credentials, query parameters, and fragments. Change
`deployment_revision` when you update the model or preprocessing at the same
URL to prevent reuse of earlier embeddings and traces.

### BrowseComp-Plus and TRQA

Additional text retrieval datasets:

- `browsecomp_plus`: loads BrowseComp-Plus once and scores the same run against both `gold_docs` and `evidence_docs`. The result JSON stores side-by-side metric blocks under `aggregated_metrics.by_qrels.gold.overall` and `aggregated_metrics.by_qrels.evidence.overall`; the one-shot run has no top-level primary metric block.
- `browsecomp_plus/gold` and `browsecomp_plus/evidence`: force one qrels mode as the primary qrels while still recording the dual-qrels payload.
- `trqa/wiki1`, `trqa/wiki2`, `trqa/ecommerce`: Total Recall QA domains. `wiki1` and `wiki2` load the `wiki_partial` corpus split and share the `trqa__wiki_partial` corpus cache key. The `test` split is decrypted at load time; `validation` is plaintext. Result and trace dataset slugs include the split, e.g. `trqa__wiki1__test` and `trqa__wiki1__validation`.

BrowseComp-Plus and TRQA are English-only in this integration.

### ANN search

Dense pooled backends can opt into an ANN backend. `retrieval-bench` supports `ann_backend=faiss`, implemented as a CPU Flat FAISS search index:

```bash
retrieval-bench evaluate dense-retrieval \
  --dataset-name trqa/wiki1 \
  --backend qwen3-embedding-0.6b \
  --top-k 1000 \
  --ann-backend faiss
```

ANN search defaults off (`ann_backend=none`), so existing BRIGHT/ViDoRe runs keep exact torch scoring unless `--ann-backend faiss` is set. ANN-enabled default artifact names include an `ann_faiss_flat` suffix, so results, traces, TREC run tags, and agentic raw logs do not collide with exact torch-scoring runs. FAISS indexes are written separately under `cache/faiss/<model>/<corpus>/<embedding_run_key>/<faiss_run_key>/`, where `<faiss_run_key>` is a CPU Flat index key plus a 10-character hash. The final index is saved as `index.faiss`.

FAISS builds are atomic but not resumable: the final `index.faiss` is written only after the add loop completes. `trqa/wiki1` and `trqa/wiki2` both load `wiki_partial` and cache under `trqa__wiki_partial`, so one FAISS build per backend serves both query sets.

## Agentic retrieval

Dense retrieval augmented with an LLM agent that iteratively refines results.

```bash
retrieval-bench evaluate agentic-retrieval \
  --dataset-name bright/biology \
  --backend llama-nv-embed-reasoning-3b \
  --llm-model your-llm-model \
  --num-concurrent 10

retrieval-bench evaluate agentic-retrieval \
  --dataset-name vidore/vidore_v3_hr \
  --backend llama-nemotron-embed-vl-1b-v2 \
  --llm-model your-llm-model
```

By default the pipeline reads `OPENAI_API_KEY` and `OPENAI_BASE_URL` from
environment variables. Override them via `--pipeline-args`:

```bash
retrieval-bench evaluate agentic-retrieval \
  --dataset-name bright/biology \
  --backend llama-nv-embed-reasoning-3b \
  --llm-model your-llm-model \
  --pipeline-args '{"api_key":"os.environ/MY_KEY","base_url":"os.environ/MY_URL"}'
```

### Available backends

| Backend | Retriever |
|---------|-----------|
| `llama-nv-embed-reasoning-3b` | NeMo Reasoning dense retriever |
| `llama-nemoretriever-colembed-3b-v1` | ColEmbed late-interaction retriever |
| `llama-nemotron-embed-vl-1b-v2` | Nemotron Embed VL 1B v2 (multimodal dense) |
| `nemotron-colembed-vl-8b-v2` | Nemotron ColEmbed VL 8B v2 (multimodal late-interaction) |

## Utilities

```bash
retrieval-bench evaluate utils list-datasets
retrieval-bench evaluate utils list-backends
retrieval-bench evaluate utils report-results --results-dir results/my_run
retrieval-bench evaluate utils compare-results --results-dirs results/run_a --results-dirs results/run_b
```

`compare-results`, `report-token-usage`, and `purge-llm-error-traces` accept a
comma-separated `--datasets` filter. Use registered dataset names or result
filenames without `.json`, including custom dataset filenames. For example,
`--datasets my_dataset` selects only `my_dataset.json`.

Without a filter, these commands include registered datasets and datasets
discovered from JSON filenames in the supplied results directories.
`--all-datasets` selects the same set and overrides `--datasets`.
`purge-llm-error-traces` previews deletions by default. Deleting traces requires
both `--no-dry-run` and `--yes`. For a custom trace root, also pass
`--traces-dir PATH`. Cleanup checks the saved root against this directory
(default `traces`) and refuses to follow symbolic links to other directories.
The trace run must match the results directory name. If you renamed the
directory, pass the original run name with `--trace-run-name`.

### Trace caching

Evaluation writes one JSON trace per query:

```text
traces/<trace_run_name>/<dataset_slug>/<query_id>.json
```

If `--trace-run-name` is omitted, the evaluator uses a default run name derived
from the effective pipeline and models:

```text
<pipeline_kind>__<retriever_short>[__rerank_<reranker_short>][__<llm_short>]
```

For example, one-shot dense retrieval uses `oneshot_retrieval__<retriever>`,
while agentic retrieval with a reranker and LLM includes those model names in
the trace run directory. Pass `--trace-run-name` when you need an explicit,
stable trace path.

Trace reuse has two checks:

1. The expected trace file must exist at the current run-name, dataset-slug, and
   query-id path.
2. The trace must contain a `trace_output_config_hash` matching the current run.

The hash is built from the effective dataset, split, language, query id/query
text hash, pipeline kind/class/model/backend/top-k/init info, reranker config,
agent config, selected LLM config, and trace schema version. Timing and other
volatile runtime fields are excluded. Editing the agent system prompt template
invalidates agent traces. For local BEIR datasets, changing document IDs or
text also invalidates the corpus index and query traces.

### Trace Cache Compatibility

This change intentionally breaks automatic reuse of some older traces. Existing
trace files are left in place, but they may become cache misses for either of
these reasons:

- Previous default trace run names may not match the new default
  `<pipeline_kind>__<retriever_short>[__rerank_<reranker_short>][__<llm_short>]`
  convention.
- Legacy traces that do not include `trace_output_config_hash` are rejected
  instead of being reused, because the evaluator can no longer prove that their
  retrieval outputs match the current effective configuration.

The evaluator reports rejected trace counts and reasons in `_infos.tracing`, for
example `missing_trace_output_config_hash` or
`trace_output_config_hash_mismatch`. Expensive old traces can still be kept for
audit/debugging, but there is no automatic migration path for treating hashless
legacy traces as valid cache hits.
