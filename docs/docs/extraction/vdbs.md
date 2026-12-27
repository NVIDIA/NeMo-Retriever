# Vector databases

Use this documentation to learn how [NeMo Retriever Library](overview.md) stores extracted embeddings and uploads data to vector databases.

## On this page { #on-this-page }

- [Overview](#overview)
- [Keep the embedding model aligned](#lancedb-embedding-model-compatibility)
- [LanceDB Overview](#why-lancedb)
- [Upload to LanceDB](#upload-to-lancedb)
    - [Return a batch ingest summary](#batch-ingest-summary)
    - [Direct LanceDB ingest and retrieval](#direct-lancedb-ingest-and-retrieval)
- [Semantic retrieval](#semantic-retrieval)
- [Metadata and filtering](#metadata-and-filtering)
- [LanceDB deployment characteristics](#lancedb-deployment-characteristics)
- [Upload to a Custom Data Store](#upload-to-a-custom-data-store)
- [Vector database partners](#vector-database-partners)
    - [Backends with `VDB` implementations](#vdb-backends-implementations)
    - [RAG Blueprint and partner vector stores](#rag-blueprint-and-partner-vector-stores)
    - [More information (embeddings & custom `VDB`)](#vector-database-partners-more-info)
- [Related Topics](#related-topics)

## Overview { #overview }

NeMo Retriever Library supports extracting text representations of various forms of content,
and ingesting to a vector database. [LanceDB](https://lancedb.com/) is the vector database backend for storing and retrieving extracted embeddings.

The data upload task (`vdb_upload`) converts embedded graph rows to canonical
vector database records and passes them to LanceDB. LanceDB runs embedded in the
NeMo Retriever Library process.

The vector database stores only the extracted text representations of ingested data.
It does not store the embeddings for images.

!!! tip "Storing Extracted Images"

    To persist extracted images, tables, and chart renderings to disk or object storage, use the `store` task in addition to `vdb_upload`. The `store` task supports any fsspec-compatible backend (local filesystem, S3, GCS, and other object stores). For details, refer to [Store Extracted Images](nemo-retriever-api-reference.md).

NeMo Retriever Library supports uploading data through `.vdb_upload()` on `create_ingestor(...)` ([Python API guide](nemo-retriever-api-reference.md)) and through the public `retriever ingest` CLI.

- **Python SDK ingest** (`.vdb_upload()` on `create_ingestor(...)`) persists embeddings to LanceDB with default URI `lancedb` and default table `nemo-retriever`. Default `Retriever()` queries that same table.
- **Local and batch CLI ingest** (`retriever ingest`, `retriever ingest local`, `retriever ingest batch`) persist embeddings to LanceDB (default URI `lancedb`, table `nemo-retriever`).
- **Service CLI ingest** (`retriever ingest service`) writes to service-configured storage.

The Python SDK and the local CLI share the same LanceDB default table. Pass an explicit URI and table name at ingest and at query time only when you need a non-default location.

For supported modes and target storage, refer to the [Retriever CLI](https://github.com/NVIDIA/NeMo-Retriever/tree/26.08.1/nemo_retriever/docs/cli).

`.vdb_upload()` does not generate embeddings. For dense SDK ingestion, include `.embed()` in the pipeline:

```python
from nemo_retriever import create_ingestor


result = (
    create_ingestor(run_mode="inprocess")
    .files(["document.pdf"])
    .extract(extract_text=True)
    .embed()
    .vdb_upload()
    .ingest()
)
```

Bare `.vdb_upload()` writes to table `nemo-retriever`. Default `Retriever()`
queries that table.

By default, `.vdb_upload()` creates new or overwritten tables as hybrid tables, with a full-text search index on `text` next to the vector index. When it appends, it keeps the existing table's mode. To create a dense-only table, set `"hybrid": False` in `vdb_kwargs`.

`.vdb_upload()` indexes a new or overwritten table in full. When it appends to an existing table, it updates the existing indexes instead of rebuilding them:

- Searches scan rows that are not indexed yet, so they return new rows right away.
- After the unindexed rows exceed both 1,000 rows and 10% of the indexed rows, upload adds them to the existing indexes without retraining.
- Upload rebuilds the indexes after the table doubles in rows since the last full build, or when you change the index type, metric, or full-text search language.

`.embed()` writes each vector to `EmbedParams.output_column` (default `embedding`) as a list of `float32` values. Its corresponding error column (default `embedding_error`) is null on success or when there is no embeddable content. It contains a one-line message only when embedding fails.

By default, upload reads vectors from `embedding`; when `.embed()` uses a custom `EmbedParams.output_column`, upload reads from that column. If you omit `.embed()`, a custom stage must write its vectors to `embedding`. In that case, set `embedding_model_name` in `vdb_kwargs` so that `Retriever` can verify query compatibility. Dense upload fails closed if any searchable row in a nonempty batch is missing an embedding. This includes a mixed batch where other rows have embeddings: the library raises `VdbUploadError`, a `ValueError` subclass, without committing the embedded subset. An extraction that produces no content completes without uploading records. For automatic handling of overlength text before upload, refer to [Text inputs that exceed the model limit](embedding.md#text-input-overflow).

## Keep the embedding model aligned { #lancedb-embedding-model-compatibility }

Dense and hybrid retrieval require query and stored vectors from the same embedding model. New LanceDB tables record the canonical model in `nemo_retriever.embedding_model_name`. In the Python API, `.embed().vdb_upload()` resolves the concrete local checkpoint and immutable revision after selecting the embedding backend. The embedding actor and LanceDB writer share that identity, including when you omit the model override. Explicit `embedding_model_name` settings in `vdb_kwargs` remain authoritative. Remote and CPU embedding defaults remain unchanged. A local `Retriever` uses the recorded model and revision automatically and rejects an explicit query model that differs from it. Dense and hybrid queries also reject legacy or third-party tables that do not contain this metadata because compatibility cannot be verified. Local sparse retrieval is exempt because it does not create a dense query vector.

The local, remote, and Helm embedding defaults on this development branch are Nemotron 3.5 Embed 1B. Nemotron 3 Embed 1B is no longer a registered model, so rebuild and re-ingest a table that records it. A default change does not migrate an existing table. Before you change the model used by a persistent table:

1. Back up the LanceDB directory or persistent volume and retain the original corpus and ingest configuration.
2. To keep the existing embedding space, query a tagged table with its recorded model. For a service deployment, explicitly set `serviceConfig.vectordb.embedModel` to the model used to create the table before startup.
3. To adopt the new default, rebuild the table and re-ingest the complete corpus. For a CLI-managed table, run `retriever ingest` with the same URI and table name and pass `--overwrite` explicitly. Do not append new-model embeddings to the old table.

New local Nemotron 3.5 indexes record the resolved precision-specific checkpoint and its pinned revision. Query uses that recorded identity rather than choosing a different precision from the current GPU. BF16 and NVFP4 checkpoint IDs remain distinct for index compatibility checks.

Single-node Ray batch execution uses the driver's visible CUDA devices for automatic checkpoint selection. With `vllm`, it selects NVFP4 only when every visible device has compute capability major 10 or later, and BF16 otherwise. An explicit precision checkpoint remains unchanged. The worker, writer, and later query share the selected checkpoint and revision.

An untagged dense or hybrid table must be rebuilt; selecting a model cannot establish which embedding space its existing vectors use. The dedicated VectorDB service checks its configured legacy table during startup and checks collection-scoped tables when they are read or written. Rebuild or replace persisted tables before access, or retain the old model configuration for a tagged table.

## LanceDB Overview { #why-lancedb }

LanceDB is optimized for low-latency retrieval in this stack:

- **Lance columnar format** — Data is stored in Lance files, an Arrow/Parquet-style analytics layout optimized for fast local scans and indexed retrieval. This reduces serialization overhead compared with a separate database server.
- **IVF_HNSW_SQ index** — Vectors are scalar-quantized (SQ) within an IVF-HNSW index, compressing them for faster search with lower memory bandwidth cost.
- **Embedded runtime** — LanceDB runs in-process, so you do not run extra vector-database containers for the default path. Fewer moving parts to start, configure, and maintain.

This combination of file format, index strategy, and in-process runtime supports the latency characteristics described in benchmarks.



## Upload to LanceDB { #upload-to-lancedb }

LanceDB uses the `LanceDB` operator class from the client library. You can configure it through the Python API or the CLI.

### CLI

The following command runs local ingest into the default LanceDB table `nemo-retriever`:

```bash
retriever ingest ./data/multimodal_test.pdf
```

Use `--lancedb-uri` and `--table-name` on the local and batch commands when you need a non-default LanceDB location. For modes and flags, refer to the [Retriever CLI](https://github.com/NVIDIA/NeMo-Retriever/tree/26.08.1/nemo_retriever/docs/cli).

### Programmatic API (Python)

`GraphIngestor.vdb_upload()` selects LanceDB when you omit `vdb_op`. `VdbUploadParams.vdb_op` defaults to `"lancedb"`. Passing `vdb_op="lancedb"` is optional explicitness, not a requirement.

For URI, table name, and other parameters, refer to the [Python API guide](nemo-retriever-api-reference.md).

### Return a batch ingest summary { #batch-ingest-summary }

Batch `.ingest()` returns a one-row pandas `DataFrame` with counts by default
when the pipeline ends in a streaming-capable VDB upload and uses
`error_policy="raise"` with `return_failures=False`. It does not retain each
consumed batch for the final result. The default local LanceDB configuration
supports this path.

Pass `return_results=True` when you need the full records for inspection or
further processing. Omitting the setting or passing `None` keeps full records
for other graph configurations. Refer to
[Choose whether to return result rows](nemo-retriever-api-reference.md#return-ingest-results)
for the defaults across run modes.

The following example writes to the default local LanceDB table and returns
a summary.

```python
from nemo_retriever import create_ingestor

summary = (
    create_ingestor(run_mode="batch")
    .files(["document.pdf"])
    .extract(extract_text=True)
    .embed()
    .vdb_upload()
    .ingest()
)
print(summary)
```

The summary contains these columns.

| Column | Meaning |
| --- | --- |
| `input_rows` | Rows received by the VDB upload stage. |
| `submitted_records` | Canonical records passed to the backend. |

When no rows reach the upload stage, both counts are zero.
Backend filtering or retry handling can change how many rows are written,
so `submitted_records` is not a count of newly stored rows.

Explicit `return_results=False` requires a final VDB upload stage that supports
streaming ingest, `error_policy="raise"`, and `return_failures=False`. The default local LanceDB
configuration supports it. For supported LanceDB locations, refer to
[streaming ingest](#vdb-backends-implementations). Batch summary mode keeps the
existing [raise error policy coverage](nemo-retriever-api-reference.md#what-the-raise-error-policy-covers).

Direct `RayDataExecutor.ingest()` also selects summary mode by default when
its graph has one streaming-capable VDB upload as the final stage. Other
executor graphs return full records. Pass `return_results=True` to retain
the records, or `False` to require a supported terminal VDB write.

When the only input is blank inline text, summary mode validates the pipeline
and VDB backend before returning zero counts. Invalid backend configuration
raises an error. With explicit `return_results=False`, missing streaming
support or a stage after VDB upload also raises an error.
Valid blank input does not start Ray or write to the VDB.

### Per-request service destinations

For a per-request `.vdb_upload()` sink in service mode, set `vdb_kwargs.uri` to an explicit destination, such as `s3://corpus/lancedb`.
The service validates its scheme against `pipeline_overrides.sinks.vdb_uri_schemes` in `retriever-service.yaml` before forwarding that destination to LanceDB.
Per-request vector database overrides are disabled when this allowlist is empty.

The service accepts `vdb_kwargs.lancedb_uri` as a compatibility alias and normalizes it to `uri`.
If you supply both fields, their values must match.
Conflicting values, missing destinations, empty destinations, and non-string destinations return HTTP `400`, including when the allowlist contains `"*"`.
A destination with a disallowed scheme returns HTTP `403`.

Service requests require an explicit destination and do not fall back to the local `lancedb` directory.
The local Python and CLI defaults described above still apply outside service mode.

### Direct LanceDB ingest and retrieval { #direct-lancedb-ingest-and-retrieval }

You can also construct a `LanceDB` instance and call `run` and `retrieval` directly. This is the optional low-level path. Prefer `.vdb_upload()` for typical ingest.

Pass `return_results=True` to graph `.ingest()` when you need a pandas
`DataFrame` of flat rows for a separate upload. Use the following input shapes:

- `LanceDB.run()` expects nested client record batches: a `list` of batches, and each batch is a `list` of record dictionaries. Convert graph or `DataFrame` rows with `to_client_vdb_records()` before you call `run()`.
- `LanceDB.run()` does not accept the graph `DataFrame` or a flat `list` of dictionaries from `DataFrame.to_dict("records")`.
- `LanceDB.retrieval()` takes precomputed query vectors. Pass a `list` of embedding vectors whose length matches `vector_dim`. For query strings, use [`Retriever.query`](nemo-retriever-api-reference.md).
- A direct `IngestVdbOperator` call accepts the same flat `DataFrame` or graph rows. It converts them with `to_client_vdb_records()` and then calls `run()`.

The following example uses a two-dimensional fixture so you can copy it without a GPU or embedding NIM:

- Replace `graph_rows` with your `.ingest(return_results=True)` `DataFrame` when you already have embeddings.
- Set `vector_dim` to your embedding length. The `LanceDB` default `vector_dim` is 2048.
- The fixture sets `create_index=False` so the one-row table is written without building the default `IVF_HNSW_SQ` index. Default ingest builds that index.

For the ingestion contract, refer to the [Vector DB operators and LanceDB README](https://github.com/NVIDIA/NeMo-Retriever/blob/26.08.1/nemo_retriever/src/nemo_retriever/common/vdb/README.md#ingestvdboperator-ingestion).

Copy this example to write one row and retrieve at least one hit.

```python
import pandas as pd

from nemo_retriever.common.vdb.lancedb import LanceDB
from nemo_retriever.common.vdb.records import to_client_vdb_records
from nemo_retriever.operators.vdb import IngestVdbOperator

# Graph rows after extract and embed. Substitute your .ingest(return_results=True) DataFrame.
graph_rows = pd.DataFrame(
    [
        {
            "text": "hello from graph",
            "embedding": [1.0, 0.0],
            "path": "graph.pdf",
            "page_number": 2,
            "metadata": {},
        }
    ]
)

vdb = LanceDB(
    uri="./lancedb_data",
    table_name="nemo-retriever",
    vector_dim=2,
    create_index=False,
)

records = to_client_vdb_records(graph_rows)
vdb.run(records)

queries = [[1.0, 0.0]]
docs = vdb.retrieval(queries, top_k=10)

operator = IngestVdbOperator(
    vdb=LanceDB(
        uri="./lancedb_data_operator",
        table_name="nemo-retriever",
        vector_dim=2,
        create_index=False,
    )
)
operator(graph_rows)
```

Query ingested tables with `LanceDB.retrieval()` (precomputed vectors) or with [`Retriever.query`](nemo-retriever-api-reference.md) (embeds the query string for you). Optional `where` predicates and client-side filters are documented under [Metadata and filtering](#metadata-and-filtering).

To use a custom operator, pass a `VDB` instance as `vdb` to `IngestVdbOperator` (refer to [Build a Custom Vector Database Operator](https://github.com/NVIDIA/NeMo-Retriever/blob/26.08.1/examples/building_vdb_operator.ipynb)).

## Semantic retrieval { #semantic-retrieval }

Semantic retrieval uses dense embeddings to find content that is similar in meaning to a query. In NeMo Retriever Library, the default vector path is LanceDB. Use these resources together with the sections on this page:

- [Metadata and filtering](#metadata-and-filtering) for custom metadata at ingest and filtered retrieval
- [Concepts](concepts.md) for broader pipeline and search patterns
- [Use the NeMo Retriever Library Python API](nemo-retriever-api-reference.md) for `Retriever.query` and `LanceDB.retrieval` parameters
- [Workflow: Agentic retrieval](workflow-agentic-retrieval.md) for the LLM-driven ReAct query path over the same LanceDB table

**Evaluation** — For evaluation and metrics, refer to [Evaluate on your data](evaluate-on-your-data.md).

## Metadata and filtering { #metadata-and-filtering }

Refer to the [metadata filtering notebook](https://github.com/NVIDIA/NeMo-Retriever/blob/26.08.1/examples/nemo_retriever_retriever_query_metadata_filter.ipynb) for an end-to-end example of adding custom metadata fields to your documents and filtering retrieval results with that metadata.

## LanceDB deployment characteristics { #lancedb-deployment-characteristics }

| Aspect              | LanceDB                                      |
|---------------------|----------------------------------------------|
| Runtime model       | Embedded (in-process)                        |
| External services   | None for the vector store itself             |
| Helm / extra stack  | Not required for LanceDB (default path)      |
| Index type          | IVF_HNSW_SQ (default)                        |
| Persistence         | Lance files on disk under your configured URI |



## Upload to a Custom Data Store { #upload-to-a-custom-data-store }

You can ingest to other data stores through `.vdb_upload()` on `create_ingestor(...)`;
however, you must configure other data stores and connections yourself.
NeMo Retriever Library does not provide connections to other data sources.

## Vector database partners { #vector-database-partners }

NeMo Retriever Library integrates with vector databases used for RAG collections. The sections above focus on LanceDB as the shipped backend. This section lists that backend and how partner or custom `VDB` subclasses plug into graph operators. For chunking behavior, refer to [Chunking](concepts.md#chunking).

### Backends with `VDB` implementations (retriever adapters) { #vdb-backends-implementations }

NeMo Retriever graph operators [`IngestVdbOperator`](https://github.com/NVIDIA/NeMo-Retriever/blob/26.08.1/nemo_retriever/src/nemo_retriever/operators/vdb.py) and [`RetrieveVdbOperator`](https://github.com/NVIDIA/NeMo-Retriever/blob/26.08.1/nemo_retriever/src/nemo_retriever/operators/vdb.py) wrap concrete classes that implement the [`VDB`](https://github.com/NVIDIA/NeMo-Retriever/blob/26.08.1/nemo_retriever/src/nemo_retriever/common/vdb/adt_vdb.py) interface (`run` for ingest, `retrieval` for search). The library ships one first-party backend:

| Backend | Project | Implementation |
|---------|---------|----------------|
| **LanceDB** | [LanceDB](https://lancedb.com/) · [documentation](https://lancedb.github.io/lancedb/) | [`lancedb.py`](https://github.com/NVIDIA/NeMo-Retriever/blob/26.08.1/nemo_retriever/src/nemo_retriever/common/vdb/lancedb.py) — default `vdb_op` is `"lancedb"`. |

`GraphIngestor.vdb_upload()` selects LanceDB when `vdb_op` is omitted. Refer to [Upload to LanceDB](#upload-to-lancedb).

To integrate another vector database, subclass [`VDB`](https://github.com/NVIDIA/NeMo-Retriever/blob/26.08.1/nemo_retriever/src/nemo_retriever/common/vdb/adt_vdb.py) and pass your operator instance as `vdb` (refer to [Build a Custom Vector Database Operator](https://github.com/NVIDIA/NeMo-Retriever/blob/26.08.1/examples/building_vdb_operator.ipynb)).

`VDB.stream_ingest(records)` is an optional, non-abstract batch-ingest
capability. Backends opt in by setting `supports_stream_ingest = True` and
implementing `stream_ingest(records)`. The method receives a lazy, single-pass
iterable of canonical NeMo Retriever Library record dictionaries. It must
consume the iterable synchronously and to exhaustion, and must not retain it.
Ray, pandas, Arrow, and backend-specific objects do not cross this interface.
The converter can discover an invalid later row, including a searchable row
without an embedding, only when it exhausts the iterator. An opt-in backend
must treat an exception from the record iterator as failure of the complete
write and must not commit the consumed prefix. LanceDB enforces this contract
by passing all bounded Arrow batches through one native table mutation.

Existing custom backends retain the global-batch `VDB.run(records)` path unless
they opt in. For LanceDB, ordinary fixed-table configurations with scheme-less
local paths or authority-free `file:///` URIs use bounded Arrow batches. Remote
stores and private service schemas retain the
global-batch path.

For Ray batch ingestion, configure LanceDB streaming behavior in the LanceDB
`vdb_kwargs`:

| Setting | Behavior |
| --- | --- |
| `stream_batch_bytes` | Maximum Arrow bytes in one packed batch. The default is 256 MiB. |
| `stream_optimize` | Runs LanceDB optimization after a successful streamed write. The default is `False`. |
| `stream_operation_id` | Enables durable retries for one caller-persisted operation ID. The identity covers stored rows after configured filtering and table-result settings. The default is `None`. |
| `worker_write_rows` | Maximum rows per write call (one Lance fragment each) on the worker-native path. Must be a positive integer. The default is `2048`. |

Without `stream_operation_id`, LanceDB keeps bounded Arrow packing and applies
the records with one table mutation. This default stores no durable idempotency
history, so retries have the same scope as legacy `run()`.

When you set `stream_operation_id`, persist it before the first attempt and
reuse it for every retry that produces the same stored rows and table-result
settings. Records dropped by configured filtering are not part of this
identity. LanceDB retains the success marker indefinitely so a reconstructed
backend can recognize the completed operation.

If an explicit append commits but its durable data marker is not recorded,
LanceDB fails closed. Do not replay the append. Inspect the committed version
named in the error, confirm that it contains the intended rows, complete the
configured index and optimization maintenance, and then delete the named
pending tag only after reconciliation.

Retry an overwrite, create, or other recoverable finalization failure only when
the exception instructs you to resume with the original explicit
`stream_operation_id`. If the original attempt did not set an ID, do not replay
records after a known commit and finalization failure.

The streaming and worker-native paths use `stream_batch_bytes` and
`stream_optimize`. `stream_operation_id` applies to the streaming path, and
`worker_write_rows` controls the worker-native path. Legacy `run()` calls
reject non-default streaming settings instead of ignoring them.

When you call `ingest(return_results=False)` to create a local LanceDB table,
or to replace one with `overwrite=True`, without `stream_operation_id`, the
Ray workers write the table. Appends to an existing table and writes with
`stream_operation_id` use the streaming path. Ray write actors project each
block and write it as Lance fragments with the same page layout as the streaming
writer. The driver receives only fragment receipts, commits one table version, and
then runs the same index build and validation as the streaming path. Hybrid tables
get their full-text index in that step. When `vector_dim` is `None`, each write
actor infers the width, and the commit fails when the actors disagree.
Write actors run on the Ray node of the driver and write their fragments to a
staging directory beside the table. The driver commit moves them into the table.
A write that fails, is rejected (for example because searchable rows have no
embeddings), or is interrupted before the commit leaves no files in the table: its staging
directory is deleted, and the next write to the table deletes one left by a
killed process. If the commit itself fails, the files it moved are deleted. They
stay when the table version changed, because the commit can then have landed, or
when the table can't be read. Files that stay but that no version references are unused. As on the streaming path, writes to one table
run one at a time.

Sparse (full-text only) tables and sidecar metadata use the same worker writes.
The driver reads the sidecar file and sends its lookup to the write actors, so
the actors do not read the file.

`ingest(return_results=True)` uses the same worker writes. Ray computes the
pipeline output once, the workers write it, and the driver then returns the same
rows.

Remote stores (object storage and LanceDB Cloud) and the service's private table
schemas still use the driver write path.

`RayDataExecutor.build_dataset()` remains lazy and builds the complete legacy
graph, including the global VDB stage. In-process and service execution do not
select streaming ingest and retain their existing VDB dispatch.

### RAG Blueprint and partner vector stores { #rag-blueprint-and-partner-vector-stores }

Some deployments use a different vector store than the default LanceDB path on this page—for example the [NVIDIA RAG Blueprint](https://docs.nvidia.com/rag/latest/index.html) (Docker Compose or Helm) or a partner package that subclasses the same [`VDB`](https://github.com/NVIDIA/NeMo-Retriever/blob/26.08.1/nemo_retriever/src/nemo_retriever/common/vdb/adt_vdb.py) interface. Use the following public references when you wire those stacks to ingestion and retrieval:

| Vector store | Where to configure or implement |
|--------------|--------------------------------|
| **[Elasticsearch](https://www.elastic.co/elasticsearch)** | [Configure Elasticsearch as Your Vector Database for NVIDIA RAG Blueprint](https://docs.nvidia.com/rag/latest/change-vectordb.html) — compose profiles, environment variables, and Helm notes for the RAG Blueprint. |
| **[Pinecone](https://www.pinecone.io/)** | [Pinecone Configuration for Pinecone Enterprise RAG Blueprint](https://github.com/pinecone-io/nvidia-rag/blob/main/docs/pinecone-configuration.md) in the [`pinecone-io/nvidia-rag`](https://github.com/pinecone-io/nvidia-rag) repository. |
| **[Teradata](https://www.teradata.com/)** | [TeradataVDB (NVIDIA NIM Ingest integration)](https://docs.teradata.com/r/VMware/Teradata-Package-for-Generative-AI-Function-Reference/Vector-Store/NVIDIA-NIM-Ingest-Integration/TeradataVDB) — `teradatagenai.vector_store.teradataVDB.TeradataVDB` implements the NeMo Retriever ingestion `VDB` abstract class for Teradata Vector Store. |

Testing and release cadence for these integrations follow the owning project (RAG Blueprint, Pinecone sample repo, or Teradata Generative AI package), not the first-party LanceDB operator validated for NeMo Retriever Library on this page.

### More information (embeddings & custom `VDB`) { #vector-database-partners-more-info }

- [Metadata filtering notebook](https://github.com/NVIDIA/NeMo-Retriever/blob/26.08.1/examples/nemo_retriever_retriever_query_metadata_filter.ipynb) and the package [VDB README (metadata filtering)](https://github.com/NVIDIA/NeMo-Retriever/tree/26.08.1/nemo_retriever/src/nemo_retriever/common/vdb#metadata-filtering)
- [Multimodal embeddings (VLM)](embedding.md)
- [NeMo Retriever Text Embedding NIM](https://docs.nvidia.com/nim/nemo-retriever/text-embedding/latest/overview.html)
- [NVIDIA NIM catalog](https://build.nvidia.com/) for embedding and retrieval-related NIMs

!!! important

    NVIDIA documents and validates the first-party LanceDB operator for this library. If you integrate a different vector store, you are responsible for testing and maintaining that integration.

To implement a custom operator, follow the `VDB` abstract interface described in [Build a Custom Vector Database Operator](https://github.com/NVIDIA/NeMo-Retriever/blob/26.08.1/examples/building_vdb_operator.ipynb). For an overview of all customization paths (UDFs, graph pipelines, and embeddings), refer to [Customize & extend](customize-extend.md).

## Related Topics { #related-topics }

- [Metadata and filtering](#metadata-and-filtering)
- [Workflow: Agentic retrieval](workflow-agentic-retrieval.md)
- [Customize & extend](customize-extend.md)
- [Vector DB operators and LanceDB (source)](https://github.com/NVIDIA/NeMo-Retriever/tree/26.08.1/nemo_retriever/src/nemo_retriever/common/vdb)
- [Use the NeMo Retriever Library Python API](nemo-retriever-api-reference.md)
- [Retriever CLI](https://github.com/NVIDIA/NeMo-Retriever/tree/26.08.1/nemo_retriever/docs/cli)
- [Store Extracted Images](nemo-retriever-api-reference.md)
- [Environment Variables](environment-config.md)
- [Troubleshoot NeMo Retriever Extraction](troubleshoot.md)
