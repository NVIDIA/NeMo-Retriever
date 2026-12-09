# Customize & extend

NeMo Retriever Library ships with defaults tuned for strong recall on common document types. When those defaults are not enough, you can extend the library at several levels—from task keyword arguments on the fluent ingestor API through custom graph operators and vector-database adapters.

Use this page to choose an extension path and find the detailed guides in the repository.

The following table maps common needs to the right section:

| If you need to… | Start here |
|-----------------|------------|
| Tune extraction, chunking, embedding, or upload without new code | [Start with task configuration](#start-with-task-configuration) |
| Add a small Python transformation between pipeline stages | [User-defined functions (UDFs)](#user-defined-functions-udfs) |
| Build or reuse operators stage-by-stage | [Custom graph pipelines](#custom-graph-pipelines) |
| Store vectors in a backend other than LanceDB | [Custom vector databases](#custom-vector-databases) |

## On this page { #on-this-page }

- [Start with task configuration](#start-with-task-configuration)
- [User-defined functions (UDFs)](#user-defined-functions-udfs)
- [Custom graph pipelines](#custom-graph-pipelines)
- [Custom vector databases](#custom-vector-databases)
- [Related Topics](#related-topics)

## Start with task configuration { #start-with-task-configuration }

Most customization does not require new code. Chain tasks on `create_ingestor(...)` and pass keyword arguments to control extraction, chunking, embedding, and storage—for example `method`, chunking and splitting options on `.extract()`, `embed_modality` on `.embed()`, and `vdb_op` / `vdb_kwargs` on `.vdb_upload()`.

For parameter details, refer to the [Python API guide](nemo-retriever-api-reference.md). For chunking behavior and pipeline concepts, refer to [Concepts](concepts.md).

## User-defined functions (UDFs) { #user-defined-functions-udfs }

A **user-defined function (UDF)** wraps your Python logic as a first-class pipeline stage. In the graph model, `UDFOperator` turns a plain callable into an operator you can chain with built-in stages—for example to normalize HTML, apply a custom split, or call an external service between extract and embed steps.

Use UDFs when you need a small, self-contained transformation that is not covered by task keyword arguments.

### Repository guides

- [NeMo Retriever graph README — `UDFOperator`](https://github.com/NVIDIA/NeMo-Retriever/tree/26.08.1/nemo_retriever/src/nemo_retriever/graph#using-udfoperator) — API, lifecycle, and when to use `UDFOperator` versus a custom operator class
- [NimClient and custom NIM endpoints](https://github.com/NVIDIA/NeMo-Retriever/blob/26.08.1/nemo_retriever/developer_docs/nimclient.md#nimclient-and-custom-nim-endpoints) — call custom or self-hosted NIM microservices from UDF stages

## Custom graph pipelines { #custom-graph-pipelines }

When you need to compose pipelines stage-by-stage, reuse operators across workflows, or run the same graph in-process or with Ray Data, use the **graph execution model** instead of (or alongside) the fluent `GraphIngestor` API.

The graph package provides `AbstractOperator`, executors (`InprocessExecutor`, `RayDataExecutor`), and operator chaining with `>>`. Built-in ingestion operators live under `nemo_retriever.operators`; you can add your own operators or UDF stages anywhere in the chain.

By default, NeMo Retriever Library converts HTML to text with MarkItDown. To use your own HTML extractor, write a factory function that takes no arguments and returns a callable. The callable receives the original HTML bytes and returns text, which NeMo Retriever Library chunks with the configured `HtmlChunkParams` settings. An extractor that returns empty text produces no chunks for that document.

Select the factory by its import reference, in the form `package.module:factory`. The factory must be importable in every worker process. Each process calls the factory once and reuses the returned extractor, so configure models, endpoints, and credentials inside the factory, for example from environment variables. Use either of the following methods:

- On the command line, pass `--html-extractor package.module:factory` to `retriever ingest`.
- In Python, pass `html_params=HtmlChunkParams(extractor="package.module:factory")` to `.extract()`.

To customize HTML extraction in a Python graph, you can also construct `HtmlSplitActor` from `nemo_retriever.operators.extract.html.ray_data` with an `extractor` callable. An explicit callable takes precedence over `HtmlChunkParams.extractor`. The operator skips rows that encounter conversion errors by default. Set `raise_on_error=True` to propagate those errors to the caller.

For the full guide—including custom operator classes, executors, and graph shape constraints—refer to the [NeMo Retriever graph README](https://github.com/NVIDIA/NeMo-Retriever/tree/26.08.1/nemo_retriever/src/nemo_retriever/graph#nemo-retriever-graph).

## Custom vector databases { #custom-vector-databases }

The supported user path for vector storage is **[LanceDB](vdbs.md)** (`vdb_op="lancedb"`). That page covers upload, semantic retrieval, metadata filtering, and LanceDB deployment characteristics.

To integrate a different vector store, implement the [`VDB`](https://github.com/NVIDIA/NeMo-Retriever/blob/26.08.1/nemo_retriever/src/nemo_retriever/common/vdb/adt_vdb.py) interface and wire it through graph [`IngestVdbOperator`](https://github.com/NVIDIA/NeMo-Retriever/blob/26.08.1/nemo_retriever/src/nemo_retriever/operators/vdb.py) / [`RetrieveVdbOperator`](https://github.com/NVIDIA/NeMo-Retriever/blob/26.08.1/nemo_retriever/src/nemo_retriever/operators/vdb.py). NVIDIA validates the first-party LanceDB operator; you are responsible for testing and maintaining other backends.

### Repository guides

- [Vector DB package (source)](https://github.com/NVIDIA/NeMo-Retriever/tree/26.08.1/nemo_retriever/src/nemo_retriever/common/vdb) — `VDB` abstract base and LanceDB reference implementation

Partner and blueprint integrations (Elasticsearch, Pinecone, Teradata, and others) are summarized on [Vector databases — Vector database partners](vdbs.md#vector-database-partners).

## Related Topics { #related-topics }

- [Concepts — Pipeline and tasks](concepts.md#pipeline-and-tasks)
- [Vector databases](vdbs.md)
- [Multimodal embeddings (VLM)](embedding.md)
- [Python API guide](nemo-retriever-api-reference.md)
