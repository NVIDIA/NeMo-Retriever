# Performance Guide

This page is a starting point for NeMo Retriever Library performance tuning guidance.

## Scope

Use this guide to document practical recommendations for:

- Extraction throughput and latency tuning
- Task-level settings (for example `extract`, `caption`, and `embed`)
- Deployment-specific tuning for library mode and Kubernetes/Helm
- NIM endpoint sizing and concurrency settings
- Benchmarking methodology and repeatable test setups

## Capture configuration with benchmark results { #capture-benchmark-configuration }

!!! note "Unreleased API"

    Configuration reporting is under development and is not available in a
    released package.

For Python benchmarks in `inprocess` or `batch` mode, save
`ingestor.get_config(scope="last_run")` with each measurement. This report
captures the configuration used for that ingestion attempt. A current
configuration snapshot can differ if you reconfigure the instance afterward.

The following example records elapsed ingestion time and configuration in
one JSON file. Replace `report.pdf` with a PDF that you supply. Set
`run_mode="inprocess"` to use the same pattern without Ray.

```python
import json
from pathlib import Path
from time import perf_counter

from nemo_retriever import create_ingestor

ingestor = (
    create_ingestor(run_mode="batch")
    .files(["report.pdf"])
    .extract(method="pdfium")
)

started = perf_counter()
try:
    result = ingestor.ingest()
finally:
    elapsed_seconds = perf_counter() - started
    benchmark = {
        "dataset_id": "my-corpus-v1",
        "elapsed_seconds": elapsed_seconds,
        "configuration": ingestor.get_config(scope="last_run"),
    }
    Path("benchmark.json").write_text(
        json.dumps(benchmark, indent=2, allow_nan=False),
        encoding="utf-8",
    )
```

Capture is always active; export occurs only when your script writes the
report. The `finally` block also preserves a report when ingestion raises.
Check the run status and coverage before comparing measurements. Batch
configuration includes the final scheduling settings, which can differ from
requested worker counts after resource preflight. Scheduled concurrency does
not establish how many actors ran concurrently throughout the measurement.

Keep the dataset version, input distribution, warmup procedure, cache state,
and relevant deployment information with the benchmark. Worker-internal
model settings and remote service configuration are not fully observed by the
report. Matching configuration does not guarantee equivalent runtime
conditions or outputs. Refer to
[Inspect ingestion configuration](nemo-retriever-api-reference.md#ingestor-configuration-report)
for snapshot semantics and reporting limits.

## Batch resource sizing

In batch mode, NeMo Retriever Library sizes unspecified Ray actor pools from Ray CPU and GPU resources. The library uses the resources that Ray reports as available immediately before it submits the pipeline. This prevents default extraction, OCR, and embedding pools from reserving more resources than the cluster can schedule.

For filesystem inputs, the library reserves CPU capacity for each Ray Data `ReadBinary` source task before it sizes actor pools. This reservation lets the input stage start instead of being blocked by persistent extraction actors. Inputs that are already Ray datasets, such as inline text rows, do not require this reservation.

When ingestion combines multiple extraction datasets, preflight also reserves 1 CPU for schema-normalization work. This keeps actor pools from occupying all CPU capacity before the datasets have compatible schemas.

Ray Data runs repartition steps as short tasks that each reserve 1 CPU. Repartition steps run before PDF extraction, page elements detection, table structure, and embedding when the matching batch size and repartition control are set. When a graph has repartition steps, preflight stops growing automatically sized actor pools before they reserve every CPU. It keeps the following CPUs free:

- 1 CPU for each repartition step, and 2 for each stage that needs the whole dataset in one batch.
- On hosts with at least 32 available CPUs, a margin of 10% of the available CPUs, rounded up, with a maximum of 8 CPUs.
- 1 CPU for the Ray driver and system processes.

For example, the default PDF graph on a single-GPU node with 32 CPUs keeps 3 + 4 + 1 = 8 CPUs free. Without this reserve, actor pools can reserve every CPU and repartition tasks cannot start, so no rows reach the GPU stages. Pools that you size explicitly, for example with `pdf_extract_workers` or `node_overrides`, are not reduced. If explicit pools leave less than the reserve, preflight logs a warning.

Each PDF extraction worker reserves 1 CPU by default because PDF page rendering is single-threaded. To change it, set `pdf_extract_num_cpus` in batch tuning or pass `--pdf-extract-cpus-per-task` to the CLI.

On hosts with 2 or more GPUs, the default page elements, OCR, and embedding pools give every GPU the same set of actors. This applies when the graph runs all three stages locally and has no other local GPU stage except table structure. Local table structure adds 1 table structure actor to every GPU. Graphs with page elements off, captioning, Nemotron Parse, audio, or a remote endpoint for page elements, OCR, embedding, or table structure keep the previous defaults. Any explicit `page_elements_workers`, `ocr_workers`, `embed_workers`, `gpu_page_elements`, `gpu_ocr`, or `gpu_embed` value also keeps the previous defaults for the other two stages. With table structure on, an explicit `table_structure_workers` or `gpu_table_structure` value also keeps the previous defaults. Ray places actors with fractional GPU requests on the first GPU with room, one pool after another. Each default GPU share fits exactly its actor count in the room that earlier pools leave, and the shares add up to 1.0 per GPU, so the pools spread across all GPUs:

| Smallest GPU memory | Page elements | OCR | Embedding |
|---|---|---|---|
| 72 GiB or more | 4 actors × 0.21 GPU | 2 actors × 0.06 GPU | 1 actor × 0.04 GPU |
| Less than 72 GiB, unknown, or GPUs on other Ray nodes | 1 actor × 0.51 GPU | 1 actor × 0.25 GPU | 1 actor × 0.24 GPU |

With local table structure, the graph runs page elements, table structure, OCR, and then embedding, and each GPU gets the following actors:

| Smallest GPU memory | Page elements | Table structure | OCR | Embedding |
|---|---|---|---|---|
| 72 GiB or more | 4 actors × 0.21 GPU | 1 actor × 0.09 GPU | 2 actors × 0.03 GPU | 1 actor × 0.01 GPU |
| Less than 72 GiB, unknown, or GPUs on other Ray nodes | 1 actor × 0.51 GPU | 1 actor × 0.25 GPU | 1 actor × 0.13 GPU | 1 actor × 0.11 GPU |

These pools apply only to the PDF graph. Text, HTML, image, audio, video, and automatic-detection graphs keep the previous defaults. GPU memory means the smallest free memory among the GPUs that Ray uses, as named by `CUDA_VISIBLE_DEVICES`. The library logs the chosen set and the reason at INFO. After the GPU actors start, it logs a WARNING if any of these pools has pending actors or an uneven number of actors on each GPU.

When these default pools apply, the page elements and embedding stages also skip their repartition steps, so rows arrive in the blocks that the previous stage produced. Ray Data runs too few of these repartition tasks to feed the larger GPU pools. Set `page_elements_repartition` or `embed_repartition` to keep a step.

A single GPU keeps 3 page elements and 3 OCR actors at 0.1 GPU each and 1 embedding actor at 0.2 GPU. Preflight grows each CPU-only pool to 2 actors per GPU or one eighth of its target, whichever is smaller, then grows the GPU pools, then shares the remaining CPUs.

The CPU stage that reshapes content before embedding (`CollapseContentToPageRows` or `ExplodeContentToRows`) targets 2 actors per GPU on hosts with 2 or more GPUs and 1 actor otherwise. Each reshape actor runs on one core, so a single actor can limit a multi-GPU run. Preflight grows the reshape pool after the GPU pools, so hosts with few CPUs per GPU keep 1 reshape actor. GPU shares only control placement; they do not limit GPU memory.

Known text inputs use a direct `TxtSplitActor` graph that targets up to 8 actors, limited by the available CPUs. Shared preflight can reduce this default when the same batch job requires other actor pools or task reservations.

Explicit `BatchTuningParams` worker counts and integer `node_overrides` concurrency values must fit the available Ray CPU and GPU budget, including required task reservations. For an explicit Ray actor-pool tuple, validation uses `minimum` for `(minimum, maximum)` or `initial` for `(minimum, maximum, initial)`. The library preserves the tuple's `maximum` so Ray can grow the pool as capacity becomes available.

Only automatically derived concurrency can be reduced. A node override that sets `batch_size` or other settings without `concurrency` leaves automatic concurrency sizing enabled. The library raises an error before submitting work if the plan is infeasible. Reduce `*_workers`, per-node concurrency, or a tuple's starting size, or wait for shared-cluster capacity before retrying.

### Override worker counts

The library does not read environment variables to set worker counts or CPU and GPU totals. `CUDA_VISIBLE_DEVICES` still controls which GPUs Ray can see. To limit GPU count, start a Ray cluster with a restricted GPU set, for example `CUDA_VISIBLE_DEVICES=0 ray start --head --num-gpus=1`.

Set explicit worker counts with batch-mode CLI flags or with `BatchTuningParams` on `.extract()` and `.embed()`.

The following CLI example sets worker counts for a batch ingest. Replace
`/path/to/your/pdfs` with a directory of PDF files that you supply.

```bash
retriever ingest batch /path/to/your/pdfs \
  --pdf-extract-workers 4 \
  --page-elements-workers 3 \
  --ocr-workers 3 \
  --embed-workers 2
```

The following Python example passes the same worker counts through `BatchTuningParams`:

```python
from pathlib import Path

from nemo_retriever import create_ingestor
from nemo_retriever.common.params import BatchTuningParams

documents = [str(Path("data/multimodal_test.pdf"))]

chunks = (
    create_ingestor(run_mode="batch")
    .files(documents)
    .extract(
        batch_tuning=BatchTuningParams(
            pdf_extract_workers=4,
            page_elements_workers=3,
            ocr_workers=3,
            ocr_inference_batch_size=8,
        )
    )
    .embed(
        batch_tuning=BatchTuningParams(
            embed_workers=2,
            embed_reshape_workers=4,
        )
    )
    .ingest()
)
```

Related batch-size, CPU, and GPU-per-actor flags are documented in the [CLI ingest options](https://github.com/NVIDIA/NeMo-Retriever/blob/26.08.1/nemo_retriever/docs/cli/README.md).

Use the Ray dashboard to verify the available-resource snapshot and the planned worker allocation when you tune throughput.

### Tune embedding preparation and remote requests

Embedding preparation, actor batches, and HTTP requests have separate concurrency and batch-size controls. Pass the following settings through `.embed(...)` in the Python API.

| Setting | Behavior |
| --- | --- |
| `batch_tuning.embed_reshape_workers` | Sets a positive concurrency limit for the CPU stages that collapse content into page rows or expand content into element rows before embedding. |
| `batch_tuning.embed_workers` | Sets the number of Ray embedding actors. |
| `batch_tuning.embed_batch_size` | Sets the number of rows in each Ray embedding actor batch. |
| `inference_batch_size` | Limits the number of inputs in each embedding inference batch. |
| `embed_inference_batch_size` | Adds a limit on the number of image-bearing inputs in each remote embedding HTTP request. |
| `nim_http_max_concurrent` | Caps concurrent remote embedding HTTP requests within each actor batch. |

Set `embed_reshape_workers` when CPU content preparation limits throughput. This setting applies to the named `CollapseContentToPageRows` and `ExplodeContentToRows` graph stages when present. When you do not set it, preflight sizes these stages from the GPU count and the CPU budget.

For remote image-bearing inputs, the request size is at most `min(inference_batch_size, embed_inference_batch_size)`. For example, `.embed(inference_batch_size=32, embed_inference_batch_size=8)` sends at most 8 image-bearing inputs per request. Select a multimodal model that your endpoint supports, as described in [multimodal embedding](embedding.md).

Benchmark these settings with representative documents. Monitor CPU capacity, endpoint GPU memory, HTTP errors, and output counts as you increase concurrency or batch sizes.

### Control row repartitioning

!!! note "Unreleased controls"

    These repartition controls are under development. They are not available
    in current NVIDIA `main` or a released package.

In batch mode, the following `BatchTuningParams` controls enable size-based Ray
repartitioning before each stage. Each control is on by default, except that `page_elements_repartition` and
`embed_repartition` are off when the default per-GPU pools apply. Set a control to `True` or `False` to
override its default.

| Stage | Control | Row-batch setting |
| --- | --- | --- |
| Page Elements | `page_elements_repartition` | `page_elements_batch_size` |
| Table Structure | `table_structure_repartition` | `table_structure_batch_size` |
| Embedding | `embed_repartition` | `embed_batch_size` |

When enabled and a stage has a positive batch size, the library uses that size
as `target_num_rows_per_block` before the stage runs. Set a control to `False`
to omit this derived block-size target. The stage still uses its configured
batch size and worker settings. Required grouping in other graph stages still
applies.

The following example disables these three block-size targets. Replace
`/path/to/your/document.pdf` with a PDF file that you supply.

```python
from nemo_retriever import create_ingestor
from nemo_retriever.common.params import BatchTuningParams

chunks = (
    create_ingestor(run_mode="batch")
    .files(["/path/to/your/document.pdf"])
    .extract(
        batch_tuning=BatchTuningParams(
            page_elements_repartition=False,
            table_structure_repartition=False,
        )
    )
    .embed(
        batch_tuning=BatchTuningParams(
            embed_repartition=False,
        )
    )
    .ingest()
)
```

For typed ingest plans, set the extraction controls in
`IngestExtractBatchOptions` and the embedding control in
`IngestEmbedBatchOptions`. These optional fields default to `None`, which
resolves to the defaults described above: on, except that page elements and
embedding skip their repartition steps when the default per-GPU pools apply.

Compare throughput, memory use, errors, and extracted outputs against a
representative baseline after changing these controls.

### Set the PDF extraction block size

In batch mode, the library repartitions pages before PDF extraction, targeting
`pdf_extract_batch_size` rows per Ray block. Each extraction task processes one
block. The target is best effort, so some blocks can hold fewer rows. To set the
block-size target separately from the batch size, use
`pdf_extract_rows_per_block` in `BatchTuningParams`. The default is `None`,
which keeps the target equal to `pdf_extract_batch_size`.

Larger blocks create fewer extraction tasks for the same pages. On long batch
jobs with many small tasks, fewer tasks can keep downstream stages busier. A
slow page costs more when it shares a larger block, because the other pages in
that task wait for it.

The following example keeps 4 pages per extraction batch and targets 16 pages
per extraction task. Replace `/path/to/your/document.pdf` with a PDF file that
you supply.

```python
from nemo_retriever import create_ingestor
from nemo_retriever.common.params import BatchTuningParams

chunks = (
    create_ingestor(run_mode="batch")
    .files(["/path/to/your/document.pdf"])
    .extract(
        batch_tuning=BatchTuningParams(
            pdf_extract_batch_size=4,
            pdf_extract_rows_per_block=16,
        )
    )
    .embed()
    .ingest()
)
```

For typed ingest plans, set `pdf_extract_rows_per_block` in
`IngestExtractBatchOptions`.

## Profile batch ingestion with Nsight Systems

Batch mode emits NVIDIA Tools Extension (NVTX) ranges from the driver and Ray
actor processes through the `nvtx` Python package, which is installed with NeMo
Retriever Library. These host annotations do not require PyTorch or a GPU.
Use NVIDIA Nsight Systems to correlate these semantic stages
with CUDA and operating system activity. Start with a representative, bounded
input because profiler tracing can increase runtime and report size.

Run a batch ingest under `nsys profile` as follows:

```bash
nsys profile \
  --trace=nvtx,cuda,osrt \
  --sample=none \
  --wait=all \
  --output=nrl-batch-profile \
  -- retriever ingest batch /path/to/your/pdfs
```

The command writes `nrl-batch-profile.nsys-rep`. Open the report in the Nsight
Systems graphical interface, or run `nsys-ui nrl-batch-profile.nsys-rep` on a
workstation with the interface installed. Search the timeline for `nrl.batch::`,
`nrl.model::`, and `nrl.remote::` to find the following ranges.

| Range | Interpretation |
| --- | --- |
| `nrl.batch::pipeline.ingest` | One complete `RayDataExecutor` run on the driver, including `return_results=False` summary mode. Use this range for batch pipeline wall-clock time. Driver-side setup before the run, such as building and normalizing manifest branch datasets, is outside this range. |
| `nrl.batch::pdf_split.batch` | One PDF split actor call that splits a batch of documents into single-page PDFs. |
| `nrl.batch::pdf_extract.batch` | One PDF extraction actor call that extracts text and images from a batch of pages. |
| `nrl.batch::page_elements.startup` | One Page Elements actor constructor. A backend that loads lazily can perform more startup work in the first batch. |
| `nrl.batch::page_elements.batch` | One Page Elements actor processing call. |
| `nrl.batch::table_structure.startup` | One Table Structure actor constructor. A backend that loads lazily can perform more startup work in the first batch. |
| `nrl.batch::table_structure.batch` | One Table Structure actor processing call. |
| `nrl.batch::ocr.startup` | One OCR actor constructor. A backend that loads lazily can perform more startup work in the first batch. |
| `nrl.batch::ocr.batch` | One OCR actor processing call. |
| `nrl.batch::embedding.startup` | One embedding actor constructor. A local embedding model loads here, including its vLLM engine, so this range includes the model load time. |
| `nrl.batch::embedding.batch` | One embedding actor processing call. |
| `nrl.batch::ray.materialize` | Materialization of a terminal Ray dataset into a pandas DataFrame. This range can include lazy upstream execution. |
| `nrl.batch::pipeline.terminal_stream` | Consumption of the lazy upstream pipeline and streaming of its records to the vector database backend. This range is not pure vector database time. |
| `nrl.batch::result.concat` | Concatenation of retained frames when the graph ends at a streaming vector database sink and at least one batch was consumed. This range is absent when the sink has downstream nodes or the input has no batches. |

Local and remote (endpoint-backed) Page Elements, Table Structure, OCR, and embedding actors emit the same ranges; for remote actors, the batch range includes network requests to the endpoint.

Local model operations also emit stable, decorator-based ranges. These ranges
wrap existing high-level methods, so they can include CPU input preparation,
one or more backend calls, and output processing. Compare them with CUDA
activity in the Nsight Systems timeline to isolate device execution.

| Range | Interpretation |
| --- | --- |
| `nrl.model::llama_nemotron_embed_vl.embed` | One local document text embedding operation. |
| `nrl.model::llama_nemotron_embed_vl.embed_queries` | One local query embedding operation. |
| `nrl.model::llama_nemotron_embed_vl.embed_images` | One local image embedding operation. |
| `nrl.model::llama_nemotron_embed_vl.embed_text_image` | One local paired text-image embedding operation. |
| `nrl.model::ocr_v2.invoke` | One end-to-end Nemotron OCR v2 wrapper call, including input conversion and all backend calls. This is the model used by the current local OCR actor. |
| `nrl.model::page_elements.invoke` | One local Page Elements model call, including the initialization check and model execution. Output scaling runs in the separate `postprocess` call, outside this range. |
| `nrl.model::table_structure.invoke` | One local Table Structure operation, including input preparation, model execution, and output scaling. |
| `nrl.model::vlm_captioner.caption_batch` | One local visual language model batch captioning operation. |
| `nrl.model::parakeet_ctc.decode_batch` | One local Parakeet CTC chunk-batch operation, including feature preparation, model execution, and greedy decoding. |

Remote NVIDIA Inference Microservice (NIM) calls emit
`nrl.remote::nim.request`. This range covers one HTTP request and its retry and
backoff lifecycle. Compare it with the enclosing actor batch range to separate
remote service wait time from local preparation and response processing.

Ranges from concurrent Ray actors can overlap. Their durations include CPU
preparation, waits, and calls into inference backends. They do not represent
CUDA kernel time by themselves. In the timeline, compare range boundaries with
the CUDA activity rows to identify the stage that remains active near pipeline
completion and to find idle gaps between batches.

You can also print an aggregate NVTX summary:

```bash
nsys stats --report nvtx_sum nrl-batch-profile.nsys-rep
```

The summary adds durations from all matching ranges. With concurrent actors,
the summed duration can exceed wall-clock time, so use the timeline to reason
about overlap and the critical path.

### Split GPU stage time by owner

To find which code owns the time inside a GPU actor, set `NRL_NVTX` in the
environment of the ingest process and its Ray workers. The library then adds
ranges in the following NVTX domains.

| Domain | Ranges | Level |
| --- | --- | --- |
| `NRL` | NeMo Retriever Library code, such as embedding request building, Page Elements, and OCR preprocessing and postprocessing. | `1` |
| `vLLM` | The vLLM front end and EngineCore, such as request rendering, scheduling, and model execution. | `1` |
| `torch` | Model forwards. With `full`, also host calls that wait on the GPU, such as `Tensor.item` and `torch.cuda.synchronize`. | `1`, `full` |
| `Ray` | Ray Data batch formatting and object serialization. | `full` |

`NRL_NVTX=1` adds stage ranges. `NRL_NVTX=full` also wraps high-frequency
calls, such as tensor host syncs and Ray serialization. In an 8-GPU text ingest
benchmark without `nsys` attached, each level changed wall time by less than
1%. The profiler adds its own overhead, so do not compare profiled throughput
with unprofiled runs. When `NRL_NVTX` is unset, the library does not wrap any
third-party code.

Synchronous ranges nest on each thread, so attribute each instant on a thread to the innermost open
synchronous range. Async ranges include awaits and can overlap rather than nest, so do not use
them alone to attribute time.

Profile with the same `nsys profile` command shown earlier, and then summarize
the ranges as follows:

```bash
NRL_NVTX=1 nsys profile \
  --trace=nvtx,cuda,osrt \
  --sample=none \
  --wait=all \
  --output=nrl-owner-profile \
  -- retriever ingest batch /path/to/your/pdfs
nsys stats --report nvtx_sum nrl-owner-profile.nsys-rep
```

## Tune remote OCR request batching

Remote OCR batches cropped regions across the page rows supplied to one OCR actor call. This behavior applies to in-process, batch, and service ingestion with a remote OCR NIM. It preserves page and region output order.

For in-process and batch ingestion, set `BatchTuningParams.ocr_inference_batch_size` through `.extract(batch_tuning=...)` to limit the cropped regions in each OCR HTTP request. This value takes precedence over `ExtractParams.inference_batch_size` for OCR. When you do not set it, OCR uses `ExtractParams.inference_batch_size`, which defaults to `8`.

Set `ExtractParams.remote_retry.remote_max_pool_workers` through `.extract(remote_retry=...)` to cap concurrent remote requests per actor. Each submitted group contains at most `ocr_inference_batch_size * remote_max_pool_workers` cropped regions, using the effective OCR batch size. Requests for different pages can overlap when a group contains multiple requests.

The NIM HTTP client applies the configured retry policy. If a group spans multiple pages and all concurrent failures are HTTP `400`, `413`, or `422`, OCR retries each page separately to isolate input-specific failures. Any authentication failure, exhausted rate-limit retry, transport failure, server error, or invalid response count prevents page-level retries for that group. If a remote request or response processing fails a page, OCR discards that page's results, including results from earlier groups, and reports the page error.

The execution mode determines how page rows reach the OCR actor and how many actors can submit requests.

| Mode | OCR batching and concurrency |
| --- | --- |
| `inprocess` | OCR batches across the page rows in the current graph stage, including pages of one PDF. It uses the remote request pool without Ray. |
| `batch` | In the dedicated PDF graph, Ray supplies page-row batches to OCR actors. `ocr_inference_batch_size` also sets this Ray row-batch size, while `ocr_workers` controls the number of actors. Remote request limits apply separately within each actor. |
| `service` | Each service worker runs an in-process graph. The whole-document route splits the PDF inside that graph, so OCR can batch across its pages. Service worker counts control concurrent work items. |

In service mode, use `.extract(inference_batch_size=...)` to set the request batch size. The default service policy does not accept client overrides for `batch_tuning` or `remote_retry`. The server controls NIM endpoints and credentials. Across Ray actors or service workers, total request concurrency can exceed the per-actor limit.

A smaller OCR inference batch size creates more, smaller HTTP requests. In Ray batch mode, it also reduces the number of page rows available to each actor call. A larger value creates fewer, larger requests. Benchmark both latency and throughput with representative documents, and monitor NIM GPU memory, HTTP `429` responses, errors, and output counts. Overlapping HTTP requests does not establish concurrent GPU execution; the NIM controls backend queueing and execution.

## Shared preflight for custom Ray Data graphs

`GraphIngestor` reserves source capacity automatically. For custom graphs, declare source capacity before calling `preflight_executors(...)`. Set `source_cpu_reservation=1` on each `RayDataExecutor` that will receive a filesystem path or glob. `source_cpu_reservation` must be a finite, non-negative CPU value. An executor that only receives an existing Ray dataset can omit the reservation.

```python
file_executor = RayDataExecutor(graph, source_cpu_reservation=1)
inline_executor = RayDataExecutor(graph)
preflight_executors([file_executor, inline_executor], cluster_resources)
```

The shared preflight records these reservations. NeMo Retriever Library rejects a later filesystem input when its executor lacks the required reservation. It rejects the input before it starts Ray work. Construct a new executor with `source_cpu_reservation=1`, and include it in a new shared preflight instead.
