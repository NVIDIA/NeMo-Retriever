# Deployment options

Use this page to compare how you run NeMo Retriever — including when to use [NVIDIA-hosted NIMs](https://build.nvidia.com/) versus self-hosting on your own infrastructure.

## Compare deployment options

Use the sections below to pick documentation and deployment options that match your goal.

### I want to run locally or embed the library

1. [Pre-Requisites & Support Matrix](prerequisites-support-matrix.md)
2. [Use the Python API](nemo-retriever-api-reference.md) or [Use the CLI](https://github.com/NVIDIA/NeMo-Retriever/tree/26.08.1/nemo_retriever/docs/cli) — install and run the [`nemo_retriever`](https://github.com/NVIDIA/NeMo-Retriever/tree/26.08.1/nemo_retriever) package in your environment

### I want a standalone Docker service container

Build and run the NeMo Retriever service image with the [Docker service image guide](https://github.com/NVIDIA/NeMo-Retriever/blob/26.08.1/nemo_retriever/docker.md). For a development stack with VectorDB and optional NIMs, refer to the [Docker Compose guide](https://github.com/NVIDIA/NeMo-Retriever/blob/main/nemo_retriever/dev/compose/README.md).

Internal service routes under `/v1/internal/` require the dedicated
`vectordb.internal_api_token`, sent in `X-NRL-Internal-Token`.
Public bearer tokens do not authorize these routes, and requests are rejected
with HTTP `401` when no internal token is configured, even if public
authentication is disabled.
Standalone workers update job state directly and do not need an HTTP callback.

With public authentication enabled, ingest metrics snapshots and individual
job, document, and page lookups are restricted to your authorized scope.
Snapshots include only retained records associated with jobs still tracked in
that scope; their counts summarize those visible records.
Service-wide request counts, error counts, and throughput are omitted.
Individual lookups outside your scope, or without a tracked scope owner, return
HTTP `404`.
With public authentication disabled, metrics snapshots retain their global view.

### I want examples and notebooks

1. [Jupyter Notebooks](https://github.com/NVIDIA/NeMo-Retriever/blob/26.08.1/examples/README.md)

### I need API details and keys

1. [Get your API key](api-keys.md)
2. [API reference — PDF pre-splitting](nemo-retriever-api-reference.md#pdf-pre-splitting-for-parallel-ingest) if applicable

### I need service webhook notifications

In service mode, `.webhook()` can POST processed rows to destinations allowed by
`pipeline_overrides.sinks.webhook_url_prefixes` in `retriever-service.yaml`.
The allowlist checks the URL scheme, host, effective port, and path boundary.
For example, `/hooks` permits `/hooks` and `/hooks/results`, but not `/hooks-other`.
URLs cannot contain user information, path traversal, or encoded path separators.
URLs are limited to 8,192 characters.
Path segments requiring more than three percent-decoding passes are rejected.
Custom headers cannot override `Host` or `:authority`.

For per-request webhook settings, `timeout_s` must be finite, greater than zero,
and at most `30` seconds.
`max_retries` must be an integer from `0` through `3`.

Webhook delivery does not follow redirects and ignores `Retry-After` headers.
These transport rules also apply to local webhook stages.
Configure the final destination URL directly; the receiver cannot extend retry
delays through response headers.

### I am tuning performance or cost

1. [Evaluation and performance](evaluate-on-your-data.md)
2. [Throughput is dataset-dependent](multimodal-extraction.md#extraction-limitations-and-quality)
3. [Evaluate on your data](evaluate-on-your-data.md)

## When to use NVIDIA-hosted NIMs { #when-to-use-nvidia-hosted-nims }

[NVIDIA-hosted NIMs](https://build.nvidia.com/) run inference on NVIDIA-managed infrastructure. You call models with API keys (refer to [Get your API key](api-keys.md)) without operating GPU nodes yourself.

Consider hosted NIMs when:

- You want the fastest path to try models and iterate without installing drivers or containers on your own infrastructure.
- Latency to NVIDIA endpoints works for your region and use case.
- Your compliance and data policies allow document or query content in the hosted service (confirm with your security review).

**Also refer to:** [NVIDIA NIM catalog](https://build.nvidia.com/)

## When to self-host NIMs { #when-to-self-host-nims }

Self-hosted NIMs run on your GPUs or air-gapped hardware, using containers such as the profiles in the [Docker Compose guide](https://github.com/NVIDIA/NeMo-Retriever/blob/main/nemo_retriever/dev/compose/README.md).

Consider self-hosting when:

- You need an air gap, strict data residency, or customer data must not leave your network.
- You run at large scale where dedicated capacity can cost less than hosted API usage.
- You must meet latency or locality requirements that hosted regions cannot satisfy.

## Air-gapped and disconnected deployment { #air-gapped-deployment }

Prepare container images, model weights, and runtime caches while network access is available. Configure self-hosted endpoints instead of NVIDIA-hosted inference APIs.

For service-image builds and mounted configuration, refer to the [Docker service image guide](https://github.com/NVIDIA/NeMo-Retriever/blob/main/nemo_retriever/docker.md). For development NIM profiles and cache volumes, refer to the [Docker Compose guide](https://github.com/NVIDIA/NeMo-Retriever/blob/main/nemo_retriever/dev/compose/README.md).

Audio and video workflows require `ffmpeg` and `ffprobe` on `PATH`. Build them into the image before moving offline. Refer to [Audio and video](audio-video.md).

For local GPU inference, also prepare the [GPU kernel cache](prerequisites-support-matrix.md#local-gpu-kernel-cache).

## Related Topics

- [About getting started](getting-started-about.md).
- [Pre-Requisites & Support Matrix](prerequisites-support-matrix.md).
- [Audio and video](audio-video.md).
