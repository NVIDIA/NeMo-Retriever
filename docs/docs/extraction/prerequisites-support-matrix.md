# Pre-Requisites & Support Matrix

Before you begin using [NeMo Retriever Library](overview.md), confirm your software stack, deployment hardware, and advanced features you plan to enable (audio and video, Nemotron Parse, VLM image captioning, reranking, and `/v1/answer` generation) against the guidance on this page.

**Platform summary:** Supported **local GPU inference** requires **Linux** and CUDA 13. For **remote NIM inference**, the base Python package also installs on **Windows x64** and **macOS Apple Silicon (arm64)**; local GPU inference is not supported on those platforms. **macOS Intel (x86_64) is not supported** — `pip`/`uv` installs fail because Ray no longer publishes Intel Mac wheels.

> **Note — NVIDIA AI Enterprise (NVAIE) support**
>
> The NeMo Retriever Library, including its container image, is not supported under NVIDIA AI Enterprise (NVAIE), even though some NIM microservices and models it uses may be individually covered by NVAIE. For more information, refer to [NVIDIA AI Enterprise (NVAIE) support](overview.md#nvidia-ai-enterprise-nvaie-support).

## Software Requirements { #software-requirements }

- Linux operating systems (Ubuntu 22.04 or later recommended) for supported local GPU inference. For remote NIM inference, the base package can also be installed on Windows x64 and macOS Apple Silicon (arm64); local GPU inference is not supported on those platforms. macOS Intel (x86_64) is not supported: package installation fails because Ray `>=2.56.1` has no Intel Mac wheels (including in-process library mode).
- Release builds of the `nrl-service` container image are a multi-architecture manifest for `linux/amd64` and `linux/arm64`. `docker pull` selects the architecture that matches the host. Local GPU inference in that image still requires Linux with a supported NVIDIA GPU and driver.
- [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) (local GPU inference only; NVIDIA Driver >= `580`, CUDA >= `13.0`)
- [Python](https://www.python.org/downloads/) `3.12` — required to install and run the NeMo Retriever Library Python API, CLI, and related packages from PyPI (for example `pip` or `uv`). Older Python versions will fail dependency resolution without a clear error.
- [UV Python package and environment manager](https://docs.astral.sh/uv/getting-started/installation/) (optional; recommended for creating isolated environments)
- For audio and video, `ffmpeg` and `ffprobe` must be on `PATH` (for example
  `sudo apt-get install -y --no-install-recommends ffmpeg` on Debian/Ubuntu).
  `ffmpeg-python` and `nemo-retriever[multimedia]` do not install these binaries.
  For container guidance, refer to [Audio and video](audio-video.md).
- For PDF extraction with `method="nemotron_parse"`, install the Nemotron Parse
  client dependencies with `uv pip install "nemo-retriever[nemotron-parse]"` (pulls
  `open-clip-torch`, which provides the `open_clip` module required by the Nemotron Parse
  NIM client). The base `nemo-retriever` install and `[local]` extra do not include this
  package. You can use the equivalent `pip install` command if you do not use UV.

> **Note**
>
> When you use UV, create the environment with Python 3.12 — for example, `uv venv --python 3.12`. This matches the `requires-python` metadata in the library packages.

### Local GPU kernel cache { #local-gpu-kernel-cache }

Local vLLM inference uses FlashInfer. After installing `nemo-retriever[local]`
and matching CUDA-enabled Torch, install precompiled kernels in the same Python
environment with the following commands. The pinned FlashInfer `0.7.0.post1`
minimal installer requires `pip` for provider discovery, even in a `uv` environment.

```bash
uv pip install pip
python -m flashinfer install-jit-cache-wheel --mode minimal
```

This separate installation step downloads the matching `flashinfer-jit-cache`
package and providers for the visible GPUs from FlashInfer's wheel index.
The `[local]` extra does not install these packages automatically. FlashInfer
selects versions using its installed version and Torch's CUDA version.
On a build host without a visible GPU, install `pip` as above and specify
the deployment architecture.
For example, the following command selects the `sm120f` provider:

```bash
python -m flashinfer install-jit-cache-wheel --mode minimal --sm sm120f
```

The source `service-gpu` container build installs all matching architecture
providers automatically to support deployment across GPU types. This increases
image size compared with a minimal installation. Precompiled providers avoid
compilation for covered kernels; other kernels and helpers can still compile
on first use. They do not change the GPU capabilities required by a model.

FlashInfer also downloads missing GPU kernel artifacts on demand.
Allow HTTPS access to `edge.urm.nvidia.com` and provide a
writable cache. The default artifact cache is `~/.cache/flashinfer/cubins`;
set `FLASHINFER_CUBIN_DIR` before starting Python to use another directory.
This setting relocates artifacts only. By default, runtime compilation
caches remain under `~/.cache/flashinfer`.

Local vLLM engines use vLLM's native sampler by default
(`VLLM_USE_FLASHINFER_SAMPLER=0`), because FlashInfer's sampling kernels are
compiled with `nvcc` on first use and fail to build on hosts without a CUDA
toolkit. Set `VLLM_USE_FLASHINFER_SAMPLER=1` before starting Python to use
FlashInfer sampling on hosts that have `nvcc`.

Use a fresh environment when upgrading. A retained `flashinfer-cubin` wheel
that does not match `flashinfer-python` can prevent FlashInfer from importing
or loading precompiled kernels, even when `FLASHINFER_CUBIN_DIR` is set.
If you reuse an environment, remove an incompatible old wheel with
`python -m pip uninstall flashinfer-cubin`. Install a cubin wheel only when its
version exactly matches FlashInfer; do not disable the version check.
Before upgrading FlashInfer in a reused environment, uninstall
`flashinfer-jit-cache` and its installed architecture-provider packages.
An incompatible old JIT cache package can prevent FlashInfer's installation
command from starting. After upgrading, rerun the JIT cache installation command
to select compatible providers. Rerun it after changing Torch's CUDA build or
deployment GPU architecture, and keep version checks enabled.

Before an offline deployment, prefetch artifacts in the installed local GPU
environment while network access is available.

```bash
python -m flashinfer download-cubin
```

Inspect the command output for download or checksum failures; a zero exit code
alone does not establish success. Run your intended model on matching GPU
hardware to populate and validate runtime compilation caches. Retain both
caches, the same dependency versions, and the same cache settings when moving
offline. Kernel prefetching does not download model weights.

### Local GPU reranking { #local-gpu-reranking }

Opt-in local reranking defaults to `nvidia/Nemotron-3.5-Rerank-8B-BF16`.
Install `nemo-retriever[local]` and use a CUDA GPU. This changes the local
checkpoint only; the hosted, NIM, and Compose defaults remain unchanged.
The reranker hardware rows below describe the existing 1B NIM, not this local
8B model.

The BF16 checkpoint has approximately 16 GiB of weights. GPU memory use also
includes model execution, image processing, and backend caches. Weight size
is not a minimum GPU-memory requirement. Visual inputs can need substantially
more memory than text-only inputs. Compared with the previous 1B default,
plan for higher memory use and latency, and validate retrieval quality on your
corpus. Text-only reranking remains the default; images are opt-in. Refer to
[Retrieve](nemo-retriever-api-reference.md#generated-retrieve-api) for backends
and input limits.

## Hardware Requirements { #hardware-requirements }

The full ingestion pipeline is designed to consume significant CPU and memory resources to achieve maximal parallelism.
Resource usage scales up to the limits of your deployed system.

For per-feature GPU memory, disk, and co-residency rules, refer to [Model hardware requirements](#model-hardware-requirements) below.


### Recommended Production Deployment Specifications

- **System Memory**: At least 256 GB RAM
- **CPU Cores**: At least 32 CPU cores
- **GPU**: NVIDIA GPU with at least 24 GB VRAM (for example, A100, H100, L40S, or equivalent)

> **Note**
>
> Using less powerful systems or lower resource limits is still viable, but performance will suffer.

### Resource Consumption Notes

- Batch mode sizes unspecified actor pools from the CPU and GPU resources that Ray reports as available at pipeline submission.
- Explicit batch worker counts and direct Ray node overrides must fit the available resource budget. The library rejects infeasible plans before submission.
- Memory usage can reach up to the full system capacity for large document processing
- CPU utilization scales with the number of concurrent processing tasks
- GPU is required for inference using HuggingFace models or NIMs
- GPU is NOT required for build.nvidia.com hosted inference

### Scaling Considerations

For production deployments processing large volumes of documents, consider:
- Higher memory configurations for processing large PDF files or image collections
- Additional CPU cores for improved parallel processing
- Multiple GPUs for distributed processing workloads

### Environment Requirements

Ensure your deployment environment meets these specifications before running the full pipeline. Resource-constrained environments may experience performance degradation.

## Core and Advanced Pipeline Features { #core-and-advanced-pipeline-features }

The NeMo Retriever Library extraction core pipeline features have a combined GPU memory footprint that fits on a single A10G or better GPU with supported profiles.

For development container deployment, refer to the [Docker Compose guide](https://github.com/NVIDIA/NeMo-Retriever/blob/main/nemo_retriever/dev/compose/README.md#self-hosted-nim-profiles). Its GPU assignments are configurable; size them for the selected models and hardware.

Optional advanced features (audio and video transcription, Nemotron Parse, Omni image captioning, the VL reranker, and `/v1/answer` generation) are **not** part of that core footprint. Audio, video, Nemotron Parse, Omni captioning, and the default Nemotron 3.5 Lightning answer LLM each need **one or more additional dedicated GPUs** beyond the GPU running the four core NIMs. The VL reranker can share the core GPU when it has at least 80 GB VRAM. Capacity requirements are listed in the **Additional Dedicated GPUs** rows of the [model hardware requirements](#model-hardware-requirements) table below.

### NIM models { #nim-models }

> **Important — NVAIE support applies to individual NIMs only**
>
> An individual NIM or model might be supported under NVIDIA AI Enterprise (NVAIE) as an individual product. That support does **not** cover its use through NeMo Retriever Library or extend to the library, its container image, or the end-to-end extraction workflow.

The core pipeline uses page-element detection, table-structure extraction, OCR, and embedding. Optional NIMs provide Parse, captioning, reranking, audio transcription, and answer generation. Refer to the [Compose NIM profiles](https://github.com/NVIDIA/NeMo-Retriever/blob/main/nemo_retriever/dev/compose/README.md#self-hosted-nim-profiles) for container image defaults and endpoint wiring.

For self-hosted NIM GPU memory by SKU and precision, refer to the following product memory footprint tables.

- [Object detection supported hardware and memory footprint](https://docs.nvidia.com/nim/ingestion/object-detection/latest/support-matrix.html#supported-hardware-and-memory-footprint) covers page-element detection and table-structure extraction.
- [Image OCR supported hardware and memory footprint](https://docs.nvidia.com/nim/ingestion/image-ocr/latest/support-matrix.html#supported-hardware-and-memory-footprint) covers OCR.
- [Embedding NIM 2.4 support matrix](https://docs.nvidia.com/nim/nemo-retriever/embedding/2.4/support-matrix.html) covers the native embedding runtime. Validate the selected checkpoint and precision on your deployment hardware.
- [Reranking NIM memory footprint](https://docs.nvidia.com/nim/nemo-retriever/text-reranking/latest/support-matrix.html#memory-footprint) covers `rerank` (`llama-nemotron-rerank-vl-1b-v2`).

<a id="nemotron-ocr-v2-language-mode"></a>

### Default NVCF endpoints { #default-nvcf-endpoints }

When you call [NVIDIA-hosted NIMs](deployment-options.md#when-to-use-nvidia-hosted-nims) from the Python library or CLI, these are the default remote endpoints the library uses when you do not set invoke URLs. Configure explicit endpoint URLs for self-hosted NIMs.

| NIM | Default hosted endpoint | Notes |
|-----|-------------------------|-------|
| nemotron-page-elements-v3 | `https://ai.api.nvidia.com/v1/cv/nvidia/nemotron-page-elements-v3` | Core layout detection |
| nemotron-table-structure-v1 | `https://ai.api.nvidia.com/v1/cv/nvidia/nemotron-table-structure-v1` | Core table structure |
| nemotron-ocr-v2 | `https://ai.api.nvidia.com/v1/cv/nvidia/nemotron-ocr-v2` | Library CPU actors default to this URL when no OCR invoke URL is set. **Local OCR language selectors (`--ocr-lang`, API `ocr_lang`) are not sent on remote requests** — hosted OCR v2 uses its own language behavior |
| nemotron-3.5-embed-1b | `https://integrate.api.nvidia.com/v1/embeddings` with model ID `nvidia/nemotron-3.5-embed-1b` | Core text embedding |
| llama-nemotron-rerank-vl-1b-v2 | `https://ai.api.nvidia.com/v1/retrieval/nvidia/llama-nemotron-rerank-vl-1b-v2/reranking` | Optional VL reranker |
| nemotron-parse | `https://integrate.api.nvidia.com/v1/chat/completions` with model ID `nvidia/nemotron-parse` | Optional `method="nemotron_parse"`. Hosted Build and self-hosted Parse use different request contracts. Refer to [Nemotron Parse: hosted Build endpoint vs self-hosted NIM](#nemotron-parse-hosted-vs-self-hosted) |
| nemotron-3-nano-omni-30b-a3b-reasoning | `https://integrate.api.nvidia.com/v1/chat/completions` with model ID `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | Optional image captioning. Also a supported configurable `/v1/answer` VLM backend when you point `llm` at this endpoint. |
| nemotron-3.5-lightning-30b-a3b | `https://integrate.api.nvidia.com/v1/chat/completions` with model ID `nvidia/nemotron-3.5-lightning-30b-a3b` | Default hosted generator and judge for evaluation tools. Agentic CLI runs default to local in-process vLLM. Refer to [Answer generation](#answer-generation) and [local in-process vLLM](workflow-agentic-retrieval.md#local-in-process-vllm). |
| parakeet-1-1b-ctc-en-us | `grpc.nvcf.nvidia.com:443` (function ID from [build.nvidia.com](https://build.nvidia.com/)) | Optional ASR; refer to [Parakeet hosted inference](audio-video.md#parakeet-hosted-inference-build-nvidia) |

<a id="nemotron-parse-hosted-vs-self-hosted"></a>

!!! note "Nemotron Parse: hosted Build and self-hosted NIM contracts"

    NVIDIA Build and self-hosted Nemotron Parse use distinct request contracts:

    - **Hosted Build** (`https://integrate.api.nvidia.com/v1/chat/completions`) resolves to model ID `nvidia/nemotron-parse` and uses an image-only tool-call contract.
    - **Legacy self-hosted Parse v1.2** uses `nvidia/nemotron-parse-v1.2` and the tagged text-prompt contract. It requires an explicit image override to `nvcr.io/nim/nvidia/nemotron-parse-v1.2:1.7.0-variant` and a compatible chat-completions endpoint.
    - **Self-hosted Nemotron 3.5 Parse** uses native `POST /v1/parse` with a multipart `document` image upload. The development Compose `nim-parse` profile defaults to `nvcr.io/nim/nvidia/nemotron-parse:latest`. This image does not expose `/v1/chat/completions`. Set `nemotron_parse_invoke_url` to the native endpoint, for example `http://localhost:8006/v1/parse` for a host client using the default Compose port. The container selects the model; `nemotron_parse_model="nvidia/nemotron-3.5-parse"` is not sent in the native request.

    The native API returns extracted content in `content`. Bounding-box and class tags are routed through the existing tagged-content postprocessor to produce clean page text and the selected table, chart, and infographic elements. Untagged Markdown is preserved as whole-page text, including inline tables; this fallback requires text extraction to be enabled. The Parse v1.2 hardware rows below describe the legacy image, not a hardware qualification of the default Nemotron 3.5 Parse image. Validate Nemotron 3.5 Parse GPU memory and disk capacity on your deployment hardware.

    To use hosted Build, set `nemotron_parse_invoke_url` to the Build chat-completions URL and set `method="nemotron_parse"`. You can normally omit `nemotron_parse_model` so the library selects the model automatically. If you set `nemotron_parse_model` explicitly, it must match the endpoint contract.

    Each endpoint list must use one compatible request contract. Do not mix native `/v1/parse` endpoints with chat-completions or legacy endpoints. Hosted Build lists and self-hosted lists must also remain separate. The library rejects a list that mixes hosted Build and self-hosted endpoints because one extraction workflow uses one model ID and request contract. Setting `nemotron_parse_model` explicitly does not make a mixed list valid. To use both deployment types, configure separate ingestors or extraction workflows for each endpoint contract.

    For model/endpoint mismatch symptoms, refer to [Nemotron Parse model and endpoint mismatch](troubleshoot.md#nemotron-parse-model-endpoint-mismatch).

For local Hugging Face OCR language mode (`multi` vs `english`) and local model installation, refer to [OCR and scanned documents](multimodal-extraction.md#ocr-and-scanned-documents), and [CLI — OCR language mode](https://github.com/NVIDIA/NeMo-Retriever/blob/26.08.1/nemo_retriever/docs/cli/README.md#ocr-language-mode).

### Image captioning { #image-captioning }

Use **`nemotron_3_nano_omni_30b_a3b_reasoning`** when you enable the caption stage (hosted model ID `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`).

Captioning does not enable `POST /v1/answer`. You can configure the same Omni endpoint for answer generation. Refer to [Answer generation](#answer-generation).

Optional features require GPU capacity **beyond the four default NIMs**. Audio and video transcription, Nemotron Parse, Omni image captioning, and the default Nemotron 3.5 Lightning answer LLM each need a **dedicated additional GPU** (or two, for Omni on L40S) separate from the core pipeline GPU. The VL reranker can share the core GPU only when that GPU has at least 80 GB of VRAM. Otherwise, treat the reranker as a standalone workload. Each optional feature also needs extra disk space and feature-specific system dependencies.

For published NIM model IDs and deployment-specific constraints, use the product support matrices linked under [Related Topics](#related-topics) below.

The Omni rows in the following table describe self-hosted NIM deployments. Direct local Hugging Face inference uses vLLM and also needs GPU memory for the KV cache and runtime allocations. For the local Omni BF16 profile, NeMo Retriever Library uses `gpu_memory_utilization=0.95` by default. On an 80 GB GPU, dedicate the GPU to local captioning. A checkpoint's approximately 62 GiB weight size alone does not establish local vLLM capacity.

### Answer generation { #answer-generation }

`POST /v1/answer` is optional and is not part of the default extraction pipeline. Enable it when you need grounded answers from retrieved VectorDB chunks.

Service answer generation defaults to `llm.max_tokens: 4096`, matching `LiteLLMClient`. Override it in the service YAML or with development Compose `ANSWER_LLM_MAX_TOKENS`. For Nemotron 3.5 Lightning, this budget covers both reasoning and the visible answer. Increase it if reasoning exhausts the budget before an answer is produced. Refer to [Control thinking budget](https://docs.nvidia.com/nim/large-language-models/2.0.10/get-started/advanced/get-started-nemotron-3.5-lightning.html#control-thinking-budget).

Configure answer generation with the `llm` block in `retriever-service.yaml`, or the development Compose answer preset. Set `llm.enabled`, `llm.model`, and `llm.api_base` for a supported OpenAI-compatible LLM or vision-language model, including Nemotron 3.5 Lightning or Omni. Captioning and agentic retrieval have separate configuration. Refer to [Enable agentic retrieval in the service](workflow-agentic-retrieval.md#enable-agentic-retrieval-in-the-service).

Omni hardware for answer generation matches the Omni caption rows in the table below. Size a dedicated Omni answer deployment from those rows. Do not add a second Omni GPU or cache when you reuse an already running caption Omni endpoint.

## Model Hardware Requirements { #model-hardware-requirements }

NeMo Retriever Library supports the following GPU hardware given system constraints in the table.

**Total GPUs** for Core Features is combined VRAM co-residency for the four default NIMs (one A10G or better).

**Additional Dedicated GPUs** counts VRAM required **in addition to** that core co-residency. For example, a library-mode or GPU-shared deployment that runs the core pipeline on one H100 and self-hosted Parakeet ASR needs **two GPUs total**. Enabling the Nemotron 3.5 Lightning profile adds one GPU.

- **HF model weights** — approximate Hugging Face checkpoint footprint (files such as `model*.safetensors`, `weights.pth`, or other published weight bundles in the model repository). Values are rounded from the current public file listing and can change when the repository is updated.
- **NIM disk space** — approximate container and on-disk model cache for self-hosted NIM microservices (not the same as HF download size). For Nemotron 3 Nano Omni captioning, refer to the [NVIDIA NIM for Vision Language Models support matrix](https://docs.nvidia.com/nim/vision-language-models/latest/support-matrix.html#nemotron-3-nano-omni-30b-a3b-reasoning). Refer to the [NVIDIA NIM for Large Language Models support matrix](https://docs.nvidia.com/nim/large-language-models/latest/reference/support-matrix.html) for model profiles.
- **NIM GPU memory** — approximate self-hosted NIM GPU memory after startup. These values can differ from the Hugging Face weight sizes in the table and can increase with batch size, precision, and working buffers. Refer to the memory footprint tables after [NIM models](#nim-models).

Model repositories and NIM references are linked in [Core and Advanced Pipeline Features](#core-and-advanced-pipeline-features) above.

**B200, H200 NVL, and audio/video extraction:** The [audio and video](audio-video.md) transcription path (self-hosted Parakeet ASR) is **not supported on B200**, other Blackwell GPUs, or **H200 NVL**. Core PDF and multimodal extraction on those GPUs is unchanged. Refer to footnote ⁴ below.

| Feature | HF Model Weights | GPU Option | [RTX Pro 6000](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/) | [B200](https://www.nvidia.com/en-us/data-center/dgx-b200/) | [H200 NVL](https://www.nvidia.com/en-us/data-center/h200/) | [H100](https://www.nvidia.com/en-us/data-center/h100/) | [A100 80GB](https://www.nvidia.com/en-us/data-center/a100/) | A100 40GB | [A10G](https://aws.amazon.com/ec2/instance-types/g5/) | L40S | [RTX PRO 4500 Blackwell](https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-4500/) |
|---------|------------------|------------|--------|--------|--------|--------|--------|--------|--------|--------|------------------------|
| GPU | — | Memory | 96GB | 180GB | 141GB | 80GB | 80GB | 40GB | 24GB | 48GB | 32GB GDDR7 (GB203) |
| Core Features | Model footprint depends on the embedding precision and NIM profiles. Refer to the linked NIM memory tables. | Total GPUs⁵ | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| Core Features | — | Total Disk Space | ~150GB | ~150GB | ~150GB | ~150GB | ~150GB | ~150GB | ~150GB | ~150GB | ~150GB |
| Audio/video extraction (parakeet-1-1b-ctc-en-us) | ~4.0 GiB (`model.safetensors`; the repo also ships `parakeet-ctc-1.1b.nemo` of similar size—use one format to avoid roughly doubling disk use) | Additional Dedicated GPUs | Not supported⁴ | Not supported⁴ | Not supported⁴ | 1¹ | 1¹ | 1¹ | 1¹ | 1¹ | Not supported⁴ |
| | — | Additional Disk Space | Not supported⁴ | Not supported⁴ | Not supported⁴ | ~37GB¹ | ~37GB¹ | ~37GB¹ | ~37GB¹ | ~37GB¹ | Not supported⁴ |
| Legacy nemotron-parse-v1.2 | ~3.5 GiB | Additional Dedicated GPUs | Not supported | 1 | Not supported | 1 | 1 | 1 | 1 | 1 | 1 |
| Legacy nemotron-parse-v1.2 | — | Additional Disk Space | Not supported | ~16GB | Not supported | ~16GB | ~16GB | ~16GB | ~16GB | ~16GB | ~16GB |
| Omni caption or answer (nemotron-3-nano-omni-30b-a3b-reasoning) | ~62 GiB (BF16); ~33 GiB (FP8); ~21 GiB (NVFP4) | Additional Dedicated GPUs | 1 | 1 | 1 | 1 | 1 | Not supported | Not supported | 2 | Not supported³ |
| Omni caption or answer (nemotron-3-nano-omni-30b-a3b-reasoning) | — | Additional Disk Space (HF) | ~21–62GB | ~21–62GB | ~21–62GB | ~21–62GB | ~21–62GB | Not supported | Not supported | ~21–62GB | Not supported³ |
| Omni caption or answer (nemotron-3-nano-omni-30b-a3b-reasoning) | — | Additional Disk Space (NIM) | ~80GB | ~80GB | ~80GB | ~80GB | ~80GB | Not supported | Not supported | ~80GB | Not supported³ |
| Answer generation (nemotron-3.5-lightning-30b-a3b) | ~63 GiB (BF16); quantized checkpoints are smaller | Additional Dedicated GPUs | 1⁶ | 1⁶ | Not verified⁶ | 1⁶ | 1⁶ | Not verified⁶ | Not supported⁶ | 1⁶ | Not verified⁶ |
| Reranker | ~3.1 GiB (llama-nemotron-rerank-vl-1b-v2) | With Core Pipeline | Yes | Yes | Yes | Yes | Yes | No* | No* | No* | No* |
| Reranker | — | Standalone (recall only) | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |

¹ On other supported GPUs, Parakeet ASR (`parakeet-1-1b-ctc-en-us:1.5.0`) may require a runtime TensorRT engine build (no prebuilt profile in the NIM image).

⁴ Self-hosted [audio/video extraction](audio-video.md) through Parakeet ASR (`parakeet-1-1b-ctc-en-us:1.5.0`) is **not supported** on **B200**, other **Blackwell** GPUs (compute capability 12.0), including RTX PRO 6000 Blackwell and RTX PRO 4500 Blackwell, or **H200 NVL**. Core PDF and multimodal extraction on those GPUs is unchanged. Video workflows that depend on Parakeet for speech transcription are affected the same way. The NIM can fail while building the Riva/TensorRT engine. Use a supported dedicated GPU (for example H100 or A100) or [hosted Parakeet on build.nvidia.com](audio-video.md#parakeet-hosted-inference-build-nvidia).

³ Opt-in Omni captioning uses the [nemotron-3-nano-omni-30b-a3b-reasoning](https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3-nano-omni-30b-a3b-reasoning) NIM (`nvcr.io/nim/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:2.0.4-variant`). The same NIM hardware applies when you use Omni as the configurable `/v1/answer` backend. BF16 requires at least 80 GB total GPU memory for this NIM deployment. Refer to the [VLM NIM support matrix](https://docs.nvidia.com/nim/vision-language-models/latest/support-matrix.html#nemotron-3-nano-omni-30b-a3b-reasoning). L40S requires two GPUs. A100 40GB, A10G, and RTX PRO 4500 are below the minimum. Do not add a second Omni GPU or NIM cache when `/v1/answer` reuses an already running caption Omni endpoint.

⁶ NVIDIA lists TP1 minimums of 66 GB for BF16, 32 GB for W4A16, and 30 GB for NVFP4 on Blackwell. NVIDIA lists the NIM as verified on the table's RTX PRO 6000, B200, H100, A100 80GB, and L40S SKUs. For TP1 on A100 80GB and L40S, select W4A16. H100 BF16 TP1 requires `--max-num-seqs 512` in `NIM_PASSTHROUGH_ARGS`, in addition to the reasoning parser. Higher context length or concurrency needs additional memory headroom. H200 NVL, A100 40GB, and RTX PRO 4500 meet one or more published TP1 profile floors but are not listed as verified in the linked matrix. A10G does not meet a TP1 floor and requires a multi-GPU W4A16 profile and matching runtime settings. Refer to the [Nemotron 3.5 Lightning NIM support matrix](https://docs.nvidia.com/nim/large-language-models/latest/reference/support-matrix.html#nemotron-35-lightning-30b-a3b).

⁵ **Total GPUs** is combined VRAM co-residency for the four core models. Configure container GPU assignments separately.

\* GPUs with less than 80GB VRAM cannot run the reranker concurrently with the core pipeline.
To perform recall testing with the reranker on these GPUs, shut down the core pipeline NIM microservices
and run only the embedder, reranker, and your vector database.

## Related Topics { #related-topics }

- [Troubleshooting](troubleshoot.md)
- [Release Notes](releasenotes.md)
- [Deployment options](deployment-options.md) (local Python, hosted NIMs, and containers)
- [NVIDIA NIM for Object Detection (supported hardware and memory footprint)](https://docs.nvidia.com/nim/ingestion/object-detection/latest/support-matrix.html#supported-hardware-and-memory-footprint)
- [NVIDIA NIM for Image OCR (supported hardware and memory footprint)](https://docs.nvidia.com/nim/ingestion/image-ocr/latest/support-matrix.html#supported-hardware-and-memory-footprint)
- [NVIDIA NeMo Retriever Embedding NIM 2.4 (support matrix)](https://docs.nvidia.com/nim/nemo-retriever/embedding/2.4/support-matrix.html)
- [NVIDIA NeMo Retriever Reranking NIM (memory footprint)](https://docs.nvidia.com/nim/nemo-retriever/text-reranking/latest/support-matrix.html#memory-footprint)
- [NVIDIA NIM for Vision Language Models (support matrix)](https://docs.nvidia.com/nim/vision-language-models/latest/support-matrix.html)
- [NVIDIA NIM for Large Language Models (support matrix)](https://docs.nvidia.com/nim/large-language-models/latest/support-matrix.html)
- [NVIDIA Speech NIM Microservices (support matrix)](https://docs.nvidia.com/nim/speech/latest/reference/support-matrix/index.html)
