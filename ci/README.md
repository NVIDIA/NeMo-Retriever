# OCR package builds and releases

NeMo Retriever Library (NRL) uses the
[Hugging Face build workflow](../.github/workflows/huggingface-nightly.yml)
to build source from
[`nvidia/nemotron-ocr-v2`](https://huggingface.co/nvidia/nemotron-ocr-v2)
and publish the `nemotron-ocr` distribution on PyPI.
Qualify the native extension against the intended Torch stack before publishing.

## Select the OCR build stack

The workflow provides the following build profiles.

| `ocr_build_stack` | Torch | torchvision | Development version family |
| --- | --- | --- | --- |
| `torch211` | `2.11.0` | `0.26.0` | `2.0.2.dev…` |
| `torch213` | `2.13.0` | `0.28.0` | `2.1.0.dev…` |
| `torch214` | `2.14.0` | `0.29.0` | `2.2.0.dev…` |

Scheduled runs and manual runs that keep the default profile use `torch211`.
The `torch213` and `torch214` profiles require `package=nemotron-ocr-v2` and
an exact, 40-character Hugging Face commit in `ocr_source_revision`.
The builder checks out that source commit before applying packaging changes.

All profiles use CUDA 13.0 and build Linux x86_64 and aarch64 wheels for
Python 3.11, 3.12, and 3.13, plus one source distribution.
Runtime metadata constrains Torch and torchvision to the minor versions used
to compile the extension, such as `torch~=2.14.0` and `torchvision~=0.29.0`.
Changing only the consumer's dependency pins does not rebuild the extension.

Torch 2.14 requires C++20.
The `torch214` profile selects `--ocr-cxx-standard c++20`, which updates
`scripts/build-extension.py` in the packaged source before building.
The source distribution retains this setting for subsequent source builds.

## Build without publishing

In GitHub Actions, select **huggingface-nightly-build-and-publish**, choose the
candidate branch under **Run workflow**, and set the following inputs.

| Input | Value |
| --- | --- |
| `package` | `nemotron-ocr-v2` |
| `release_type` | `nightly` |
| `release_version` | Leave empty. |
| `upload_to` | `none` |
| `ocr_build_stack` | `torch214` |
| `ocr_source_revision` | The full Hugging Face source commit to qualify. |

The workflow defaults `upload_to` to `pypi`, so explicitly select `none` for
qualification builds.
Download the `dist-nemotron-ocr-v2-<arch>-<python-tag>` artifacts after the run
completes, such as `dist-nemotron-ocr-v2-x86_64-cp312`.
Retain `build-info.json` with the qualification results and confirm that every
matrix leg used the intended source commit and build stack.

Workflow checks validate package contents, core metadata, runtime requirements,
and Python extension ABI tags before upload.
Wheels and source distributions use core metadata 2.4.
They do not establish OCR accuracy or GPU execution compatibility.
Test the wheels with representative pages, batch sizes, and the GPU hardware
you intend to support.
Validate the complete application environment, including its vLLM and
Transformers versions, before updating consumer pins and lockfiles.

## Publish after qualification

Run the workflow again with the qualified source commit and build profile,
setting `upload_to=pypi`.
Publication uses the repository's existing `PYPI_API_TOKEN` secret.
Each nightly run generates a new timestamped version, so compare the publishing
run's build information with the qualification run and test the published wheel.

Use an exact development-version pin when adopting the release.
Publishing a new development build does not replace an existing stable release
or update NRL dependency pins automatically.
For a stable release, select `release_type=stable` and supply a fresh
`release_version` while retaining the qualified stack and source commit.
