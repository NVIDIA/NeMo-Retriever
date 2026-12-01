# SPDX-FileCopyrightText: Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# syntax=docker/dockerfile:1.3
#
# Build from repo root: docker build -f Dockerfile -t nemo-retriever .
# Service (NIM-forwarding): docker build -f Dockerfile --target service --build-arg DOWNLOAD_DEFAULT_TOKENIZER=True -t nemo-retriever-service .
# Service + in-pod HF:      docker build -f Dockerfile --target service-gpu --build-arg DOWNLOAD_DEFAULT_TOKENIZER=True -t nemo-retriever-service-gpu .
# Runtime ffmpeg/ffprobe install for service image: docker run -e INSTALL_FFMPEG=true nemo-retriever-service
# Run: docker run nemo-retriever  (shell with venv active)
# Run with dev mount: docker run -v $(pwd):/workspace -it nemo-retriever   (code changes reflect without rebuild)
# Run with data:     docker run -v /host/docs:/data nemo-retriever /data

ARG BASE_IMG=nvcr.io/nvidia/base/ubuntu
ARG BASE_IMG_TAG=jammy-20250619

FROM $BASE_IMG:$BASE_IMG_TAG AS base

ARG DOWNLOAD_DEFAULT_TOKENIZER="False"

ENV HF_HOME=/opt/nemo-retriever/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
      bzip2 \
      ca-certificates \
      curl \
      libgl1-mesa-glx \
      libglib2.0-0 \
      sudo \
      wget \
    && apt-get clean

# LibreOffice (headless) for docx/pptx -> PDF. GPL source handling per nv-ingest Dockerfile.
ARG GPL_LIBS="\
    libltdl7 \
    libhunspell-1.7-0 \
    libhyphen0 \
    libdbus-1-3 \
"
# Keep libfreetype6 so LibreOffice (soffice.bin) can load; omit from force-remove.
ARG FORCE_REMOVE_PKGS="\
    ucf \
    liblangtag-common \
    libjbig0 \
    pinentry-curses \
    gpg-agent \
    gnupg-utils \
    gpgsm \
    gpg-wks-server \
    gpg-wks-client \
    gpgconf \
    gnupg \
    readline-common \
    libreadline8 \
    dirmngr \
    libjpeg8 \
"
RUN sed -i 's/# deb-src/deb-src/' /etc/apt/sources.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
      dpkg-dev \
      libreoffice \
      $GPL_LIBS \
    && apt-get source $GPL_LIBS \
    && for pkg in $FORCE_REMOVE_PKGS; do \
         dpkg --remove --force-depends "$pkg" || true; \
       done \
    && apt-get clean

ENV UV_INSTALL_DIR=/usr/local/bin
RUN curl -LsSf https://astral.sh/uv/install.sh | sh

ENV UV_LINK_MODE=copy
# Keep uv-managed Python outside /root so the non-root service user can execute
# venv console-script interpreters.
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python

RUN --mount=type=cache,target=/root/.cache/uv \
    uv python install 3.12 \
    && uv venv --python 3.12 /opt/retriever_runtime

RUN --mount=type=cache,target=/root/.cache/uv \
    . /opt/retriever_runtime/bin/activate \
    && wget -qO- https://bootstrap.pypa.io/get-pip.py | python -

RUN --mount=type=cache,target=/root/.cache/uv \
    . /opt/retriever_runtime/bin/activate \
    && pip install --no-cache-dir openai

# The keyring package pins the apt source to the repo directory it came from, so
# it must match the build architecture. Server-class ARM uses "sbsa"; the
# "arm64" repo is Jetson/Tegra only and has no cuda-toolkit-13-0.
RUN --mount=type=cache,target=/root/.cache/uv \
    . /opt/retriever_runtime/bin/activate \
    && case "$(dpkg --print-architecture)" in \
         amd64) CUDA_REPO_ARCH=x86_64 ;; \
         arm64) CUDA_REPO_ARCH=sbsa ;; \
         *) echo "Unsupported architecture: $(dpkg --print-architecture)" >&2; exit 1 ;; \
       esac \
    && wget "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/${CUDA_REPO_ARCH}/cuda-keyring_1.1-1_all.deb" \
    && dpkg -i cuda-keyring_1.1-1_all.deb \
    && rm -f cuda-keyring_1.1-1_all.deb \
    && apt update && apt-get --fix-broken install -y && apt-get -y install cuda-toolkit-13-0

WORKDIR /workspace
COPY data data
COPY nemo_retriever nemo_retriever


# ---------------------------------------------------------------------------
# Install nemo_retriever and path deps (build context = repo root)
# To pick up dev changes without rebuilding, run with:
#   -v /path/to/NeMo-Retriever/main:/workspace
# The editable install points at /workspace, so the mounted tree is used.
# ---------------------------------------------------------------------------
FROM base AS install

WORKDIR /workspace

# Unbuffered stdout/stderr so CLI output appears when run without a TTY (e.g. docker run without -it)
ENV PYTHONUNBUFFERED=1

# Activate venv by default so CLI and python see nemo_retriever; mount over /workspace for dev.
ENV VIRTUAL_ENV=/opt/retriever_runtime
ENV PATH=/opt/retriever_runtime/bin:$PATH

# Editable install: at runtime, -v host_repo:/workspace overrides these dirs so dev changes apply.
SHELL ["/bin/bash", "-c"]
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=cache,target=/root/.cache/uv \
    . /opt/retriever_runtime/bin/activate \
    && uv pip install -e "./nemo_retriever[service,multimedia]" \
    && if [ "${DOWNLOAD_DEFAULT_TOKENIZER}" = "True" ]; then \
         python -c "from nemo_retriever.common.modality.txt.split import DEFAULT_TOKENIZER_MODEL_ID; from nemo_retriever.models.inference.embedding_input import resolve_embedding_input_policy; resolve_embedding_input_policy(DEFAULT_TOKENIZER_MODEL_ID, configured_max_tokens=8192, input_type='passage')"; \
       fi

# GPU service install: in-pod Hugging Face models + multimedia (ASR, SVG).
# Build target: service-gpu
FROM base AS install-service-gpu

WORKDIR /workspace

ENV PYTHONUNBUFFERED=1
ENV VIRTUAL_ENV=/opt/retriever_runtime
ENV PATH=/opt/retriever_runtime/bin:$PATH
ENV CUDA_HOME=/usr/local/cuda

RUN apt-get update && apt-get install -y --no-install-recommends \
      clang libboost-dev libomp-dev \
    && apt-get clean

SHELL ["/bin/bash", "-c"]
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=cache,target=/root/.cache/uv \
    . /opt/retriever_runtime/bin/activate \
    && TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;10.0;12.0+PTX" \
       uv sync --project nemo_retriever --active --locked --inexact --no-default-groups \
       --extra service --extra local --extra multimedia \
    && if [ "${DOWNLOAD_DEFAULT_TOKENIZER}" = "True" ]; then \
         python -c "from nemo_retriever.common.modality.txt.split import DEFAULT_TOKENIZER_MODEL_ID; from nemo_retriever.models.inference.embedding_input import resolve_embedding_input_policy; resolve_embedding_input_policy(DEFAULT_TOKENIZER_MODEL_ID, configured_max_tokens=8192, input_type='passage')"; \
       fi

# Default: run in-process pipeline (help if no args)
CMD ["/bin/bash"]

# ---------------------------------------------------------------------------
# Service profile: run the FastAPI ingest service.
#
# Build:  docker build -f Dockerfile --target service \
#             --build-arg DOWNLOAD_DEFAULT_TOKENIZER=True \
#             -t nemo-retriever-service .
#
# Run with the bundled default config:
#   docker run --rm -p 7670:7670 nemo-retriever-service
#
# Run with a custom config mounted at the well-known path:
#   docker run --rm -p 7670:7670 \
#     -v /host/path/to/retriever-service.yaml:/etc/nemo-retriever/retriever-service.yaml:ro \
#     nemo-retriever-service
#
# The container always loads its config from
#   /etc/nemo-retriever/retriever-service.yaml
# Bind-mount your file to that exact path to override the bundled default.
# ---------------------------------------------------------------------------
FROM install AS service

# Optional release metadata for OpenAPI ``info.version`` and package version helpers.
# Release builds should pass matching values, for example:
#   --build-arg RETRIEVER_VERSION=26.08.1 --build-arg RETRIEVER_RELEASE_TYPE=release
ARG RETRIEVER_VERSION=
ARG RETRIEVER_RELEASE_TYPE=dev
ENV RETRIEVER_VERSION=${RETRIEVER_VERSION}
ENV RETRIEVER_RELEASE_TYPE=${RETRIEVER_RELEASE_TYPE}
ENV RETRIEVER_BUILD_NUMBER=0
ENV RETRIEVER_SERVICE_VERSION=${RETRIEVER_VERSION}

ENV NEMO_RETRIEVER_SERVICE_CONFIG=/etc/nemo-retriever/retriever-service.yaml
ENV HF_HUB_OFFLINE=1

ENV PATH=/opt/retriever_runtime/bin:$PATH

COPY docker/scripts/retriever_service_entrypoint.sh /usr/local/bin/retriever-service-entrypoint
COPY docker/scripts/retriever_install_ffmpeg.sh /usr/local/sbin/retriever-install-ffmpeg

RUN chmod a+rx /usr/local/bin/uv /usr/local/bin/uvx /usr/local/bin/retriever-service-entrypoint \
        /usr/local/sbin/retriever-install-ffmpeg \
    && chmod -R a+rX /opt/uv \
    && groupadd -r -g 1000 nemo && useradd -r -u 1000 -g nemo -d /workspace -s /sbin/nologin nemo \
    && printf '%s\n' \
         'nemo ALL=(root) NOPASSWD: /usr/local/sbin/retriever-install-ffmpeg' \
         > /etc/sudoers.d/nemo-ffmpeg \
    && chmod 0440 /etc/sudoers.d/nemo-ffmpeg \
    && visudo -cf /etc/sudoers.d/nemo-ffmpeg \
    && mkdir -p /etc/nemo-retriever /var/lib/nemo-retriever /data/vectordb "${HF_HOME}" \
    && cp /workspace/nemo_retriever/src/nemo_retriever/service/retriever-service.yaml \
            "${NEMO_RETRIEVER_SERVICE_CONFIG}" \
    && chown -R nemo:nemo /workspace /etc/nemo-retriever /var/lib/nemo-retriever /data/vectordb "${HF_HOME}" /opt/retriever_runtime

EXPOSE 7670

USER nemo

ENTRYPOINT ["/usr/local/bin/retriever-service-entrypoint"]

CMD ["retriever", "service", "start", "--config", "/etc/nemo-retriever/retriever-service.yaml"]

# ---------------------------------------------------------------------------
# GPU service profile: FastAPI ingest service with in-pod Hugging Face models.
#
# Build:  docker build -f Dockerfile --target service-gpu \
#             --build-arg DOWNLOAD_DEFAULT_TOKENIZER=True \
#             -t nemo-retriever-service-gpu .
#
# Run (requires --gpus all and local_models.enabled in config):
#   docker run --rm --gpus all -p 7670:7670 \
#     -v /host/retriever-service.yaml:/etc/nemo-retriever/retriever-service.yaml:ro \
#     nemo-retriever-service-gpu
# ---------------------------------------------------------------------------
FROM install-service-gpu AS service-gpu

ARG RETRIEVER_VERSION=
ARG RETRIEVER_RELEASE_TYPE=dev
ENV RETRIEVER_VERSION=${RETRIEVER_VERSION}
ENV RETRIEVER_RELEASE_TYPE=${RETRIEVER_RELEASE_TYPE}
ENV RETRIEVER_BUILD_NUMBER=0
ENV RETRIEVER_SERVICE_VERSION=${RETRIEVER_VERSION}

ENV NEMO_RETRIEVER_SERVICE_CONFIG=/etc/nemo-retriever/retriever-service.yaml

ENV PATH=/opt/retriever_runtime/bin:$PATH

COPY docker/scripts/retriever_service_entrypoint.sh /usr/local/bin/retriever-service-entrypoint
COPY docker/scripts/retriever_install_ffmpeg.sh /usr/local/sbin/retriever-install-ffmpeg

RUN chmod a+rx /usr/local/bin/uv /usr/local/bin/uvx /usr/local/bin/retriever-service-entrypoint \
        /usr/local/sbin/retriever-install-ffmpeg \
    && chmod -R a+rX /opt/uv \
    && groupadd -r -g 1000 nemo && useradd -r -u 1000 -g nemo -d /workspace -s /sbin/nologin nemo \
    && printf '%s\n' \
         'nemo ALL=(root) NOPASSWD: /usr/local/sbin/retriever-install-ffmpeg' \
         > /etc/sudoers.d/nemo-ffmpeg \
    && chmod 0440 /etc/sudoers.d/nemo-ffmpeg \
    && visudo -cf /etc/sudoers.d/nemo-ffmpeg \
    && mkdir -p /etc/nemo-retriever /var/lib/nemo-retriever /data/vectordb "${HF_HOME}" \
    && cp /workspace/nemo_retriever/src/nemo_retriever/service/retriever-service.yaml \
            "${NEMO_RETRIEVER_SERVICE_CONFIG}" \
    && chown -R nemo:nemo /workspace /etc/nemo-retriever /var/lib/nemo-retriever /data/vectordb "${HF_HOME}" /opt/retriever_runtime

EXPOSE 7670

USER nemo

ENTRYPOINT ["/usr/local/bin/retriever-service-entrypoint"]

CMD ["retriever", "service", "start", "--config", "/etc/nemo-retriever/retriever-service.yaml"]
