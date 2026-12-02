# SPDX-FileCopyrightText: Copyright (c) 2024-25, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for nemo_retriever.models.inference.vllm (no vLLM install required)."""

import base64
import io
import os
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

torch = pytest.importorskip("torch")

from nemo_retriever.models.inference import vllm as vllm_inference
from nemo_retriever.models.inference.vllm import (
    apply_vllm_startup_defaults,
    embed_multimodal_with_vllm_llm,
    embed_with_vllm_llm,
)
from nemo_retriever.models.local.llama_nemotron_embed_1b_v2_embedder import LlamaNemotronEmbed1BV2Embedder


def _make_output(embedding):
    """Build a fake vLLM EmbeddingRequestOutput with out.outputs.embedding."""
    return SimpleNamespace(outputs=SimpleNamespace(embedding=embedding))


class TestEmbedWithVllmLlm:
    def test_well_formed_list_output(self):
        llm = MagicMock()
        llm.embed.return_value = [_make_output([0.1, 0.2, 0.3])]
        result = embed_with_vllm_llm(["hello"], llm)
        assert result == [[0.1, 0.2, 0.3]]

    def test_well_formed_tolist_output(self):
        """Embedding returned as a numpy-style object with .tolist()."""
        import array

        emb = array.array("f", [0.1, 0.2])
        llm = MagicMock()
        llm.embed.return_value = [_make_output(emb)]
        result = embed_with_vllm_llm(["hi"], llm)
        assert len(result) == 1
        assert len(result[0]) == 2

    def test_missing_embedding_returns_empty_list(self):
        llm = MagicMock()
        llm.embed.return_value = [SimpleNamespace(outputs=SimpleNamespace(embedding=None))]
        result = embed_with_vllm_llm(["oops"], llm)
        assert result == [[]]

    def test_prefix_prepended(self):
        llm = MagicMock()
        llm.embed.return_value = [_make_output([0.0])]
        embed_with_vllm_llm(["world"], llm, prefix="query: ")
        called_batch = llm.embed.call_args[0][0]
        assert called_batch == ["query: world"]

    def test_normalize_false_translates_to_pooling_params(self, monkeypatch):
        class FakePoolingParams:
            def __init__(self, *, use_activation):
                self.use_activation = use_activation

        fake_vllm = ModuleType("vllm")
        fake_vllm.__path__ = []
        fake_pooling_params = ModuleType("vllm.pooling_params")
        fake_pooling_params.PoolingParams = FakePoolingParams
        monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
        monkeypatch.setitem(sys.modules, "vllm.pooling_params", fake_pooling_params)

        llm = MagicMock()
        llm.embed.return_value = [_make_output([0.0])]
        embed_with_vllm_llm(["world"], llm, normalize=False)
        pooling_params = llm.embed.call_args.kwargs["pooling_params"]
        assert isinstance(pooling_params, FakePoolingParams)
        assert pooling_params.use_activation is False

    def test_normalize_true_preserves_vllm_defaults(self):
        llm = MagicMock()
        llm.embed.return_value = [_make_output([0.0])]
        embed_with_vllm_llm(["world"], llm, normalize=True)
        assert "pooling_params" not in llm.embed.call_args.kwargs

    def test_normalize_false_import_error_raises_runtime_error(self, monkeypatch):
        fake_vllm = ModuleType("vllm")
        fake_vllm.__path__ = []
        monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
        monkeypatch.delitem(sys.modules, "vllm.pooling_params", raising=False)

        llm = MagicMock()
        with pytest.raises(RuntimeError, match="Failed to create PoolingParams"):
            embed_with_vllm_llm(["world"], llm, normalize=False)
        llm.embed.assert_not_called()

    def test_empty_prompts_early_return(self):
        llm = MagicMock()
        result = embed_with_vllm_llm([], llm)
        llm.embed.assert_not_called()
        assert result == []

    def test_batching(self):
        """Verifies batch_size splits calls correctly."""
        llm = MagicMock()
        llm.embed.side_effect = lambda batch: [_make_output([float(i)]) for i in range(len(batch))]
        result = embed_with_vllm_llm(["a", "b", "c"], llm, batch_size=2)
        assert llm.embed.call_count == 2
        assert len(result) == 3


def _make_minimal_b64() -> str:
    """Return a minimal valid base64-encoded 1x1 pixel PNG."""
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (1, 1), color=(128, 128, 128)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _make_vllm_vl_embedder():
    """Instantiate LlamaNemotronEmbedVL1BV2VLLMEmbedder without GPU init."""
    from nemo_retriever.models.local.llama_nemotron_embed_vl_1b_v2_embedder import (
        LlamaNemotronEmbedVL1BV2VLLMEmbedder,
    )

    with patch.object(LlamaNemotronEmbedVL1BV2VLLMEmbedder, "__post_init__", lambda self: None):
        embedder = LlamaNemotronEmbedVL1BV2VLLMEmbedder()
    embedder._llm = MagicMock()
    return embedder


def _make_hf_vl_embedder():
    from nemo_retriever.models.local.llama_nemotron_embed_vl_1b_v2_embedder import (
        LlamaNemotronEmbedVL1BV2Embedder,
    )

    embedder = LlamaNemotronEmbedVL1BV2Embedder()
    embedder._model = MagicMock()
    embedder._model.encode_documents.side_effect = lambda *, texts: torch.ones((len(texts), 2))
    embedder._ensure_loaded = lambda: None
    return embedder


def test_hf_vl_text_limit_uses_the_checkpoint_supported_maximum() -> None:
    embedder = _make_hf_vl_embedder()
    embedder.max_length = 4096

    embedder._set_p_max_length("text")

    assert embedder._model.processor.p_max_length == 4096


class TestEmbedMultimodalWithVllmLlm:
    def test_basic_prompt_dict(self):
        llm = MagicMock()
        llm.embed.return_value = [_make_output([0.1, 0.2, 0.3])]
        result = embed_multimodal_with_vllm_llm(
            [{"prompt": "passage: <image> ", "multi_modal_data": {"image": MagicMock()}}], llm
        )
        assert result == [[0.1, 0.2, 0.3]]

    def test_empty_list_early_return(self):
        llm = MagicMock()
        result = embed_multimodal_with_vllm_llm([], llm)
        llm.embed.assert_not_called()
        assert result == []

    def test_none_embedding_returns_empty_slot(self):
        llm = MagicMock()
        llm.embed.return_value = [SimpleNamespace(outputs=SimpleNamespace(embedding=None))]
        result = embed_multimodal_with_vllm_llm(
            [{"prompt": "passage: <image> ", "multi_modal_data": {"image": MagicMock()}}], llm
        )
        assert result == [[]]

    def test_batching_splits_calls(self):
        llm = MagicMock()
        llm.embed.side_effect = lambda batch: [_make_output([0.0]) for _ in batch]
        items = [{"prompt": "passage: <image> ", "multi_modal_data": {"image": MagicMock()}}] * 3
        embed_multimodal_with_vllm_llm(items, llm, batch_size=1)
        assert llm.embed.call_count == 3

    def test_tolist_output_path(self):
        import array

        emb = array.array("f", [0.5, 0.6])
        llm = MagicMock()
        llm.embed.return_value = [_make_output(emb)]
        result = embed_multimodal_with_vllm_llm(
            [{"prompt": "passage: <image> ", "multi_modal_data": {"image": MagicMock()}}], llm
        )
        assert len(result) == 1
        assert len(result[0]) == 2

    def test_normalize_false_translates_to_pooling_params(self, monkeypatch):
        class FakePoolingParams:
            def __init__(self, *, use_activation):
                self.use_activation = use_activation

        fake_vllm = ModuleType("vllm")
        fake_vllm.__path__ = []
        fake_pooling_params = ModuleType("vllm.pooling_params")
        fake_pooling_params.PoolingParams = FakePoolingParams
        monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
        monkeypatch.setitem(sys.modules, "vllm.pooling_params", fake_pooling_params)

        llm = MagicMock()
        llm.embed.return_value = [_make_output([0.0])]
        embed_multimodal_with_vllm_llm([{"prompt": "<image>"}], llm, normalize=False)
        pooling_params = llm.embed.call_args.kwargs["pooling_params"]
        assert pooling_params.use_activation is False


class TestCreateVllmLlm:
    def setup_method(self):
        pytest.importorskip("vllm", reason="vLLM not installed")

    @pytest.mark.parametrize("attention_backend", [None, "TRITON_ATTN"])
    def test_attention_backend_forwarded(self, attention_backend):
        with patch("vllm.LLM") as mock_llm_cls:
            mock_llm_cls.return_value = MagicMock()
            from nemo_retriever.models.inference.vllm import create_vllm_llm

            create_vllm_llm("some-model", attention_backend=attention_backend)
        assert mock_llm_cls.call_args.kwargs["attention_backend"] == attention_backend

    def test_limit_mm_per_prompt_absent_by_default(self):
        # LLM is imported inside create_vllm_llm's body, so patch at its source
        with patch("vllm.LLM") as mock_llm_cls:
            mock_llm_cls.return_value = MagicMock()
            from nemo_retriever.models.inference.vllm import create_vllm_llm

            create_vllm_llm("some-model")
        _, kwargs = mock_llm_cls.call_args
        assert "limit_mm_per_prompt" not in kwargs
        assert kwargs["attention_backend"] == "FLASH_ATTN"

    def test_limit_mm_per_prompt_forwarded_when_provided(self):
        with patch("vllm.LLM") as mock_llm_cls:
            mock_llm_cls.return_value = MagicMock()
            from nemo_retriever.models.inference.vllm import create_vllm_llm

            create_vllm_llm("some-model", limit_mm_per_prompt={"image": 1})
        _, kwargs = mock_llm_cls.call_args
        assert kwargs.get("limit_mm_per_prompt") == {"image": 1}

    def test_applies_vllm_startup_defaults_before_constructing_llm(self, monkeypatch):
        monkeypatch.delenv("VLLM_DEEP_GEMM_WARMUP", raising=False)
        with patch("vllm.LLM") as mock_llm_cls:
            mock_llm_cls.return_value = MagicMock()
            from nemo_retriever.models.inference.vllm import create_vllm_llm

            create_vllm_llm("some-model")

        assert os.environ["VLLM_DEEP_GEMM_WARMUP"] == "skip"


class TestVllmStartupDefaults:
    def test_deep_gemm_warmup_defaults_to_skip(self, monkeypatch):
        monkeypatch.delenv("VLLM_DEEP_GEMM_WARMUP", raising=False)

        apply_vllm_startup_defaults()

        assert os.environ["VLLM_DEEP_GEMM_WARMUP"] == "skip"

    def test_deep_gemm_warmup_respects_user_override(self, monkeypatch):
        monkeypatch.setenv("VLLM_DEEP_GEMM_WARMUP", "full")

        apply_vllm_startup_defaults()

        assert os.environ["VLLM_DEEP_GEMM_WARMUP"] == "full"

    def test_flashinfer_sampler_defaults_off(self, monkeypatch):
        monkeypatch.delenv("VLLM_USE_FLASHINFER_SAMPLER", raising=False)

        apply_vllm_startup_defaults()

        assert os.environ["VLLM_USE_FLASHINFER_SAMPLER"] == "0"

    def test_flashinfer_sampler_respects_user_override(self, monkeypatch):
        monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "1")

        apply_vllm_startup_defaults()

        assert os.environ["VLLM_USE_FLASHINFER_SAMPLER"] == "1"

    def test_single_gpu_keeps_nvlink_collectives_untouched(self, monkeypatch):
        monkeypatch.delenv("NCCL_NVLS_ENABLE", raising=False)
        monkeypatch.delenv("TORCH_SYMM_MEM_DISABLE_MULTICAST", raising=False)
        monkeypatch.setattr(vllm_inference, "nvlink_is_available", lambda **_kwargs: False)

        apply_vllm_startup_defaults(tensor_parallel_size=1)

        assert "NCCL_NVLS_ENABLE" not in os.environ
        assert "TORCH_SYMM_MEM_DISABLE_MULTICAST" not in os.environ

    def test_tensor_parallel_without_nvlink_disables_multicast_collectives(self, monkeypatch):
        monkeypatch.delenv("NCCL_NVLS_ENABLE", raising=False)
        monkeypatch.delenv("TORCH_SYMM_MEM_DISABLE_MULTICAST", raising=False)
        monkeypatch.setattr(vllm_inference, "nvlink_is_available", lambda **_kwargs: False)

        apply_vllm_startup_defaults(tensor_parallel_size=2)

        assert os.environ["NCCL_NVLS_ENABLE"] == "0"
        assert os.environ["TORCH_SYMM_MEM_DISABLE_MULTICAST"] == "1"

    def test_tensor_parallel_with_nvlink_keeps_multicast_collectives(self, monkeypatch):
        monkeypatch.delenv("NCCL_NVLS_ENABLE", raising=False)
        monkeypatch.delenv("TORCH_SYMM_MEM_DISABLE_MULTICAST", raising=False)
        monkeypatch.setattr(vllm_inference, "nvlink_is_available", lambda **_kwargs: True)

        apply_vllm_startup_defaults(tensor_parallel_size=2)

        assert "NCCL_NVLS_ENABLE" not in os.environ
        assert "TORCH_SYMM_MEM_DISABLE_MULTICAST" not in os.environ

    def test_nvlink_fallback_respects_user_override(self, monkeypatch):
        monkeypatch.setenv("NCCL_NVLS_ENABLE", "1")
        monkeypatch.delenv("TORCH_SYMM_MEM_DISABLE_MULTICAST", raising=False)
        monkeypatch.setattr(vllm_inference, "nvlink_is_available", lambda **_kwargs: False)

        apply_vllm_startup_defaults(tensor_parallel_size=2)

        assert os.environ["NCCL_NVLS_ENABLE"] == "1"
        assert os.environ["TORCH_SYMM_MEM_DISABLE_MULTICAST"] == "1"


class TestNvlinkDetection:
    def _install_fake_pynvml(self, monkeypatch, *, devices_link_states, link_peers=None, support_remote_pci=True):
        """Install a fake ``pynvml``.

        ``link_peers`` maps a device index to the peer of each of its links:
        another device index, or ``"switch"`` for an NVSwitch endpoint.
        """

        class FakeNVMLError(Exception):
            pass

        fake = ModuleType("pynvml")
        fake.NVMLError = FakeNVMLError
        fake.NVML_NVLINK_MAX_LINKS = max((len(states) for states in devices_link_states), default=1)
        fake.nvmlInit = lambda: None
        fake.nvmlShutdown = lambda: None
        fake.nvmlDeviceGetCount = lambda: len(devices_link_states)
        fake.nvmlDeviceGetHandleByIndex = lambda index: index
        fake.nvmlDeviceGetPciInfo = lambda handle: SimpleNamespace(busId=f"0000:0{int(handle)}:00.0".encode())

        def get_nvlink_state(handle, link):
            try:
                state = devices_link_states[int(handle)][link]
            except IndexError as exc:
                raise FakeNVMLError("invalid link") from exc
            if state is None:
                raise FakeNVMLError("not supported")
            return state

        def get_remote_pci_info(handle, link):
            peers = (link_peers or {}).get(int(handle), [])
            peer = peers[link] if link < len(peers) else None
            if peer is None:
                raise FakeNVMLError("remote pci info unavailable")
            if peer == "switch":
                return SimpleNamespace(busId=b"0000:ff:00.0")
            return SimpleNamespace(busId=f"0000:0{int(peer)}:00.0".encode())

        fake.nvmlDeviceGetNvLinkState = get_nvlink_state
        if support_remote_pci:
            fake.nvmlDeviceGetNvLinkRemotePciInfo = get_remote_pci_info
        monkeypatch.setitem(sys.modules, "pynvml", fake)
        return fake

    def test_active_link_reports_available(self, monkeypatch):
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        self._install_fake_pynvml(
            monkeypatch,
            devices_link_states=[[0, 1], [0, 1]],
            link_peers={0: [None, 1], 1: [None, 0]},
        )

        assert vllm_inference.nvlink_is_available() is True

    def test_active_link_to_gpu_outside_tp_group_reports_unavailable(self, monkeypatch):
        # Separately bridged pairs 0-1 and 2-3: a TP group of 0 and 2 has active
        # links on both devices, but neither reaches the other TP member.
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,2")
        self._install_fake_pynvml(
            monkeypatch,
            devices_link_states=[[1], [1], [1], [1]],
            link_peers={0: [1], 1: [0], 2: [3], 3: [2]},
        )

        assert vllm_inference.nvlink_is_available(tensor_parallel_size=2) is False

    def test_nvswitch_peer_reports_available(self, monkeypatch):
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        self._install_fake_pynvml(
            monkeypatch,
            devices_link_states=[[1], [1]],
            link_peers={0: ["switch"], 1: ["switch"]},
        )

        assert vllm_inference.nvlink_is_available(tensor_parallel_size=2) is True

    def test_unreportable_peer_trusts_active_link(self, monkeypatch):
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        self._install_fake_pynvml(
            monkeypatch,
            devices_link_states=[[1], [1]],
            support_remote_pci=False,
        )

        assert vllm_inference.nvlink_is_available(tensor_parallel_size=2) is True

    def test_no_link_support_reports_unavailable(self, monkeypatch):
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        self._install_fake_pynvml(monkeypatch, devices_link_states=[[None], [None]])

        assert vllm_inference.nvlink_is_available() is False

    def test_inactive_links_report_unavailable(self, monkeypatch):
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        self._install_fake_pynvml(monkeypatch, devices_link_states=[[0, 0], [0, 0]])

        assert vllm_inference.nvlink_is_available() is False

    def test_visible_pcie_pair_ignores_unrelated_nvlink_devices(self, monkeypatch):
        # Host has NVLink on 0/1, but CUDA_VISIBLE_DEVICES selects the PCIe-only 2/3 pair.
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
        self._install_fake_pynvml(
            monkeypatch,
            devices_link_states=[[1], [1], [0], [0]],
        )

        assert vllm_inference.nvlink_is_available(tensor_parallel_size=2) is False

    def test_visible_nvlink_pair_reports_available(self, monkeypatch):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
        self._install_fake_pynvml(
            monkeypatch,
            devices_link_states=[[1], [1], [0], [0]],
            link_peers={0: [1], 1: [0]},
        )

        assert vllm_inference.nvlink_is_available(tensor_parallel_size=2) is True

    def test_tp_group_ignores_extra_visible_nvlink_devices(self, monkeypatch):
        # Four visible GPUs: TP=2 uses physical 0/1 (PCIe-only). NVLink on 2/3
        # must not keep multicast enabled for the TP shard.
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
        self._install_fake_pynvml(
            monkeypatch,
            devices_link_states=[[0], [0], [1], [1]],
            link_peers={2: [3], 3: [2]},
        )

        assert vllm_inference.nvlink_is_available(tensor_parallel_size=2) is False
        assert vllm_inference.nvlink_is_available(tensor_parallel_size=4) is True

    def test_uuid_visible_devices_assume_available(self, monkeypatch):
        """UUID selections are not resolved here, so keep vLLM's own defaults."""
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-deadbeef")
        self._install_fake_pynvml(monkeypatch, devices_link_states=[[0], [0]])

        assert vllm_inference.nvlink_is_available(tensor_parallel_size=2) is True

    def test_missing_nvml_assumes_available(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "pynvml", None)

        assert vllm_inference.nvlink_is_available() is True

    def test_nvml_init_error_assumes_available(self, monkeypatch):
        class FakeNVMLError(Exception):
            pass

        fake = ModuleType("pynvml")
        fake.NVMLError = FakeNVMLError

        def fail_init():
            raise FakeNVMLError("init failed")

        fake.nvmlInit = fail_init
        monkeypatch.setitem(sys.modules, "pynvml", fake)

        assert vllm_inference.nvlink_is_available() is True


class TestVLLMEmbedderImages:
    def setup_method(self):
        self.embedder = _make_vllm_vl_embedder()

    def test_empty_input_returns_empty_tensor(self):
        result = self.embedder.embed_images([])
        assert isinstance(result, torch.Tensor)
        assert result.shape == (0, 2048)

    def test_all_blank_b64_returns_empty_tensor(self):
        result = self.embedder.embed_images(["", "   "])
        assert result.shape == (0, 2048)

    def test_calls_multimodal_helper(self):
        b64 = _make_minimal_b64()
        with patch("nemo_retriever.models.inference.vllm.embed_multimodal_with_vllm_llm") as mock_mm:
            mock_mm.return_value = [[0.6, 0.8]]
            self.embedder.embed_images([b64])
        mock_mm.assert_called_once()
        prompt_dicts = mock_mm.call_args[0][0]
        assert len(prompt_dicts) == 1
        assert "prompt" in prompt_dicts[0]
        assert "multi_modal_data" in prompt_dicts[0]
        assert "image" in prompt_dicts[0]["multi_modal_data"]

    def test_prompt_contains_image_token_and_prefix(self):
        b64 = _make_minimal_b64()
        captured = []
        with patch(
            "nemo_retriever.models.inference.vllm.embed_multimodal_with_vllm_llm",
            side_effect=lambda dicts, llm, **kw: captured.extend(dicts) or [[0.1, 0.2]],
        ):
            self.embedder.embed_images([b64])
        assert "passage:" in captured[0]["prompt"]
        assert "<image>" in captured[0]["prompt"]

    def test_output_is_l2_normalized(self):
        b64 = _make_minimal_b64()
        with patch(
            "nemo_retriever.models.inference.vllm.embed_multimodal_with_vllm_llm",
            return_value=[[3.0, 4.0]],
        ):
            result = self.embedder.embed_images([b64])
        assert result.shape == (1, 2)
        assert abs(float(torch.norm(result, dim=-1).item()) - 1.0) < 1e-5

    def test_output_is_unnormalized_when_normalize_false(self):
        self.embedder.normalize = False
        b64 = _make_minimal_b64()
        with patch(
            "nemo_retriever.models.inference.vllm.embed_multimodal_with_vllm_llm",
            return_value=[[3.0, 4.0]],
        ) as mock_mm:
            result = self.embedder.embed_images([b64])
        assert mock_mm.call_args.kwargs["normalize"] is False
        assert result.tolist() == [[3.0, 4.0]]

    def test_no_valid_embeddings_raise_instead_of_fabricating_vectors(self):
        b64 = _make_minimal_b64()
        with patch(
            "nemo_retriever.models.inference.vllm.embed_multimodal_with_vllm_llm",
            return_value=[[]],
        ):
            with pytest.raises(RuntimeError, match=r"failed to return.*1/1"):
                self.embedder.embed_images([b64])


def _make_text_embedder():
    with patch.object(LlamaNemotronEmbed1BV2Embedder, "__post_init__", lambda self: None):
        embedder = LlamaNemotronEmbed1BV2Embedder()
    embedder._llm = MagicMock()
    return embedder


class TestLlamaNemotronEmbed1BV2Embedder:
    def setup_method(self):
        self.embedder = _make_text_embedder()

    @pytest.mark.parametrize("attention_backend", [None, "FLASH_ATTN"])
    def test_engine_forwards_attention_backend(self, attention_backend):
        embedder = LlamaNemotronEmbed1BV2Embedder(
            model_id="google/embeddinggemma-2", attention_backend=attention_backend
        )
        with patch("nemo_retriever.models.inference.vllm.create_vllm_llm") as create:
            embedder._ensure_loaded()
        assert create.call_args.kwargs["attention_backend"] == attention_backend

    def test_finalize_vectors_rejects_one_missing_output(self):
        with pytest.raises(RuntimeError, match=r"failed to return.*1/2"):
            self.embedder._finalize_vectors([[1.0, 0.0], []])

    def test_embed_uses_passage_prefix_by_default(self):
        with patch("nemo_retriever.models.inference.vllm.embed_with_vllm_llm", return_value=[[0.6, 0.8]]) as mock_fn:
            self.embedder.embed(["hello"])
        assert mock_fn.call_args[1].get("prefix") == "passage: "
        assert "use_activation" not in mock_fn.call_args[1]
        assert mock_fn.call_args[1].get("normalize") is True

    def test_embed_queries_uses_query_prefix(self):
        with patch("nemo_retriever.models.inference.vllm.embed_with_vllm_llm", return_value=[[0.6, 0.8]]) as mock_fn:
            self.embedder.embed_queries(["hello"])
        assert mock_fn.call_args[1].get("prefix") == "query: "
        assert "use_activation" not in mock_fn.call_args[1]
        assert mock_fn.call_args[1].get("normalize") is True

    def test_embed_blank_inputs_preserves_cardinality(self):
        with patch(
            "nemo_retriever.models.inference.vllm.embed_with_vllm_llm",
            return_value=[[1.0, 0.0], [0.0, 1.0]],
        ) as mock_fn:
            result = self.embedder.embed(["", "  "])

        assert result.shape == (2, 2)
        assert mock_fn.call_args.args[0] == ["", "  "]

    def test_unload_clears_llm(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.embedder.unload()
        assert self.embedder._llm is None


class TestLlamaNemotronEmbed1BV2EmbedderNormalization:
    def test_output_is_l2_normalized_by_default(self):
        embedder = _make_text_embedder()
        with patch("nemo_retriever.models.inference.vllm.embed_with_vllm_llm", return_value=[[3.0, 4.0]]):
            result = embedder.embed(["text"])
        assert abs(float(torch.norm(result, dim=-1).item()) - 1.0) < 1e-5

    def test_output_unnormalized_when_normalize_false(self):
        embedder = _make_text_embedder()
        embedder.normalize = False
        with patch("nemo_retriever.models.inference.vllm.embed_with_vllm_llm", return_value=[[3.0, 4.0]]) as mock_fn:
            result = embedder.embed(["text"])
        assert mock_fn.call_args[1].get("normalize") is False
        assert abs(float(result[0][0].item()) - 3.0) < 1e-5

    def test_query_output_unnormalized_when_normalize_false(self):
        embedder = _make_text_embedder()
        embedder.normalize = False
        with patch("nemo_retriever.models.inference.vllm.embed_with_vllm_llm", return_value=[[3.0, 4.0]]) as mock_fn:
            result = embedder.embed_queries(["text"])
        assert mock_fn.call_args[1].get("normalize") is False
        assert abs(float(result[0][0].item()) - 3.0) < 1e-5


class TestLlamaNemotronEmbedVL1BV2VLLMEmbedderNormalization:
    def test_text_blank_inputs_preserve_cardinality(self):
        embedder = _make_vllm_vl_embedder()
        with patch(
            "nemo_retriever.models.inference.vllm.embed_with_vllm_llm",
            return_value=[[1.0, 0.0], [0.0, 1.0]],
        ) as mock_fn:
            result = embedder.embed(["content", "  "])

        assert result.shape == (2, 2)
        assert mock_fn.call_args.args[0] == ["content", "  "]

    def test_text_output_unnormalized_when_normalize_false(self):
        embedder = _make_vllm_vl_embedder()
        embedder.normalize = False
        with patch("nemo_retriever.models.inference.vllm.embed_with_vllm_llm", return_value=[[3.0, 4.0]]) as mock_fn:
            result = embedder.embed(["text"])
        assert mock_fn.call_args.kwargs["normalize"] is False
        assert result.tolist() == [[3.0, 4.0]]

    def test_query_output_unnormalized_when_normalize_false(self):
        embedder = _make_vllm_vl_embedder()
        embedder.normalize = False
        with patch("nemo_retriever.models.inference.vllm.embed_with_vllm_llm", return_value=[[3.0, 4.0]]) as mock_fn:
            result = embedder.embed_queries(["text"])
        assert mock_fn.call_args.kwargs["normalize"] is False
        assert result.tolist() == [[3.0, 4.0]]


def test_hf_vl_text_blank_inputs_preserve_cardinality() -> None:
    embedder = _make_hf_vl_embedder()

    result = embedder.embed(["content", "  "])

    assert result.shape == (2, 2)
    assert embedder._model.encode_documents.call_args.kwargs["texts"] == ["content", "  "]


class TestVLLMEmbedderTextImage:
    def setup_method(self):
        self.embedder = _make_vllm_vl_embedder()

    def test_empty_images_returns_empty_tensor(self):
        result = self.embedder.embed_text_image(["text"], [""])
        assert result.shape == (0, 2048)

    def test_all_blank_b64_returns_empty_tensor(self):
        result = self.embedder.embed_text_image(["a", "b"], ["", "   "])
        assert result.shape == (0, 2048)

    def test_calls_multimodal_helper(self):
        b64 = _make_minimal_b64()
        with patch(
            "nemo_retriever.models.inference.vllm.embed_multimodal_with_vllm_llm",
            return_value=[[0.6, 0.8]],
        ) as mock_mm:
            self.embedder.embed_text_image(["hello"], [b64])
        mock_mm.assert_called_once()

    def test_prompt_contains_image_token_and_text(self):
        b64 = _make_minimal_b64()
        captured = []
        with patch(
            "nemo_retriever.models.inference.vllm.embed_multimodal_with_vllm_llm",
            side_effect=lambda dicts, llm, **kw: captured.extend(dicts) or [[0.1, 0.2]],
        ):
            self.embedder.embed_text_image(["my document text"], [b64])
        assert "<image>" in captured[0]["prompt"]
        assert "my document text" in captured[0]["prompt"]

    def test_empty_b64_rows_filtered(self):
        b64 = _make_minimal_b64()
        captured = []
        with patch(
            "nemo_retriever.models.inference.vllm.embed_multimodal_with_vllm_llm",
            side_effect=lambda dicts, llm, **kw: captured.extend(dicts) or [[0.1, 0.2]],
        ):
            self.embedder.embed_text_image(["text a", "text b"], [b64, ""])
        assert len(captured) == 1

    def test_output_is_l2_normalized(self):
        b64 = _make_minimal_b64()
        with patch(
            "nemo_retriever.models.inference.vllm.embed_multimodal_with_vllm_llm",
            return_value=[[3.0, 4.0]],
        ):
            result = self.embedder.embed_text_image(["text"], [b64])
        assert result.shape == (1, 2)
        assert abs(float(torch.norm(result, dim=-1).item()) - 1.0) < 1e-5

    def test_output_is_unnormalized_when_normalize_false(self):
        self.embedder.normalize = False
        b64 = _make_minimal_b64()
        with patch(
            "nemo_retriever.models.inference.vllm.embed_multimodal_with_vllm_llm",
            return_value=[[3.0, 4.0]],
        ) as mock_mm:
            result = self.embedder.embed_text_image(["text"], [b64])
        assert mock_mm.call_args.kwargs["normalize"] is False
        assert result.tolist() == [[3.0, 4.0]]


def test_async_embed_engine_submits_each_prompt_and_keeps_prompt_order(monkeypatch):
    pytest.importorskip("vllm", reason="vLLM not installed")
    import asyncio
    import threading

    from vllm import PoolingParams
    from vllm.outputs import EmbeddingRequestOutput
    from vllm.renderers.inputs import preprocess

    from nemo_retriever.models.inference.vllm import AsyncEmbedEngine

    submitted = []

    class _Renderer:
        default_cmpl_tok_params = SimpleNamespace(with_kwargs=lambda **kwargs: kwargs)

        def render_cmpl(self, prompts, tok_params):
            assert tok_params == {"truncation": False}
            return prompts

    class _Engine:
        renderer = _Renderer()
        model_config = object()

        async def encode(self, engine_input, params, request_id):
            submitted.append((engine_input, params.task, request_id))
            # Later prompts finish first; outputs must still follow prompt order.
            await asyncio.sleep(0.01 * (3 - engine_input))
            yield f"out-{engine_input}"

    monkeypatch.setattr(preprocess, "parse_model_prompt", lambda _config, prompt: prompt)
    monkeypatch.setattr(EmbeddingRequestOutput, "from_base", staticmethod(lambda output: output))
    engine = AsyncEmbedEngine.__new__(AsyncEmbedEngine)
    engine._loop = asyncio.new_event_loop()
    threading.Thread(target=engine._loop.run_forever, daemon=True).start()
    engine.engine = _Engine()
    engine._ids = iter(range(10))
    try:
        outputs = engine.embed([0, 1, 2], pooling_params=PoolingParams(), tokenization_kwargs={"truncation": False})
    finally:
        engine._loop.call_soon_threadsafe(engine._loop.stop)

    assert outputs == ["out-0", "out-1", "out-2"]
    assert sorted(item[0] for item in submitted) == [0, 1, 2]
    assert {item[1] for item in submitted} == {"embed"}
    assert len({item[2] for item in submitted}) == 3


def test_async_embed_engine_cancels_other_prompts_when_one_fails(monkeypatch) -> None:
    import asyncio
    import itertools
    import threading

    pytest.importorskip("vllm")
    import vllm.renderers.inputs.preprocess as preprocess

    monkeypatch.setattr(preprocess, "parse_model_prompt", lambda _config, prompt: prompt)
    cancelled = []

    async def encode(prompt, _params, _request_id):
        if prompt == "bad":
            await asyncio.sleep(0.01)
            raise ValueError("bad prompt")
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.append(prompt)
            raise
        yield None

    renderer = SimpleNamespace(
        default_cmpl_tok_params=SimpleNamespace(with_kwargs=lambda **_: None),
        render_cmpl=lambda prompts, _params: prompts,
    )
    engine = vllm_inference.AsyncEmbedEngine.__new__(vllm_inference.AsyncEmbedEngine)
    engine.engine = SimpleNamespace(renderer=renderer, model_config=None, encode=encode)
    engine._ids = itertools.count()
    engine._loop = asyncio.new_event_loop()
    threading.Thread(target=engine._loop.run_forever, daemon=True).start()
    try:
        with pytest.raises(ValueError, match="bad prompt"):
            engine.embed(["a", "bad", "b"])
    finally:
        engine._loop.call_soon_threadsafe(engine._loop.stop)
    assert sorted(cancelled) == ["a", "b"]


@pytest.mark.parametrize("explicit_shutdown", [True, False])
def test_async_embed_engine_closes_its_event_loop(monkeypatch, explicit_shutdown) -> None:
    import gc
    import threading

    pytest.importorskip("vllm")
    import vllm.engine.arg_utils as arg_utils
    from vllm.v1.engine.async_llm import AsyncLLM

    monkeypatch.setattr(arg_utils, "AsyncEngineArgs", lambda **kwargs: kwargs)
    monkeypatch.setattr(AsyncLLM, "from_engine_args", lambda *args, **kwargs: MagicMock())
    before = set(threading.enumerate())
    engine = vllm_inference.AsyncEmbedEngine(model="model")
    (thread,) = set(threading.enumerate()) - before
    loop = engine._loop

    if explicit_shutdown:
        engine.shutdown()
    else:
        del engine
        gc.collect()
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert loop.is_closed()


def test_async_embed_engine_retries_cache_miss_with_image_and_keeps_successful_peer(monkeypatch):
    """A cache miss rerenders only that original prompt with media attached."""
    import asyncio
    import itertools
    import threading

    pytest.importorskip("vllm")
    from vllm.outputs import EmbeddingRequestOutput
    from vllm.renderers.inputs import preprocess

    monkeypatch.setattr(preprocess, "parse_model_prompt", lambda _config, prompt: prompt)
    monkeypatch.setattr(EmbeddingRequestOutput, "from_base", staticmethod(lambda output: output))
    prompts = [
        {"prompt": "good", "multi_modal_data": {"image": object()}},
        {"prompt": "recover", "multi_modal_data": {"image": object()}},
    ]
    rendered = []
    submitted = []

    class Renderer:
        default_cmpl_tok_params = SimpleNamespace(with_kwargs=lambda **kwargs: kwargs)

        def render_cmpl(self, values, tok_params, *, skip_mm_cache=False):
            assert tok_params == {"truncation": False}
            rendered.append((values[0], skip_mm_cache))
            return [(values[0], skip_mm_cache)]

    async def encode(engine_input, params, request_id):
        prompt, bypass = engine_input
        submitted.append((prompt["prompt"], request_id, params.task))
        if prompt["prompt"] == "recover" and not bypass:
            yield SimpleNamespace(
                error=SimpleNamespace(
                    code="multimodal_cache_miss",
                    message="cache miss",
                    retryable=True,
                )
            )
        else:
            # Recovery finishes before the successful peer; ordering must survive.
            await asyncio.sleep(0.01 if prompt["prompt"] == "good" else 0)
            yield SimpleNamespace(error=None, value=prompt["prompt"])

    engine = vllm_inference.AsyncEmbedEngine.__new__(vllm_inference.AsyncEmbedEngine)
    engine.engine = SimpleNamespace(renderer=Renderer(), model_config=None, encode=encode)
    engine._ids = itertools.count()
    engine._loop = asyncio.new_event_loop()
    thread = threading.Thread(target=engine._loop.run_forever, daemon=True)
    thread.start()
    try:
        outputs = engine.embed(prompts, tokenization_kwargs={"truncation": False})
    finally:
        engine._loop.call_soon_threadsafe(engine._loop.stop)
        thread.join(timeout=5)
        engine._loop.close()
    assert [output.value for output in outputs] == ["good", "recover"]
    assert [(name, task) for name, _, task in submitted].count(("good", "embed")) == 1
    assert [(name, task) for name, _, task in submitted].count(("recover", "embed")) == 2
    assert len({request_id for _, request_id, _ in submitted}) == 3
    assert [(prompt["prompt"], bypass) for prompt, bypass in rendered] == [
        ("good", False),
        ("recover", False),
        ("recover", True),
    ]
    assert all(prompt is prompts[1] for prompt, _ in rendered if prompt["prompt"] == "recover")


@pytest.mark.parametrize(
    "code,retryable,expected_attempts",
    [("multimodal_cache_miss", True, 2), ("multimodal_cache_miss", False, 1), ("invalid_input", True, 1)],
)
def test_async_embed_engine_limits_retries_and_surfaces_structured_errors(
    monkeypatch, code, retryable, expected_attempts
):
    import asyncio
    import itertools
    import threading

    pytest.importorskip("vllm")
    from vllm.outputs import EmbeddingRequestOutput
    from vllm.renderers.inputs import preprocess

    monkeypatch.setattr(preprocess, "parse_model_prompt", lambda _config, prompt: prompt)
    # An errored response must never be converted into an empty embedding.
    monkeypatch.setattr(
        EmbeddingRequestOutput, "from_base", staticmethod(lambda _: pytest.fail("converted error output"))
    )
    submissions = []
    renderer = SimpleNamespace(
        default_cmpl_tok_params=SimpleNamespace(with_kwargs=lambda **_: None),
        render_cmpl=lambda prompts, _params, **kwargs: prompts,
    )

    async def encode(prompt, _params, request_id):
        submissions.append(request_id)
        yield SimpleNamespace(error=SimpleNamespace(code=code, message="request rejected", retryable=retryable))

    engine = vllm_inference.AsyncEmbedEngine.__new__(vllm_inference.AsyncEmbedEngine)
    engine.engine = SimpleNamespace(renderer=renderer, model_config=None, encode=encode)
    engine._ids = itertools.count()
    engine._loop = asyncio.new_event_loop()
    thread = threading.Thread(target=engine._loop.run_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(RuntimeError, match=code) as exc_info:
            engine.embed(["bad"])
    finally:
        engine._loop.call_soon_threadsafe(engine._loop.stop)
        thread.join(timeout=5)
        engine._loop.close()
    assert len(submissions) == len(set(submissions)) == expected_attempts
    message = str(exc_info.value)
    assert "Check the vLLM engine logs" in message
    assert "report the failure with those logs" in message
    assert ("after cache-recovery retry" in message) == (expected_attempts == 2)


@pytest.mark.parametrize("after_cache_miss", [False, True])
def test_async_embed_engine_rejects_no_output_before_conversion(monkeypatch, after_cache_miss):
    """An empty stream fails clearly, including when it follows a cache miss."""
    import asyncio
    import itertools
    import threading

    pytest.importorskip("vllm")
    from vllm.outputs import EmbeddingRequestOutput
    from vllm.renderers.inputs import preprocess

    monkeypatch.setattr(preprocess, "parse_model_prompt", lambda _config, prompt: prompt)
    monkeypatch.setattr(
        EmbeddingRequestOutput, "from_base", staticmethod(lambda _: pytest.fail("converted missing output"))
    )
    submissions = []
    renderer = SimpleNamespace(
        default_cmpl_tok_params=SimpleNamespace(with_kwargs=lambda **_: None),
        render_cmpl=lambda prompts, _params, **kwargs: prompts,
    )

    async def encode(prompt, _params, request_id):
        submissions.append(request_id)
        if after_cache_miss and len(submissions) == 1:
            yield SimpleNamespace(
                error=SimpleNamespace(code="multimodal_cache_miss", message="cache miss", retryable=True)
            )
        # Otherwise, finish the async stream without yielding a response.

    engine = vllm_inference.AsyncEmbedEngine.__new__(vllm_inference.AsyncEmbedEngine)
    engine.engine = SimpleNamespace(renderer=renderer, model_config=None, encode=encode)
    engine._ids = itertools.count()
    engine._loop = asyncio.new_event_loop()
    thread = threading.Thread(target=engine._loop.run_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(RuntimeError, match="returned no output") as exc_info:
            engine.embed(["empty"])
    finally:
        engine._loop.call_soon_threadsafe(engine._loop.stop)
        thread.join(timeout=5)
        engine._loop.close()
    assert len(submissions) == len(set(submissions)) == 1 + int(after_cache_miss)
    message = str(exc_info.value)
    assert "Check the vLLM engine logs" in message
    assert "report the failure with those logs" in message
    assert ("after cache-recovery retry" in message) == after_cache_miss
