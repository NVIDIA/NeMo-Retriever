# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Packaging regressions for the validated local CUDA inference stack."""

import tomllib
from importlib.metadata import PackageNotFoundError, requires
from pathlib import Path

import pytest
from packaging.markers import Marker
from packaging.requirements import Requirement

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_local_runtime_requirements_and_uv_overrides_agree() -> None:
    """Keep pip and uv installations on the same vLLM and Transformers stack."""
    project = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())
    local = {
        requirement.name: requirement
        for requirement in map(Requirement, project["project"]["optional-dependencies"]["local"])
    }
    overrides = {
        requirement.name: requirement
        for requirement in map(Requirement, project["tool"]["uv"]["override-dependencies"])
    }
    assert local["vllm"].specifier == overrides["vllm"].specifier
    assert local["vllm"].marker == overrides["vllm"].marker
    assert "nvidia-cutlass-dsl" not in overrides
    assert local["vllm"].specifier.contains("0.34.0")
    assert not local["transformers"].specifier.contains("5.20.0")
    assert not overrides["transformers"].specifier.contains("5.20.0")
    assert local["transformers"].specifier.contains("5.19.0")
    assert not local["transformers"].specifier.contains("5.17.0")
    assert not overrides["transformers"].specifier.contains("5.17.0")
    assert local["transformers"].specifier == overrides["transformers"].specifier
    assert not local["transformers"].specifier.contains("6.0.0")


def test_flashinfer_does_not_install_mismatched_cubin_wheel() -> None:
    """An old cubin wheel makes FlashInfer fail during import, before inference."""
    project = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())
    local = {
        requirement.name: requirement
        for requirement in map(Requirement, project["project"]["optional-dependencies"]["local"])
    }
    assert local["flashinfer-python"].specifier.contains("0.7.3")
    assert "flashinfer-cubin" not in local
    lock = tomllib.loads((PROJECT_ROOT / "uv.lock").read_text())
    assert "flashinfer-cubin" not in {package["name"] for package in lock["package"]}


def test_lock_uses_quack_compatible_with_vllm_required_cutlass() -> None:
    """Upgrade Quack instead of overriding vLLM's exact CUTLASS requirement."""
    lock = tomllib.loads((PROJECT_ROOT / "uv.lock").read_text())
    cutlass = [package for package in lock["package"] if package["name"] == "nvidia-cutlass-dsl"]
    quack = [package for package in lock["package"] if package["name"] == "quack-kernels"]
    assert cutlass and all(package["version"] == "4.8.0" for package in cutlass)
    assert quack and all(package["version"] == "0.6.5" for package in quack)


def test_locked_cuda_stack_satisfies_vendor_requirements() -> None:
    """Check vendor native dependencies against the platform's runtime overrides."""
    project = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())
    lock = tomllib.loads((PROJECT_ROOT / "uv.lock").read_text())
    overrides = {
        requirement.name: requirement
        for requirement in map(Requirement, project["tool"]["uv"]["override-dependencies"])
        if not requirement.marker or requirement.marker.evaluate()
    }
    torch_packages = {"torch", "torchvision", "torchaudio"}
    runtime_names = torch_packages | {"nvidia-cutlass-dsl", "quack-kernels", "flashinfer-python"}
    for vendor in ("vllm", "quack-kernels", "nemotron-ocr"):
        try:
            vendor_requirements = requires(vendor) or []
        except PackageNotFoundError:
            pytest.skip(f"{vendor} metadata is only available in the local inference environment")
        for requirement_text in vendor_requirements:
            requirement = Requirement(requirement_text)
            if requirement.name not in runtime_names or (requirement.marker and not requirement.marker.evaluate()):
                continue
            if vendor in {"nemotron-ocr", "vllm"} and requirement.name in torch_packages:
                requirement = overrides[requirement.name]
            locked_versions = [
                package["version"]
                for package in lock["package"]
                if package["name"] == requirement.name
                and (
                    not package.get("resolution-markers")
                    or any(Marker(marker).evaluate() for marker in package["resolution-markers"])
                )
            ]
            assert locked_versions, requirement.name
            assert all(
                requirement.specifier.contains(version) for version in locked_versions
            ), f"Locked {requirement.name}={locked_versions} conflicts with {vendor}'s {requirement}"


@pytest.mark.parametrize(
    ("arch", "expected_versions"),
    [
        ("x86_64", {"torch": "2.15.0+cu134", "torchvision": "0.30.0.dev20261007+cu134", "torchaudio": "2.11.1+cu134"}),
        ("aarch64", {"torch": "2.14.0+cu130", "torchvision": "0.29.0+cu130", "torchaudio": "2.11.0"}),
    ],
)
def test_lock_keeps_platform_specific_cuda_wheels(arch: str, expected_versions: dict[str, str]) -> None:
    lock = tomllib.loads((PROJECT_ROOT / "uv.lock").read_text())
    platform = {"sys_platform": "linux", "platform_machine": arch}
    for name, version in expected_versions.items():
        assert [
            package["version"]
            for package in lock["package"]
            if package["name"] == name
            and any(Marker(marker).evaluate(platform) for marker in package["resolution-markers"])
        ] == [version], name


def test_lock_keeps_macos_torch_wheels() -> None:
    lock = tomllib.loads((PROJECT_ROOT / "uv.lock").read_text())
    for name, prefix in (("torch", "2.14."), ("torchvision", "0.29.")):
        assert any(
            package["name"] == name
            and package["version"].startswith(prefix)
            and any(
                Marker(marker).evaluate({"sys_platform": "darwin", "platform_machine": "arm64"})
                for marker in package.get("resolution-markers", [])
            )
            and any("macosx" in wheel["url"] for wheel in package["wheels"])
            for package in lock["package"]
        ), name


def test_lock_uses_portable_artifact_sources() -> None:
    """A published OCR release must replace local qualification wheel paths."""
    lock = tomllib.loads((PROJECT_ROOT / "uv.lock").read_text())
    for package in lock["package"]:
        source = package["source"]
        if "registry" in source:
            assert source["registry"].startswith("https://"), package["name"]
        for artifact in package.get("wheels", []):
            assert "path" not in artifact, package["name"]
