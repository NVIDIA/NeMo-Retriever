# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import sys
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "ci/scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


publisher = load_script("hf_publication")
IDENTITY = "a" * 64


def file(version="2.0.2.dev1", python="cp312", arch="x86_64", identity=IDENTITY, **overrides):
    return {
        "filename": f"nemotron_ocr-{version}-1{identity}-{python}-{python}-manylinux_2_34_{arch}.whl",
        "size": 100,
        "upload_time_iso_8601": "2026-07-01T00:00:00Z",
        "yanked": False,
        **overrides,
    }


def plan(data, **overrides):
    return publisher.publication_plan(
        data,
        **{
            "identity": IDENTITY,
            "base_version": "2.0.2",
            "suffix": "999",
            "python_tag": "cp312",
            "arch": "x86_64",
            "require_sdist": False,
            **overrides,
        },
    )


def test_partial_publication_reuses_version_across_matrix_retries():
    data = {"releases": {"2.0.2.dev1": [file()]}}
    assert plan(data)["should_build"] == "false"
    missing = plan(data, python_tag="cp313", arch="aarch64")
    assert missing["should_build"] == "true"
    assert missing["version"] == "2.0.2.dev1"
    assert missing["nightly_suffix"] == "1"
    assert plan(data, force_build=True)["should_build"] == "true"


@pytest.mark.parametrize("python_tag", ["cp311", "cp312", "cp313"])
@pytest.mark.parametrize("arch", ["x86_64", "aarch64"])
def test_complete_ocr_publication_skips_every_matrix_leg(python_tag, arch):
    files = [
        file(python=python, arch=platform)
        for python in ("cp311", "cp312", "cp313")
        for platform in ("x86_64", "aarch64")
    ]
    files.append(file(filename="nemotron_ocr-2.0.2.dev1.tar.gz"))
    assert (
        plan(
            {"releases": {"2.0.2.dev1": files}},
            python_tag=python_tag,
            arch=arch,
            require_sdist=python_tag == "cp312" and arch == "x86_64",
        )["should_build"]
        == "false"
    )


def test_pure_python_publication_also_skips_duplicates():
    files = [
        file(filename=f"example-2.0.2.dev1-1{IDENTITY}-py3-none-any.whl"),
        file(filename="example-2.0.2.dev1.tar.gz"),
    ]
    assert (
        plan({"releases": {"2.0.2.dev1": files}}, python_tag="py3", arch="any", require_sdist=True)["should_build"]
        == "false"
    )


def test_sdist_missing_is_rebuilt_only_by_its_responsible_leg():
    data = {"releases": {"2.0.2.dev1": [file()]}}
    assert plan(data, require_sdist=True)["should_build"] == "true"
    data["releases"]["2.0.2.dev1"].append(file(filename="nemotron_ocr-2.0.2.dev1.tar.gz"))
    assert plan(data, require_sdist=True)["should_build"] == "false"


def test_identity_and_version_train_both_must_match():
    data = {"releases": {"2.0.2.dev1": [file(identity="b" * 64)], "2.1.0.dev1": [file("2.1.0.dev1")]}}
    assert plan(data)["version"] == "2.0.2.dev999"
    assert plan(data)["should_build"] == "true"


def test_yanked_identity_is_not_republished_under_a_fresh_version():
    result = plan({"releases": {"2.0.2.dev1": [file(yanked=True)]}})
    assert result["should_build"] == "false"
    assert result["version"] == "2.0.2.dev1"


def test_stable_promotion_is_not_suppressed_by_matching_nightly():
    data = {"releases": {"2.0.2.dev1": [file()]}}
    assert plan(data, release_version="2.0.3")["version"] == "2.0.3"
    assert plan(data, release_version="2.0.3")["should_build"] == "true"


def test_stable_release_is_not_appended_to_an_existing_release_from_another_build():
    data = {"releases": {"2.0.3": [file("2.0.3", identity="b" * 64)]}}
    with pytest.raises(ValueError, match="already published by a different build"):
        plan(data, release_version="2.0.3")
    assert plan(data, release_version="2.0.3", force_build=True)["should_build"] == "true"
    data["releases"]["2.0.3"].append(file("2.0.3"))
    assert plan(data, release_version="2.0.3", python_tag="cp313")["version"] == "2.0.3"


def test_legacy_wheels_without_identity_do_not_prove_a_match():
    data = {"releases": {"2.0.2.dev1": [file(filename="nemotron_ocr-2.0.2.dev1-cp312-cp312-linux_x86_64.whl")]}}
    assert plan(data)["should_build"] == "true"


def test_identity_tracks_source_and_publishing_files_but_not_unrelated_commits(tmp_path):
    for name in publisher.SETTINGS_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)

    def identity(revision="a" * 40, settings=None):
        return publisher.build_identity(
            "https://huggingface.co/nvidia/example", revision, settings or {"profile": "211"}, tmp_path
        )

    original = identity()
    (tmp_path / "unrelated.py").write_text("different unrelated source commit")
    assert identity() == original
    assert identity(revision="b" * 40) != original
    assert identity(settings={"profile": "213"}) != original
    for name in publisher.SETTINGS_FILES:
        path = tmp_path / name
        path.write_text(path.read_text() + " changed")
        assert identity() != original
        path.write_text(name)


def released(version, uploaded, **overrides):
    return file(version, upload_time_iso_8601=f"{uploaded}T03:20:00Z", **overrides)


# A subset of the nemotron-ocr release history on PyPI as of 2026-12-03.
OCR_RELEASES = {
    "2.0.0": [released("2.0.0", "2026-05-21")],
    "2.0.1.dev20260720042916": [released("2.0.1.dev20260720042916", "2026-07-20")],
    "2.0.2": [released("2.0.2", "2026-07-20")],
    "2.0.2.dev20260721042350": [released("2.0.2.dev20260721042350", "2026-07-21")],
    "2.0.2.dev20260821033438": [released("2.0.2.dev20260821033438", "2026-08-21")],
    "2.1.0.dev20261105201031": [released("2.1.0.dev20261105201031", "2026-11-05")],
    "2.0.2.dev20261106032140": [released("2.0.2.dev20261106032140", "2026-11-06")],
    "2.0.3": [released("2.0.3", "2026-11-10")],
    "2.0.2.dev20261111032215": [released("2.0.2.dev20261111032215", "2026-11-11")],
    "2.0.2.dev20261202033005": [released("2.0.2.dev20261202033005", "2026-12-02")],
}


def candidates(releases=OCR_RELEASES, **options):
    return [
        row["version"]
        for row in publisher.retention_report({"releases": releases}, "nemotron-ocr", **options)["candidates"]
    ]


def test_retention_keeps_dev_release_above_latest_stable():
    report = publisher.retention_report({"releases": OCR_RELEASES}, "nemotron-ocr")
    assert report["stable_version"] == "2.0.3"
    # release/26.08.1 allows prereleases (>=2.0.1.dev0,...,<3), so an unlocked install resolves to this.
    assert "2.1.0.dev20261105201031" not in candidates()
    assert {"version": "2.1.0.dev20261105201031", "reason": "not superseded by a non-yanked final release"} in report[
        "retained"
    ]


def test_retention_protects_explicitly_kept_lockfile_pins():
    # Pinned by nemo_retriever/uv.lock on release/26.08.1 and other branches.
    pinned = "2.0.1.dev20260720042916"
    assert pinned in candidates()
    assert pinned not in candidates(keep=(pinned,))
    report = publisher.retention_report({"releases": OCR_RELEASES}, "nemotron-ocr", keep=(pinned,))
    assert {"version": pinned, "reason": "--keep"} in report["retained"]


def test_retention_includes_superseded_nightlies_uploaded_after_the_latest_stable():
    assert candidates() == [
        "2.0.1.dev20260720042916",
        "2.0.2.dev20260721042350",
        "2.0.2.dev20260821033438",
        "2.0.2.dev20261106032140",
        "2.0.2.dev20261111032215",
        "2.0.2.dev20261202033005",
    ]
    rows = publisher.retention_report({"releases": OCR_RELEASES}, "nemotron-ocr")["candidates"]
    assert {row["version"]: row["superseded_by"] for row in rows}["2.0.2.dev20261202033005"] == "2.0.2"
    assert {row["version"]: row["superseded_by"] for row in rows}["2.0.1.dev20260720042916"] == "2.0.2"


def test_retention_ignores_yanked_and_prerelease_finals():
    releases = {
        **OCR_RELEASES,
        "2.1.0": [released("2.1.0", "2026-11-20", yanked=True)],
        "2.2.0rc1": [released("2.2.0rc1", "2026-11-21")],
    }
    report = publisher.retention_report({"releases": releases}, "nemotron-ocr")
    assert report["stable_version"] == "2.0.3"
    assert "2.1.0.dev20261105201031" not in candidates(releases)


def test_retention_keep_newest_protects_each_dev_train():
    assert candidates(keep_newest=1) == [
        "2.0.2.dev20260721042350",
        "2.0.2.dev20260821033438",
        "2.0.2.dev20261106032140",
        "2.0.2.dev20261111032215",
    ]
    assert candidates(keep_newest=1, keep=("2.0.2.dev20260721042350",)) == [
        "2.0.2.dev20260821033438",
        "2.0.2.dev20261106032140",
        "2.0.2.dev20261111032215",
    ]


def test_retention_report_accounts_for_every_byte():
    report = publisher.retention_report({"releases": OCR_RELEASES}, "nemotron-ocr")
    assert report["total_bytes"] == 100 * len(OCR_RELEASES)
    assert report["reclaimable_bytes"] == 600
    assert report["remaining_bytes"] == report["total_bytes"] - 600


def test_retention_cli_rejects_invalid_protection(monkeypatch, capsys):
    for argv in (["--keep", "not a version"], ["--keep-newest", "-1"]):
        monkeypatch.setattr(sys, "argv", ["hf_publication.py", "retention-report", *argv])
        with pytest.raises(SystemExit) as exit_info:
            publisher.main()
        assert exit_info.value.code == 2


def test_retention_without_a_stable_release_proposes_no_deletions():
    assert publisher.retention_report({"releases": {"2.0.2.dev1": [file()]}}, "example")["candidates"] == []


@pytest.mark.parametrize("status", [401, 429, 500])
def test_pypi_errors_fail_closed(monkeypatch, status):
    def fail(*args, **kwargs):
        raise urllib.error.HTTPError("https://pypi.org", status, "test", {}, None)

    monkeypatch.setattr(publisher.urllib.request, "urlopen", fail)
    with pytest.raises(urllib.error.HTTPError):
        publisher.project_data("example")


def test_real_wheel_build_tag_preserves_contents_and_record(tmp_path, monkeypatch):
    from wheel.wheelfile import WheelFile

    builder = load_script("nightly_build_publish")
    wheel = tmp_path / "example-1.0.0-py3-none-any.whl"
    with WheelFile(wheel, "w") as archive:
        archive.writestr("example/__init__.py", "DATA = 42\n")
        archive.writestr("example-1.0.0.dist-info/METADATA", "Metadata-Version: 2.1\nName: example\nVersion: 1.0.0\n")
        archive.writestr("example-1.0.0.dist-info/WHEEL", "Wheel-Version: 1.0\nTag: py3-none-any\n")
    monkeypatch.setattr(builder, "_ensure_venv", lambda *args, **kwargs: Path(sys.executable))
    monkeypatch.setattr(builder, "_pip_install", lambda *args, **kwargs: None)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    builder._tag_publication_identity(tmp_path, IDENTITY)
    tagged = next(tmp_path.glob("*.whl"))
    assert publisher.wheel_matches({"filename": tagged.name}, IDENTITY, "py3", "any")
    with WheelFile(tagged) as archive:
        for name in archive.namelist():
            archive.read(name)  # WheelFile verifies RECORD hashes during reads.
        assert archive.read("example/__init__.py") == b"DATA = 42\n"
        assert f"Build: 1{IDENTITY}" in archive.read("example-1.0.0.dist-info/WHEEL").decode()
    assert not wheel.exists()
