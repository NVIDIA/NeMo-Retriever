# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Matched PDFium and CUDA rasterization measurements for a PDF corpus."""

from __future__ import annotations

import csv
import ctypes as ct
import ctypes.util
import hashlib
import json
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import typer

app = typer.Typer(help="Matched PDFium and CUDA PDF rasterization benchmark.")


class _Frame(ct.Structure):
    _fields_ = [("owner", ct.c_void_p), ("width", ct.c_int), ("height", ct.c_int)]


class _Stats(ct.Structure):
    _fields_ = [
        ("counters", ct.c_int * 6),
        ("commands", ct.c_int),
        ("gpu_surfaces", ct.c_int),
        ("mask_bytes", ct.c_uint64),
        ("prepare_ms", ct.c_double),
        ("replay_ms", ct.c_double),
        ("readback_ms", ct.c_double),
        ("total_ms", ct.c_double),
    ]


@dataclass
class _PageResult:
    file_name: str
    page_number: int
    pdfium_width: int
    pdfium_height: int
    cuda_width: int
    cuda_height: int
    dimensions_match: bool
    cpu_raster_attempts: int
    pdfium_render_ms: float
    cuda_host_prepare_ms: float
    cuda_replay_ms: float
    cuda_replay_call_ms: float
    cuda_completion_wait_ms: float
    cuda_render_total_ms: float
    cuda_validation_readback_ms: float
    pdfium_sha256: str
    cuda_sha256: str
    exact_pixel_match: bool
    differing_pixel_fraction: float
    mean_absolute_channel_error: float
    commands: int
    edges: int
    gpu_glyphs: int
    offscreens: int
    images: int
    shades: int
    gpu_surfaces: int
    mask_bytes: int


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _locate_manifest(dataset_dir: Path) -> Path:
    for candidate in (dataset_dir / "manifest.jsonl", dataset_dir.parent / "manifest.jsonl"):
        if candidate.is_file():
            return candidate
    raise typer.BadParameter(f"manifest.jsonl was not found in {dataset_dir} or its parent")


def _manifest_pdfs(dataset_dir: Path, manifest_path: Path) -> list[dict[str, Any]]:
    entries = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]
    if not entries:
        raise typer.BadParameter(f"The manifest is empty: {manifest_path}")
    pdfs = []
    for item in entries:
        name = Path(item["file_name"]).name
        path = dataset_dir / name
        if not path.is_file():
            raise typer.BadParameter(f"Manifest PDF is missing: {path}")
        pdfs.append(
            {
                "file_name": name,
                "path": path,
                "manifest_pages": int(item["num_pages"]),
                "manifest_sha256": item.get("source_version"),
            }
        )
    return pdfs


def _bind(lib: Any, name: str, args: tuple[Any, ...], result: Any = ct.c_int) -> Any:
    fn = getattr(lib, name)
    fn.argtypes = list(args)
    fn.restype = result
    return fn


class _CudaRuntime:
    """Small CUDA Runtime binding used only for an output buffer and completion wait."""

    def __init__(self, max_edge: int) -> None:
        library = ctypes.util.find_library("cudart") or "libcudart.so"
        self.lib = ct.CDLL(library)
        self._set_device = _bind(self.lib, "cudaSetDevice", (ct.c_int,))
        self._malloc = _bind(self.lib, "cudaMalloc", (ct.POINTER(ct.c_void_p), ct.c_size_t))
        self._free = _bind(self.lib, "cudaFree", (ct.c_void_p,))
        self._memcpy = _bind(self.lib, "cudaMemcpy", (ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int))
        self._sync = _bind(self.lib, "cudaDeviceSynchronize", ())
        self._version = _bind(self.lib, "cudaRuntimeGetVersion", (ct.POINTER(ct.c_int),))
        self._driver_version = _bind(self.lib, "cudaDriverGetVersion", (ct.POINTER(ct.c_int),))
        self._check(self._set_device(0), "cudaSetDevice")
        self.buffer = ct.c_void_p()
        self._check(self._malloc(ct.byref(self.buffer), max_edge * max_edge * 3), "cudaMalloc")

    @staticmethod
    def _check(code: int, operation: str) -> None:
        if code:
            raise RuntimeError(f"{operation} failed with CUDA Runtime error {code}")

    def synchronize(self) -> float:
        start = time.perf_counter()
        self._check(self._sync(), "cudaDeviceSynchronize")
        return _elapsed_ms(start)

    def copy_to_host(self, output: Any, size: int) -> float:
        start = time.perf_counter()
        self._check(self._memcpy(ct.c_void_p(output.ctypes.data), self.buffer, size, 2), "cudaMemcpy D2H")
        return _elapsed_ms(start)

    def versions(self) -> dict[str, int]:
        runtime, driver = ct.c_int(), ct.c_int()
        self._check(self._version(ct.byref(runtime)), "cudaRuntimeGetVersion")
        self._check(self._driver_version(ct.byref(driver)), "cudaDriverGetVersion")
        return {"runtime_version": runtime.value, "driver_version": driver.value}

    def close(self) -> None:
        if self.buffer:
            self._check(self._free(self.buffer), "cudaFree")
            self.buffer = ct.c_void_p()


class _CudaRenderer:
    def __init__(self, library_path: Path) -> None:
        self.library_path = library_path.resolve()
        self.lib = ct.CDLL(str(self.library_path))
        self.open_document = _bind(
            self.lib, "cuda_pdf_open_memory_document_v1", (ct.c_char_p, ct.c_size_t), ct.c_void_p
        )
        self.page_count = _bind(self.lib, "cuda_pdf_document_page_count_v1", (ct.c_void_p,))
        self.close_document = _bind(self.lib, "cuda_pdf_close_document_v1", (ct.c_void_p,), None)
        self.record = _bind(
            self.lib,
            "cuda_pdf_record_document_frame_bounded_v1",
            (
                ct.c_void_p,
                ct.c_int,
                ct.c_double,
                ct.c_int,
                ct.c_int,
                ct.c_size_t,
                ct.POINTER(_Frame),
                ct.POINTER(_Stats),
                ct.POINTER(ct.c_char),
                ct.c_size_t,
            ),
        )
        self.replay = _bind(
            self.lib,
            "cuda_pdf_replay_frame_device_v1",
            (
                ct.POINTER(_Frame),
                ct.c_void_p,
                ct.c_size_t,
                ct.c_void_p,
                ct.POINTER(_Stats),
                ct.POINTER(ct.c_char),
                ct.c_size_t,
            ),
        )
        self.free_frame = _bind(self.lib, "cuda_pdf_frame_free_v1", (ct.POINTER(_Frame),), None)

    def open(self, pdf_bytes: bytes) -> tuple[ct.c_void_p, float, int]:
        start = time.perf_counter()
        handle = self.open_document(pdf_bytes, len(pdf_bytes))
        open_ms = _elapsed_ms(start)
        if not handle:
            raise RuntimeError("CUDA renderer failed to open the PDF document")
        count = self.page_count(handle)
        if count < 0:
            self.close_document(handle)
            raise RuntimeError("CUDA renderer failed to read the PDF page count")
        return ct.c_void_p(handle), open_ms, int(count)

    def render(self, document: ct.c_void_p, page: int, dpi: int, max_edge: int, runtime: _CudaRuntime):
        frame, stats = _Frame(), _Stats()
        error = ct.create_string_buffer(4096)
        start = time.perf_counter()
        status = self.record(
            document,
            page,
            dpi / 72.0,
            0,
            max_edge,
            max_edge * max_edge * 3,
            ct.byref(frame),
            ct.byref(stats),
            error,
            len(error),
        )
        record_wall_ms = _elapsed_ms(start)
        try:
            if status or stats.counters[0] or not frame.owner or frame.width <= 0 or frame.height <= 0:
                detail = error.value.decode(errors="replace") or f"status {status}"
                raise RuntimeError(f"CUDA scene preparation failed: {detail}")
            replay_stats = _Stats()
            start = time.perf_counter()
            status = self.replay(
                ct.byref(frame),
                runtime.buffer,
                frame.width * frame.height * 3,
                None,
                ct.byref(replay_stats),
                error,
                len(error),
            )
            replay_call_ms = _elapsed_ms(start)
            if status or replay_stats.counters[0]:
                detail = error.value.decode(errors="replace") or f"status {status}"
                raise RuntimeError(f"CUDA replay failed: {detail}")
            completion_wait_ms = runtime.synchronize()
            return {
                "frame": frame,
                "stats": replay_stats,
                "record_wall_ms": record_wall_ms,
                "prepare_ms": float(stats.prepare_ms),
                "replay_ms": float(replay_stats.replay_ms),
                "replay_call_ms": replay_call_ms,
                "completion_wait_ms": completion_wait_ms,
                "render_total_ms": record_wall_ms + replay_call_ms + completion_wait_ms,
            }
        except BaseException:
            self.free_frame(ct.byref(frame))
            raise


def _pdfium_render(pdfium: Any, pdf_document: Any, page_index: int, dpi: int, max_edge: int):
    from nemo_retriever.common.api.util.pdf.pdfium import pdfium_pages_to_numpy

    page = pdf_document.get_page(page_index)
    try:
        start = time.perf_counter()
        images, _ = pdfium_pages_to_numpy([page], render_dpi=dpi, scale_tuple=(max_edge, max_edge))
        render_ms = _elapsed_ms(start)
        image = images[0]
        if image.ndim != 3 or image.shape[2] < 3:
            raise RuntimeError(f"Unexpected PDFium raster shape {image.shape}")
        return image[:, :, :3].copy(), render_ms
    finally:
        page.close()


def _gpu_snapshot() -> dict[str, Any]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,uuid,utilization.gpu,memory.used,memory.total", "--format=csv"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        processes = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return {"gpu_snapshot": result.stdout.strip(), "gpu_processes": processes.stdout.strip()}
    except Exception as exc:  # noqa: BLE001 - the report records unavailable hardware data.
        return {"gpu_snapshot_error": str(exc)}


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    if not rows and fields is None:
        return
    fields = fields or list(rows[0])
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _summary_for_pdf(
    name: str, pages: list[dict[str, Any]], open_info: dict[str, Any], threshold: int
) -> dict[str, Any]:
    import numpy as np

    edges = np.asarray([row["edges"] for row in pages], dtype=np.float64)
    pdfium_ms = sum(row["pdfium_render_ms"] for row in pages)
    cuda_ms = sum(row["cuda_render_total_ms"] for row in pages)
    p99 = float(np.percentile(edges, 99, method="linear"))
    winner = "cuda" if cuda_ms < pdfium_ms else "pdfium" if pdfium_ms < cuda_ms else "tie"
    route = "cuda" if p99 >= threshold else "pdfium"
    return {
        "file_name": name,
        "pages": len(pages),
        "file_bytes": open_info["file_bytes"],
        "sha256": open_info["sha256"],
        "file_read_ms": open_info["file_read_ms"],
        "pdfium_open_ms": open_info["pdfium_open_ms"],
        "cuda_open_ms": open_info["cuda_open_ms"],
        "pdfium_render_ms": pdfium_ms,
        "cuda_host_prepare_ms": sum(row["cuda_host_prepare_ms"] for row in pages),
        "cuda_replay_ms": sum(row["cuda_replay_ms"] for row in pages),
        "cuda_replay_call_ms": sum(row["cuda_replay_call_ms"] for row in pages),
        "cuda_completion_wait_ms": sum(row["cuda_completion_wait_ms"] for row in pages),
        "cuda_render_total_ms": cuda_ms,
        "pdfium_per_page_mean_ms": pdfium_ms / len(pages),
        "cuda_per_page_mean_ms": cuda_ms / len(pages),
        "cuda_speedup_over_pdfium": pdfium_ms / cuda_ms if cuda_ms else None,
        "p99_edges_per_page": p99,
        "mean_edges_per_page": float(edges.mean()),
        "max_edges_per_page": int(edges.max()),
        "mean_commands_per_page": sum(row["commands"] for row in pages) / len(pages),
        "p99_commands_per_page": float(np.percentile([row["commands"] for row in pages], 99, method="linear")),
        "mean_gpu_glyphs_per_page": sum(row["gpu_glyphs"] for row in pages) / len(pages),
        "mean_images_per_page": sum(row["images"] for row in pages) / len(pages),
        "mean_shades_per_page": sum(row["shades"] for row in pages) / len(pages),
        "mean_offscreens_per_page": sum(row["offscreens"] for row in pages) / len(pages),
        "mean_gpu_surfaces_per_page": sum(row["gpu_surfaces"] for row in pages) / len(pages),
        "dimension_mismatches": sum(not row["dimensions_match"] for row in pages),
        "cpu_raster_attempts": sum(row["cpu_raster_attempts"] for row in pages),
        "nonidentical_pages": sum(not row["exact_pixel_match"] for row in pages),
        "mean_differing_pixel_fraction": float(np.mean([row["differing_pixel_fraction"] for row in pages])),
        "winner_by_render_time": winner,
        "route_at_edge_threshold": route,
        "route_matches_winner": route == winner or winner == "tie",
        "route_regret_ms": (cuda_ms if route == "cuda" else pdfium_ms) - min(cuda_ms, pdfium_ms),
    }


def _threshold_sweep(pdf_summaries: list[dict[str, Any]], edge_threshold: int) -> list[dict[str, Any]]:
    # Include every integer point where a >= cutoff changes a PDF's route.
    candidates = {
        0,
        edge_threshold,
        max(int(row["p99_edges_per_page"]) for row in pdf_summaries) + 1,
        *(int(row["p99_edges_per_page"]) + 1 for row in pdf_summaries),
    }
    rows = []
    oracle_ms = sum(min(row["cuda_render_total_ms"], row["pdfium_render_ms"]) for row in pdf_summaries)
    for threshold in sorted(candidates):
        routed = [row for row in pdf_summaries if row["p99_edges_per_page"] >= threshold]
        tp = sum(row["winner_by_render_time"] == "cuda" for row in routed)
        fp = sum(row["winner_by_render_time"] == "pdfium" for row in routed)
        fn = sum(row["winner_by_render_time"] == "cuda" for row in pdf_summaries if row not in routed)
        tn = sum(row["winner_by_render_time"] == "pdfium" for row in pdf_summaries if row not in routed)
        routed_ms = sum(
            row["cuda_render_total_ms"] if row["p99_edges_per_page"] >= threshold else row["pdfium_render_ms"]
            for row in pdf_summaries
        )
        rows.append(
            {
                "p99_edges_cutoff": threshold,
                "selected_pdfs": len(routed),
                "routed_render_total_ms": routed_ms,
                "oracle_regret_ms": routed_ms - oracle_ms,
                "true_positive": tp,
                "false_positive": fp,
                "false_negative": fn,
                "true_negative": tn,
            }
        )
    return rows


def _write_report(
    path: Path,
    metadata: dict[str, Any],
    summaries: list[dict[str, Any]],
    page_rows: list[dict[str, Any]],
    threshold_rows: list[dict[str, Any]],
    edge_threshold: int,
) -> None:
    best = min(threshold_rows, key=lambda row: (row["routed_render_total_ms"], row["selected_pdfs"]))
    selected = [row for row in summaries if row["route_at_edge_threshold"] == "cuda"]
    tp = sum(row["winner_by_render_time"] == "cuda" for row in selected)
    fp = sum(row["winner_by_render_time"] == "pdfium" for row in selected)
    fn = sum(row["winner_by_render_time"] == "cuda" for row in summaries if row not in selected)
    tn = sum(row["winner_by_render_time"] == "pdfium" for row in summaries if row not in selected)
    correct = tp + tn
    oracle_ms = sum(min(row["cuda_render_total_ms"], row["pdfium_render_ms"]) for row in summaries)
    pdfium_ms = sum(row["pdfium_render_ms"] for row in summaries)
    cuda_ms = sum(row["cuda_render_total_ms"] for row in summaries)
    regret = sum(row["route_regret_ms"] for row in summaries)
    selected_replay_ms = sum(row["cuda_replay_ms"] for row in selected)
    total_replay_ms = sum(row["cuda_replay_ms"] for row in summaries)
    file_read_ms = sum(row["file_read_ms"] for row in summaries)
    pdfium_open_ms = sum(row["pdfium_open_ms"] for row in summaries)
    cuda_open_ms = sum(row["cuda_open_ms"] for row in summaries)
    pixels = [int(row["pdfium_width"]) * int(row["pdfium_height"]) for row in page_rows]
    total_pixels = sum(pixels)
    differing_fraction = (
        sum(float(row["differing_pixel_fraction"]) * size for row, size in zip(page_rows, pixels)) / total_pixels
    )
    mean_channel_error = (
        sum(float(row["mean_absolute_channel_error"]) * size for row, size in zip(page_rows, pixels)) / total_pixels
    )
    largest_diff = max(page_rows, key=lambda row: float(row["differing_pixel_fraction"]))
    best_cutoff = best["p99_edges_cutoff"]
    lines = [
        "# Matched KZ20 PDFium vs CUDA rasterization",
        "",
        f"Run: `{metadata['run_started_utc']}`; NRL commit: `{metadata['nrl_commit']}`.",
        f"Renderer library SHA-256: `{metadata['renderer_library_sha256']}`.",
        (
            f"Settings: {metadata['dpi_ceiling']} DPI ceiling, {metadata['max_edge']} pixel maximum edge. "
            "Inference, JPEG/Base64, HTTP, and indexing were excluded."
        ),
        (
            "File read and document open timings are reported independently. Per-PDF render totals are sums of "
            "measured page renders. CUDA completion waits are included in CUDA total render time. "
            "Validation readback is excluded."
        ),
        "",
        "## Corpus totals",
        "",
        f"- PDFs/pages: {len(summaries)} / {sum(row['pages'] for row in summaries):,}",
        (
            f"- PDFium render: {pdfium_ms / 1000:.3f} s; CUDA total render: {cuda_ms / 1000:.3f} s; "
            f"per-PDF faster-renderer oracle: {oracle_ms / 1000:.3f} s."
        ),
        (
            f"- Separate setup cost: file reads {file_read_ms / 1000:.3f} s; "
            f"PDFium document opens {pdfium_open_ms / 1000:.3f} s; "
            f"CUDA document opens {cuda_open_ms / 1000:.3f} s. These costs are excluded from renderer totals."
        ),
        (
            f"- Pixel checks: {sum(row['nonidentical_pages'] for row in summaries):,}/"
            f"{sum(row['pages'] for row in summaries):,} pages are not pixel-identical; "
            f"{sum(row['dimension_mismatches'] for row in summaries):,} dimension mismatches."
        ),
        (
            f"- CUDA recording reported {sum(row['cpu_raster_attempts'] for row in summaries):,} "
            "CPU raster fallback attempts."
        ),
        (
            f"- Across the rasters, {differing_fraction:.2%} of pixels differ in at least one RGB channel; "
            f"mean absolute channel error is {mean_channel_error:.4f}/255. Largest differing page: "
            f"{largest_diff['file_name']} page {largest_diff['page_number']} "
            f"({float(largest_diff['differing_pixel_fraction']):.2%}, "
            f"MAE {float(largest_diff['mean_absolute_channel_error']):.4f}/255)."
        ),
        "",
        f"## p99 geometry edges/page ≥ {edge_threshold:,}",
        "",
        (
            f"The rule selected {len(selected)} PDFs and chose the faster renderer for "
            f"{correct}/{len(summaries)} PDFs: "
            f"TP={tp}, FP={fp}, FN={fn}, TN={tn}. It routed {regret / 1000:.3f} s slower than per-PDF oracle "
            f"routing, for a routed total of {(oracle_ms + regret) / 1000:.3f} s."
        ),
        (
            f"Those PDFs account for {selected_replay_ms / total_replay_ms:.1%} of native CUDA replay time. "
            f"Only {tp} of the selected PDFs were faster on CUDA."
        ),
        "",
        (
            f"Lowest aggregate time in this 20-PDF sweep was {best['routed_render_total_ms'] / 1000:.3f} s at "
            f"p99 edges/page ≥ {best_cutoff:,} ({best['selected_pdfs']} PDFs selected). A cutoff of 0 routes every "
            "PDF to CUDA. This is the best aggregate KZ20 policy, but the corpus does not support a useful "
            "selective production cutoff from p99 edges alone."
        ),
        (
            f"CUDA total was {cuda_ms / 1000:.3f} s versus {pdfium_ms / 1000:.3f} s for all PDFium; "
            f"per-PDF oracle routing would take {oracle_ms / 1000:.3f} s. CUDA host preparation accounted for "
            f"{sum(row['cuda_host_prepare_ms'] for row in summaries) / cuda_ms:.1%} of measured CUDA total."
        ),
        (
            "The `commands` counter includes paths, glyphs, images, shades, and surfaces; `edges` is the "
            "geometry-specific count. Low edges do not imply a cheap CUDA scene or a PDFium win."
        ),
        "",
        "## Per-PDF results",
        "",
        (
            "| PDF | Pages | p99 edges/page | PDFium (s) | CUDA prep (s) | CUDA replay (s) | CUDA total (s) | "
            f"Faster | {edge_threshold:,} route |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['file_name']} | {row['pages']} | {row['p99_edges_per_page']:.0f} | "
            f"{row['pdfium_render_ms'] / 1000:.3f} | {row['cuda_host_prepare_ms'] / 1000:.3f} | "
            f"{row['cuda_replay_ms'] / 1000:.3f} | {row['cuda_render_total_ms'] / 1000:.3f} | "
            f"{row['winner_by_render_time']} | {row['route_at_edge_threshold']} |"
        )
    lines.extend(
        [
            "",
            (
                "Detailed page rows, threshold sweep, and environment/build metadata are in the adjacent CSV and "
                "JSON files."
            ),
            "",
        ]
    )
    path.write_text("\n".join(lines))


@app.command("run")
def run(
    dataset_dir: Path = typer.Option(
        ...,
        "--dataset-dir",
        exists=True,
        file_okay=False,
        help="Directory containing the PDFs (manifest may be in this directory or its parent).",
    ),
    output_dir: Path = typer.Option(
        ..., "--output-dir", file_okay=False, help="Directory for CSV, JSON, and Markdown results."
    ),
    renderer_library: Path = typer.Option(
        ...,
        "--renderer-library",
        exists=True,
        dir_okay=False,
        envvar="CUDA_PDF_RENDERER_LIBRARY",
        help="CUDA PDF renderer shared library used for this run.",
    ),
    dpi: int = typer.Option(200, "--dpi", min=50, max=1200, help="PDFium/CUDA DPI ceiling."),
    max_edge: int = typer.Option(1024, "--max-edge", min=1, max=1024, help="Maximum rendered page edge in pixels."),
    edge_threshold: int = typer.Option(
        100000, "--edge-threshold", min=0, help="Candidate p99 geometry-edge routing cutoff."
    ),
) -> None:
    import numpy as np
    import pypdfium2 as pdfium

    dataset_dir, output_dir, renderer_library = dataset_dir.resolve(), output_dir.resolve(), renderer_library.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = _locate_manifest(dataset_dir)
    files = _manifest_pdfs(dataset_dir, manifest_path)
    cuda_pdf_device = os.environ.setdefault("CUDA_PDF_DEVICE", "0")
    if cuda_pdf_device != "0":
        raise typer.BadParameter("Expose the selected GPU as logical device zero and set CUDA_PDF_DEVICE=0")
    gpu_preflight = _gpu_snapshot()
    cuda_runtime = _CudaRuntime(max_edge)
    renderer = _CudaRenderer(renderer_library)
    build = subprocess.run(
        ["git", "-C", str(Path(__file__).resolve().parents[5]), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    try:
        renderer_hash = _sha256(renderer_library.read_bytes())
        metadata: dict[str, Any] = {
            "run_started_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_dir": str(dataset_dir),
            "manifest_path": str(manifest_path),
            "pdf_count": len(files),
            "manifest_page_count": sum(item["manifest_pages"] for item in files),
            "dpi_ceiling": dpi,
            "max_edge": max_edge,
            "edge_threshold": edge_threshold,
            "p99_percentile_method": "linear interpolation over per-page geometry edge counts",
            "measurement_scope": "rasterization only; no model inference, JPEG/Base64, HTTP, or indexing",
            "timing_definitions": {
                "file_read_ms": "one read_bytes call per PDF; excluded from renderer totals",
                "pdfium_open_ms": "PDFium in-memory document construction and page count; excluded from render total",
                "cuda_open_ms": (
                    "CUDA native in-memory document construction and page count; excluded from render total"
                ),
                "cuda_host_prepare_ms": "native frame recording stats.prepare_ms",
                "cuda_replay_ms": "native replay stats.replay_ms",
                "cuda_render_total_ms": (
                    "measured frame-record wall + replay-call wall + cudaDeviceSynchronize wait; "
                    "validation readback excluded"
                ),
                "pdfium_render_ms": "NRL pdfium_pages_to_numpy page rasterization; page acquisition excluded",
            },
            "nrl_commit": build.stdout.strip() if build.returncode == 0 else None,
            "renderer_library": str(renderer_library),
            "renderer_library_sha256": renderer_hash,
            "renderer_build_identity": f"sha256:{renderer_hash}",
            "python": platform.python_version(),
            "pdfium_info": str(getattr(pdfium, "PDFIUM_INFO", "unavailable")),
            **cuda_runtime.versions(),
            **gpu_preflight,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cuda_pdf_device": cuda_pdf_device,
            "status": "running",
        }
        (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        page_rows: list[dict[str, Any]] = []
        pdf_summaries: list[dict[str, Any]] = []
        for file_index, item in enumerate(files, start=1):
            read_start = time.perf_counter()
            pdf_data = item["path"].read_bytes()
            file_read_ms = _elapsed_ms(read_start)
            digest = _sha256(pdf_data)
            expected_digest = item["manifest_sha256"]
            if expected_digest and digest != expected_digest:
                raise RuntimeError(
                    f"SHA-256 mismatch for {item['file_name']}: manifest={expected_digest}, actual={digest}"
                )
            cuda_doc, cuda_open_ms, cuda_count = renderer.open(pdf_data)
            cpu_open_start = time.perf_counter()
            cpu_doc = pdfium.PdfDocument(pdf_data)
            cpu_count = len(cpu_doc)
            pdfium_open_ms = _elapsed_ms(cpu_open_start)
            if cpu_count != cuda_count or cpu_count != item["manifest_pages"]:
                raise RuntimeError(
                    f"Page count mismatch for {item['file_name']}: manifest={item['manifest_pages']}, "
                    f"PDFium={cpu_count}, CUDA={cuda_count}"
                )
            open_info = {
                "file_bytes": len(pdf_data),
                "sha256": digest,
                "file_read_ms": file_read_ms,
                "pdfium_open_ms": pdfium_open_ms,
                "cuda_open_ms": cuda_open_ms,
            }
            measured_pages: list[dict[str, Any]] = []
            try:
                # Warm both renderer paths on the same page; warm-up is outside page timings.
                warm_pdf, _ = _pdfium_render(pdfium, cpu_doc, 0, dpi, max_edge)
                del warm_pdf
                warm = renderer.render(cuda_doc, 0, dpi, max_edge, cuda_runtime)
                renderer.free_frame(ct.byref(warm["frame"]))
                for page_index in range(cpu_count):
                    pdfium_image = None
                    cuda = None
                    try:
                        if page_index % 2 == 0:
                            pdfium_image, pdfium_ms = _pdfium_render(pdfium, cpu_doc, page_index, dpi, max_edge)
                            cuda = renderer.render(cuda_doc, page_index, dpi, max_edge, cuda_runtime)
                        else:
                            cuda = renderer.render(cuda_doc, page_index, dpi, max_edge, cuda_runtime)
                            pdfium_image, pdfium_ms = _pdfium_render(pdfium, cpu_doc, page_index, dpi, max_edge)
                        frame = cuda["frame"]
                        cuda_image = np.empty((frame.height, frame.width, 3), dtype=np.uint8)
                        readback_ms = cuda_runtime.copy_to_host(cuda_image, frame.width * frame.height * 3)
                        dimensions_match = pdfium_image.shape[:2] == cuda_image.shape[:2]
                        if dimensions_match:
                            delta = np.abs(pdfium_image.astype(np.int16) - cuda_image.astype(np.int16))
                            differing_pixels = np.any(delta != 0, axis=2)
                            differing_fraction = float(differing_pixels.mean())
                            mean_error = float(delta.mean())
                            exact = not bool(differing_pixels.any())
                        else:
                            differing_fraction, mean_error, exact = 1.0, float("nan"), False
                        stats = cuda["stats"]
                        page = _PageResult(
                            file_name=item["file_name"],
                            page_number=page_index + 1,
                            pdfium_width=int(pdfium_image.shape[1]),
                            pdfium_height=int(pdfium_image.shape[0]),
                            cuda_width=int(frame.width),
                            cuda_height=int(frame.height),
                            dimensions_match=dimensions_match,
                            cpu_raster_attempts=int(stats.counters[0]),
                            pdfium_render_ms=pdfium_ms,
                            cuda_host_prepare_ms=cuda["prepare_ms"],
                            cuda_replay_ms=cuda["replay_ms"],
                            cuda_replay_call_ms=cuda["replay_call_ms"],
                            cuda_completion_wait_ms=cuda["completion_wait_ms"],
                            cuda_render_total_ms=cuda["render_total_ms"],
                            cuda_validation_readback_ms=readback_ms,
                            pdfium_sha256=_sha256(pdfium_image.tobytes()),
                            cuda_sha256=_sha256(cuda_image.tobytes()),
                            exact_pixel_match=exact,
                            differing_pixel_fraction=differing_fraction,
                            mean_absolute_channel_error=mean_error,
                            commands=stats.commands,
                            edges=stats.counters[5],
                            gpu_glyphs=stats.counters[1],
                            offscreens=stats.counters[2],
                            images=stats.counters[3],
                            shades=stats.counters[4],
                            gpu_surfaces=stats.gpu_surfaces,
                            mask_bytes=stats.mask_bytes,
                        )
                        row = asdict(page)
                        page_rows.append(row)
                        measured_pages.append(row)
                        if len(page_rows) % 100 == 0:
                            _write_csv(output_dir / "pages.csv", page_rows)
                    finally:
                        if cuda is not None:
                            renderer.free_frame(ct.byref(cuda["frame"]))
                summary = _summary_for_pdf(item["file_name"], measured_pages, open_info, edge_threshold)
                pdf_summaries.append(summary)
                _write_csv(output_dir / "pages.csv", page_rows)
                _write_csv(output_dir / "pdfs.csv", pdf_summaries)
                typer.echo(
                    f"[{file_index}/{len(files)}] {item['file_name']}: {cpu_count} pages, "
                    f"PDFium {summary['pdfium_render_ms'] / 1000:.2f}s, "
                    f"CUDA {summary['cuda_render_total_ms'] / 1000:.2f}s, "
                    f"winner={summary['winner_by_render_time']}"
                )
            finally:
                cpu_doc.close()
                renderer.close_document(cuda_doc)

        threshold_rows = _threshold_sweep(pdf_summaries, edge_threshold)
        _write_csv(output_dir / "threshold-sweep.csv", threshold_rows)
        metadata["run_completed_utc"] = datetime.now(timezone.utc).isoformat()
        metadata["status"] = "complete"
        metadata["page_count"] = len(page_rows)
        metadata["dimension_mismatches"] = sum(not row["dimensions_match"] for row in page_rows)
        metadata["nonidentical_pages"] = sum(not row["exact_pixel_match"] for row in page_rows)
        metadata["cpu_raster_attempts"] = sum(row["cpu_raster_attempts"] for row in page_rows)
        (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        _write_report(output_dir / "report.md", metadata, pdf_summaries, page_rows, threshold_rows, edge_threshold)
        typer.echo(f"Results written to {output_dir}")
    except BaseException as exc:
        if "metadata" in locals():
            metadata["status"] = "failed"
            metadata["run_failed_utc"] = datetime.now(timezone.utc).isoformat()
            metadata["error"] = f"{type(exc).__name__}: {exc}"
            (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        raise
    finally:
        cuda_runtime.close()


if __name__ == "__main__":
    app()
