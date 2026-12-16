# Benchmarking with the Retriever CLI

NVIDIA runs end-to-end Retriever benchmarks with an internal benchmarking
harness. To evaluate retrieval on your own setup, use the example notebooks in
[`examples/`](../../../examples/), such as
[ViDoRe v3 HR ingestion and retrieval evaluation](../../../examples/vidore_v3_hr.ipynb)
and [RAG evaluation with RAGAS](../../../examples/nrl_ragas.ipynb).
The product CLI retains internal stage micro-benchmarks for focused development
measurements. For product workflows on your own inputs, use
`retriever ingest` and `retriever query`.

## Stage Micro-Benchmarks

`retriever benchmark` measures individual actors rather than an end-to-end
Retriever result. It remains callable for development compatibility but is
hidden from root help.

```bash
retriever benchmark --help
retriever benchmark split --help
retriever benchmark extract --help
retriever benchmark audio-extract --help
retriever benchmark page-elements --help
retriever benchmark ocr --help
retriever benchmark all --help
retriever benchmark pdf-rasterization --help
```

The following example extracts from a directory of PDF files that you supply.

```bash
retriever benchmark extract /path/to/your/pdfs \
  --pdf-extract-batch-size 8 \
  --pdf-extract-actors 4
```

Stage commands report rows per second, or chunk rows per second for audio. They
do not produce end-to-end benchmark results and should not be used as retrieval
quality evidence.

### Matched PDFium and CUDA rasterization

For renderer development, `pdf-rasterization run` measures the NRL PDFium page
conversion path and a CUDA PDF renderer library against the same in-memory PDF
bytes. It reports file read and document open costs separately from per-page
rasterization. The benchmark also checks page dimensions and RGB pixels, and
records CUDA geometry-edge counts for offline routing analysis. It does not run
model inference, encode JPEG or Base64, send HTTP requests, or index documents.

```bash
retriever benchmark pdf-rasterization run \
  --dataset-dir /path/to/pdfs \
  --renderer-library /path/to/libcuda_pdf_renderer.so \
  --output-dir /path/to/results \
  --dpi 200 \
  --max-edge 1024
```

The PDF directory may contain `manifest.jsonl`, or the manifest may be in its
parent directory. Results include `pages.csv`, `pdfs.csv`, `threshold-sweep.csv`,
`metadata.json`, and `report.md`. The per-PDF threshold sweep is exploratory
evidence for the measured corpus and should not by itself enable production
renderer routing.
