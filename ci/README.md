# Hugging Face package publication

NeMo Retriever Library (NRL) uses the
[Hugging Face build workflow](../.github/workflows/huggingface-nightly.yml)
to build Python packages from NVIDIA Hugging Face repositories and publish
them on public PyPI.
It publishes optical character recognition (OCR) source from
[`nvidia/nemotron-ocr-v2`](https://huggingface.co/nvidia/nemotron-ocr-v2) as
`nemotron-ocr`, along with the page-elements and table-structure packages.
Publication uses the repository's existing `PYPI_API_TOKEN` secret in GitHub
Actions.

## Publication identity and retries

The publication planner identifies a build by its resolved Hugging Face source
commit and its NRL publishing settings.
Those settings include the selected package, nightly base version, OCR Torch
and torchvision versions, stable version when supplied, and the contents of
these files.

- `.github/workflows/huggingface-nightly.yml`.
- `ci/scripts/nightly_build_publish.py`.
- `ci/scripts/hf_publication.py`.

The wheel filename records the identity as build tag `1<sha256>`.
The planner reads published wheel tags from PyPI instead of relying on an
expiring GitHub Actions cache.
Unrelated NRL commits do not change the identity when these files and settings
remain unchanged.

Scheduled and manual runs with `upload_to=pypi` skip each wheel already
published for the same identity.
If a publication is incomplete, a later run reuses its version and builds the
missing Python or architecture wheels and source distribution.
A complete retry does not create another timestamped nightly.
Yanked artifacts also count as published, so a retry does not republish them
under a fresh version.
Runs with `upload_to=none` always build qualification artifacts, including when
the identity is already published.
A stable run with `upload_to=pypi` fails before building when its
`release_version` is already published by a different build.
Its build-tagged wheels would otherwise join the existing release.

The workflow serializes publication runs and resolves the default branch of
the OCR Hugging Face repository once for the complete OCR matrix.
Every OCR matrix leg builds that exact commit.

## Review obsolete nightlies

Generate a read-only report from the repository root with the following command.

```bash
python ci/scripts/hf_publication.py retention-report \
  --project nemotron-ocr \
  --keep 2.0.1.dev20260720042916 \
  --output ocr-retention-report.json
```

The report proposes a development release only when its version sorts below
the latest non-yanked final release.
For example, a `2.0.2.dev…` nightly is a candidate once `2.0.2` or a later final
release is published, regardless of when the nightly was uploaded.
Range specifiers such as `>=2.0.0,<3` already prefer the final release.
The report never proposes a development release that sorts above the latest
final release, such as `2.1.0.dev…` while `2.0.3` is the latest final release.
Prerelease-enabled specifiers can still resolve to such a release.
Yanked final releases do not supersede anything.

Development releases can still be pinned exactly, for example in a branch
`uv.lock`.
Pass `--keep VERSION` once for each pinned version that must stay installable,
and `--keep-newest N` to retain the newest N development releases of each base
version.
The report lists these and every other skipped development release under
`retained`, with the reason.

Each candidate includes the final release that supersedes it, its file count
and bytes, and a PyPI release management link.
The report also totals the reclaimable bytes.
The OCR workflow uploads this report as the `ocr-retention-report`
GitHub Actions artifact.
Its `--keep` list names the development versions that branch lockfiles pinned
when the workflow was last updated; it is not refreshed automatically.
The report uses public PyPI metadata and does not need the upload token.
A report failure does not block publication.

Review the candidate releases and search branch lockfiles for exact pins before
deleting them.
The report does not delete releases or modify PyPI.
A project owner must use the PyPI release management pages and complete the
browser authentication and password confirmation required for deletion.
The upload API token cannot perform these deletions.
Yanking a release does not free storage.
Refer to [PyPI storage limits](https://docs.pypi.org/project-management/storage-limits/)
for the deletion process and its effect on pinned installations.
