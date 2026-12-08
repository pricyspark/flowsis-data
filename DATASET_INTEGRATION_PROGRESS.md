# Dataset integration progress

Agreed behavior:
- One combined frame-level dataset references existing PNG/JPG and NPZ assets.
- Base and temporal views share static split assignments and class ordering.
- Video input is the earliest contiguous run accepted in both manifest and review log.
- Sampling is dynamic: configurable still/video mixture; capture/video group balancing.
- Whole-tool grouping remains the default; optional contiguous section splits include gaps.
- Temporal loading uses saved frames, preserves timestamps, and respects interval boundaries.

Implemented in flowsis-data:
- `dataset_schema.py`: shared frame/object schema and label vocabulary.
- `dataset_video.py`: accepted-run ingestion, section intervals/gaps, snippet counts.
- `build_dataset.py`: combined export, grouping modes, source asset references, reports.
- `video_data.py` / `video_export.py`: shared first-accepted-run selection and validation.
- Short runs in section mode default to training-only, with a strict error option.
- README documents build and training commands. Production data and exports untouched.

Implemented in ../flowsis:
- Portable mask-bundle paths; base and temporal dataset views.
- Base/detector command-line workflows filter base-eligible rows.
- Dynamic source/group sampling, configurable video fraction and epoch draw count.
- Temporal PNG loading, preserved timestamps, interval-safe cached snippet sampling.
- Deterministic validation schedule with overall and per-video losses.
- Legacy still-image and MP4 dataset loading retained.
- docs/shared_dataset.md documents the interface.

Validation:
- Full flowsis-data suite: 429 passed before final refinements/new edge cases.
- Full flowsis suite: 115 passed; affected model tests rerun: 32 passed.
- Latest affected data builder tests: 44 passed. Final video integration rerun: 123 passed.
- Real-data export succeeded at /tmp/flowsis-dataset-smoke-Yf9KB8/combined:
  938 accepted stills + 2,363 video frames; 28 classes; 1.8 MB metadata, no copied media.
- Base and temporal loaders successfully loaded actual batches from this export.
  Measured base video sampling probability: 0.5.
- Default physical-tool grouping puts all current video frames in train; no temporal
  validation clips. Section partition smoke test (3 sections, gap 8) produced
  167 validation windows at length 8/stride 1 and loaded a validation clip.
  Five short runs remained training-only, explicitly reported.
- Smoke logs and loader_smoke.json are alongside the temporary export.
- Diff whitespace checks passed in both repos. No full model training run.
- Final builder/report checks: 44 passed. Implementation complete.
- Real-data PNG loading exposed a read-only array warning; fixed by creating writable
  RGB arrays before tensor conversion. Final temporal checks: 16 passed; real-data
  smoke rerun passed without warnings. No outstanding implementation work.

Existing uncommitted annotation changes predate this work and are preserved.
