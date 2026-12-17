"""Integration coverage for shared media, accepted runs, and temporal split boundaries."""

import argparse
import json
from pathlib import Path

import numpy as np
import pytest
from datasets import load_from_disk
from PIL import Image

from annotations import read_csv, source_video_id, write_csv
from build_dataset import build_dataset, build_rows, split_rows
from dataset_splits import capture_groups
from video_data import FRAME_FIELDS, VIDEO_FIELDS, VideoLog, file_hash, save_frame_mask
from video_export import export_video_training
from test_build_dataset import source  # Shared still-image fixture.


@pytest.fixture
def combined(source):
    videos, frames = [], []
    log = VideoLog(source / "video_review.jsonl")
    for number in range(2):
        video = dict.fromkeys(VIDEO_FIELDS, "")
        video.update(
            {
                "Video ID": f"v{number}",
                "Tool ID": f"video-tool-{number}",
                "Tool Class": "scissors",
                "Tool Name": "iris",
                "Confidence": "1",
                "Capture Session ID": f"session-video-{number}",
                "Source SHA256": "source",
                "Extraction ID": "generation",
                "Extraction Complete": "TRUE",
                "Frame Count": "90",
                "Width": "12",
                "Height": "10",
                "FPS": "10",
                "Filepath": f"videos/{number}.mp4",
            }
        )
        videos.append(video)
        for index in range(90):
            path = source / f"frames/videos/v{number}/{index:06d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (12, 10), (index, 0, 0)).save(path)
            row = dict.fromkeys(FRAME_FIELDS, "")
            row.update(
                {
                    "Video ID": video["Video ID"],
                    "Frame ID": f"v{number}:{index}",
                    "Frame Index": str(index),
                    "Timestamp Seconds": str(index / 10),
                    "Filepath": path.relative_to(source).as_posix(),
                    "Frame SHA256": file_hash(path),
                    "Review Status": "pending",
                }
            )
            if 2 <= index <= 81 or index == 85:
                visibility = {5: "occluded", 6: "severe", 7: "absent"}.get(
                    index, "clear"
                )
                mask = np.zeros((10, 12), dtype=bool)
                if visibility not in {"absent", "occluded"}:
                    mask[2:5, 3:7] = True
                save_frame_mask(
                    source,
                    row,
                    video,
                    source / "masks/videos",
                    mask,
                    decision="accepted",
                    visibility=visibility,
                )
                log.append(
                    row["Frame ID"],
                    "accepted",
                    mask_sha256=file_hash(source / row["Mask Path"]),
                    mask_path=row["Mask Path"],
                    visibility=visibility,
                    extraction_id=video["Extraction ID"],
                    frame_sha256=row["Frame SHA256"],
                )
            frames.append(row)
    write_csv(source / "video_manifest.csv", videos, VIDEO_FIELDS)
    write_csv(source / "video_frame_manifest.csv", frames, FRAME_FIELDS)
    return source


def test_combined_export_references_assets_and_all_runs(combined):
    output = combined / "export"
    build_dataset(combined, output, validation_size=0, test_size=0)
    data = load_from_disk(output)["train"]
    videos = [row for row in data if row["video_id"]]
    assert len(data) == 168
    assert len(videos) == 162
    assert {row["frame_index"] for row in videos} == set(range(2, 82)) | {85}
    assert not list(output.rglob("*.png"))
    assert not list(output.rglob("*.npz"))
    for row in videos:
        assert (output / row["image_path"]).is_file()
        assert (output / row["mask_bundle_path"]).is_file()
        assert row["timestamp_seconds"] == row["frame_index"] / 10
        assert bool(row["tool_ids"])
        assert row["base_eligible"] == (row["frame_index"] not in {5, 6})
        if row["frame_index"] == 7:
            assert row["objects"] == []
        if row["frame_index"] == 5:
            assert row["objects"][0]["track_id"].startswith("tool-")
            assert not row["objects"][0]["mask_valid"]
    report = json.loads((output / "build_report.json").read_text())
    assert report["video_runs"]["v0:run-2"] == {
        "video_id": "v0",
        "source_video_id": source_video_id("videos/0.mp4"),
        "start_frame": 2,
        "end_frame": 81,
        "frames": 80,
    }
    assert report["skipped"]["video_not_accepted"] == 18
    assert report["video_runs"]["v0:run-85"] == {
        "video_id": "v0",
        "source_video_id": source_video_id("videos/0.mp4"),
        "start_frame": 85,
        "end_frame": 85,
        "frames": 1,
    }
    assert report["video_selection"] == "all_contiguous_accepted_runs"
    for video_id in ("v0", "v1"):
        assert {row["sequence_id"] for row in videos if row["video_id"] == video_id} == {
            f"{video_id}:run-2",
            f"{video_id}:run-85",
        }


def test_converted_clips_share_source_without_merging_sequences(combined):
    manifest = combined / "video_manifest.csv"
    videos = read_csv(manifest)
    for video, bounds in zip(videos, ("000001-000090", "000100-000189")):
        video["Filepath"] = f"videos/42/recording.frames-{bounds}.mp4"
    write_csv(manifest, videos, VIDEO_FIELDS)

    output = combined / "whole-recordings"
    result = build_dataset(
        combined, output, split_by="sample", validation_size=0.5, test_size=0
    )
    video_splits = {
        split for split, subset in result.items() if any(row["video_id"] for row in subset)
    }
    assert len(video_splits) == 1
    video_rows = [row for subset in result.values() for row in subset if row["video_id"]]
    source_id = source_video_id("videos/42/recording.mp4")
    assert {row["source_video_id"] for row in video_rows} == {source_id}
    assert {row["video_id"] for row in video_rows} == {"v0", "v1"}
    assert len({row["sequence_id"] for row in video_rows}) == 4
    assert source_id != source_video_id("videos/43/recording.mp4")

    rows, _, _ = build_rows(combined, include_videos=True)
    sizes = {"train": 0.5, "validation": 0.5}
    for mode in ("sample", "session", "tool"):
        assignments = split_rows(rows, sizes, 42, split_by=mode)
        assert len({s for r, s in zip(rows, assignments) if r["video_id"]}) == 1
    for grouping in ("sample", "session"):
        groups = capture_groups(rows, grouping)
        assert sum(any(rows[i]["video_id"] for i in group) for group in groups) == 1

    report = json.loads((output / "build_report.json").read_text())
    assert "Source Video ID" in report["split_grouping"]
    assert sum(summary["source_videos"] for summary in report["splits"].values()) == 1
    manifest = json.loads((output / "split_assignments.json").read_text())
    assert manifest["assignments"] == {
        row["image_id"]: split for split, subset in result.items() for row in subset
    }


def test_section_splits_preserve_intervals_and_report_gaps(combined):
    result = build_dataset(
        combined,
        combined / "sections",
        video_sections=2,
        min_video_frames=2,
        validation_size=0.25,
        test_size=0.25,
        split_gap=2,
    )
    seen = set()
    for split, subset in result.items():
        groups = {}
        for row in subset:
            assert row["image_id"] not in seen
            seen.add(row["image_id"])
            if row["video_id"]:
                groups.setdefault(row["sequence_id"], []).append(row["frame_index"])
        for indices in groups.values():
            assert indices == list(range(min(indices), max(indices) + 1))
            assert len(indices) >= 8
    report = json.loads((combined / "sections/build_report.json").read_text())
    assert report["section_gap_frames_excluded"] == 16
    assert len(report["video_intervals"]) == 12
    assert sum(len(subset) for subset in result.values()) == 150
    assert report["splits"]["validation"]["snippets"]["length=8,stride=1"] > 0
    assert report["splits"]["validation"]["snippets"]["length=8,stride=3"] == 0
    with pytest.raises(ValueError, match="Reduce --video-sections"):
        build_dataset(
            combined, combined / "short", video_sections=8, short_video_policy="error"
        )


@pytest.mark.parametrize("frame_id", ["v0:2", "v0:85"])
def test_changed_assets_in_any_retained_run_rejected(combined, frame_id):
    frames = read_csv(combined / "video_frame_manifest.csv")
    selected = next(row for row in frames if row["Frame ID"] == frame_id)
    (combined / selected["Filepath"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        build_rows(combined, include_videos=True)


@pytest.mark.parametrize("minimum, expected", [(1, 162), (2, 160), (80, 160), (81, 0)])
def test_min_video_frames_filters_each_run(combined, minimum, expected):
    frames = read_csv(combined / "video_frame_manifest.csv")
    if minimum > 1:
        excluded = next(row for row in frames if row["Frame ID"] == "v0:85")
        (combined / excluded["Filepath"]).write_bytes(b"short run is not exported")
    rows, _, skipped = build_rows(combined, include_videos=True, min_video_frames=minimum)
    assert sum(bool(row["video_id"]) for row in rows) == expected
    assert skipped["video_below_min_frames"] == 162 - expected


@pytest.mark.parametrize("minimum", [0, -1])
def test_invalid_minimum_frames_rejected(combined, minimum):
    with pytest.raises(ValueError, match="Minimum video frames"):
        build_dataset(combined, combined / "invalid", min_video_frames=minimum)


@pytest.mark.parametrize("minimum, expected", [(1, 158), (2, 156)])
def test_image_style_export_uses_all_runs_and_minimum(combined, minimum, expected):
    output = combined / "snapshot"
    export_video_training(
        argparse.Namespace(
            manifest=combined / "video_manifest.csv",
            frame_manifest=combined / "video_frame_manifest.csv",
            review_log=combined / "video_review.jsonl",
            output_dir=output,
            video=None,
            video_id=None,
            replace=False,
            min_video_frames=minimum,
        )
    )
    exported = read_csv(output / "image_manifest.csv")
    assert len(exported) == expected  # Two severe/occluded exclusions per video.
    assert {int(row["Frame Index"]) for row in exported} == (
        set(range(2, 82)) - {5, 6} | ({85} if minimum == 1 else set())
    )
    for row in exported:
        start = 85 if row["Frame Index"] == "85" else 2
        assert row["Sequence ID"] == f"{row['Video ID']}:run-{start}"
        assert row["Source Video ID"] == source_video_id(
            f"videos/{row['Video ID'][1:]}.mp4"
        )
    # The snapshot also remains consumable by the local builder, retaining ordering.
    rows, _, _ = build_rows(output)
    assert len(rows) == expected
    assert {row["sequence_id"] for row in rows} == {row["Sequence ID"] for row in exported}
    assert {row["source_video_id"] for row in rows} == {
        row["Source Video ID"] for row in exported
    }
    assert all(row["video_id"] and row["frame_index"] >= 2 for row in rows)


def test_short_runs_can_be_kept_in_training_with_explicit_report(combined):
    result = build_dataset(combined, combined / "short-train", video_sections=8)
    assert all(
        not row["video_id"]
        for name, split in result.items()
        if name != "train"
        for row in split
    )
    assert sum(bool(row["video_id"]) for row in result["train"]) == 162
    report = json.loads((combined / "short-train/build_report.json").read_text())
    assert all(
        interval["reason"] == "too_short_for_section_holdouts"
        for interval in report["video_intervals"]
    )


def test_review_gap_creates_independent_section_sequences(combined):
    # A newer review decision breaks a run even if the manifest still says accepted.
    VideoLog(combined / "video_review.jsonl").append("v0:42", "pending")
    result = build_dataset(
        combined,
        combined / "review-gap",
        video_sections=1,
        min_video_frames=2,
        validation_size=0.25,
        test_size=0.25,
        min_interval_frames=2,
    )
    sequences = {}
    for subset in result.values():
        for row in subset:
            if row["video_id"]:
                sequences.setdefault(row["sequence_id"], []).append(row["frame_index"])
    assert len(sequences) == 9
    for indices in sequences.values():
        assert indices == list(range(min(indices), max(indices) + 1))
    report = json.loads((combined / "review-gap/build_report.json").read_text())
    assert set(report["video_runs"]) == {"v0:run-2", "v0:run-43", "v1:run-2"}


def test_session_splits_keep_still_and_video_captures_together(combined):
    from build_dataset import split_rows

    rows, _, _ = build_rows(combined, include_videos=True)
    rows[0]["capture_session_id"] = "session-video-0"
    assigned = split_rows(
        rows,
        {"train": 0.5, "validation": 0.25, "test": 0.25},
        seed=42,
        split_by="session",
    )
    assert {
        split
        for row, split in zip(rows, assigned, strict=True)
        if row["capture_session_id"] == "session-video-0"
    } == {assigned[0]}
