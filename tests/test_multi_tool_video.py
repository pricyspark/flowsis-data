"""Exercise multi-tool video intake, headless review, propagation and export."""

import json
from pathlib import Path

import numpy as np
import pytest

import video_annotation
from annotations import IMAGE_OBJECT_FIELDS, read_csv, write_csv
from build_dataset import build_rows
from dataset_video import build_video_rows
from dataset_merge import Conflict, validate_references
from masks import load_mask_bundle, save_mask_bundle
from multi_video_review import MultiToolVideoReviewer
from test_video_annotation import Tracker, mask, parse, write_video
from video_data import prepare_videos, video_tools
from video_export import export_video_training


@pytest.fixture
def prepared_multi(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_video(Path("videos/multi/setup/example.mp4"))
    write_csv(
        "image_object_manifest.csv",
        [
            {
                "Image ID": f"image-{tool_id}",
                "Instance ID": f"tool-{tool_id}",
                "Tool ID": tool_id,
                "Tool Class": "scissors",
                "Tool Name": name,
                "Confidence": "0.9",
            }
            for tool_id, name in (("12", "iris"), ("13", "metzenbaum"))
        ],
        IMAGE_OBJECT_FIELDS,
    )
    prepare_videos(parse(monkeypatch, "prepare-videos", "--video-dir", "videos/multi/setup", "--tool-ids", "12", "13"))
    video = read_csv("video_manifest.csv")[0]
    frames = read_csv("video_frame_manifest.csv")
    assert len(frames) == 4
    assert len(list(Path("frames/videos").rglob("*.png"))) == 4
    prepare_videos(parse(monkeypatch, "prepare-videos"))
    assert read_csv("video_frame_manifest.csv") == frames
    return video, frames


def test_file_review_propagates_each_tool_and_exports(prepared_multi, tmp_path, monkeypatch):
    video, _ = prepared_multi
    monkeypatch.setattr(video_annotation, "Sam3VideoBackend", lambda *args: Tracker())
    monkeypatch.setattr(video_annotation, "show_frame", lambda *args: pytest.fail("Unexpected GUI"))
    commands = iter([
        "region 7 4 15 12", "p", "g 0", "whole",
        "prop forward 3", "preview 0 3", "accept 0 3",
        "tool 13", "region 16 12 24 20", "p", "g 0", "whole",
        "prop forward 2", "preview 0 2", "accept 0 2", "jump 3", "absent", "q",
    ])
    monkeypatch.setattr("builtins.input", lambda _: next(commands))
    video_annotation.annotate_videos(parse(
        monkeypatch, "videos", "--video", "1", "--multi-tool", "--preview-size", "64", "--no-refine-crop",
    ))
    frames = read_csv("video_frame_manifest.csv")
    assert all(row["Review Status"] == "accepted" for row in frames)
    for row in frames[:3]:
        bundle = load_mask_bundle(row["Mask Path"])
        assert bundle.identities == ("tool-12", "tool-13")
        np.testing.assert_array_equal(bundle.masks[0], mask())
        assert bundle.masks[1].sum() == 64
    assert load_mask_bundle(frames[3]["Mask Path"]).identities == ("tool-12",)
    directory = Path("mask-review/videos/1")
    assert (directory / "overview.png").exists()
    assert (directory / "tool-1.png").exists()
    assert "Tool 13" in (directory / "status.txt").read_text()
    snapshots = list(Path("mask-review/videos/snapshots").rglob("manifest.json"))
    assert len(snapshots) == 2
    for path in snapshots:
        snapshot = json.loads(path.read_text())
        assert snapshot["video_id"] == video["Video ID"]
        assert all(len(row["tools"]) == 2 for row in snapshot["frames"])
        assert list(path.parent.glob("overview-*.png"))
    video_annotation.verify_videos(parse(monkeypatch, "verify-videos"))
    rows, _ = build_video_rows(tmp_path)
    assert [len(row["objects"]) for row in rows] == [2, 2, 2, 1]
    assert all(row["tool_ids"] == ["12", "13"] for row in rows)
    export_video_training(parse(monkeypatch, "export-video-training"))
    rows, _, _ = build_rows(tmp_path / "video_training")
    assert [len(row["objects"]) for row in rows] == [2, 2, 2, 1]


def test_overlap_and_undo_preserve_other_track(prepared_multi, monkeypatch):
    video, frames = prepared_multi
    args = parse(monkeypatch, "videos", "--preview-size", "64")
    first, second = video_tools(video)
    reviewer = MultiToolVideoReviewer(args, video, frames, Tracker(), 1, first)
    reviewer.save(0, mask(), "accepted", visibility="clear", anchor=True)
    reviewer = MultiToolVideoReviewer(args, video, frames, Tracker(), 1, second)
    with pytest.raises(ValueError, match="overlaps accepted Tool 12"):
        reviewer.save(0, mask(), "accepted", visibility="clear")
    assert frames[0]["Review Status"] == "pending"
    other = np.roll(mask(), 13, axis=1)
    reviewer.save(0, other, "accepted", visibility="clear", anchor=True)
    combined = frames[0]["Mask Path"]
    before = load_mask_bundle(combined)
    replies = iter(["jump 0", "reopen 0 0", "undo", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(replies))
    assert not reviewer.run()
    assert frames[0]["Review Status"] == "accepted"
    np.testing.assert_array_equal(load_mask_bundle(combined).masks, before.masks)
    video_annotation.verify_videos(parse(monkeypatch, "verify-videos"))


def test_batch_resume_and_reextract_multitool(prepared_multi, tmp_path, monkeypatch):
    import batch_propagate_videos

    video, frames = prepared_multi
    args = parse(monkeypatch, "videos", "--preview-size", "64")
    first, second = video_tools(video)
    second_mask = np.roll(mask(), 13, axis=1)
    for tool, pixels in ((first, mask()), (second, second_mask)):
        reviewer = MultiToolVideoReviewer(args, video, frames, Tracker(), 1, tool)
        reviewer.save(0, pixels, "accepted", visibility="clear", anchor=True)
    monkeypatch.setattr(batch_propagate_videos, "Sam3VideoBackend", lambda *args: Tracker())
    report = batch_propagate_videos.run_batch(
        parse(monkeypatch, "videos", "--video", "1", "--multi-tool", "--auto-preview", "--preview-size", "64"),
        write_report=False,
    )
    assert [result["tool_id"] for result in report] == ["12", "13"]
    assert all(result["status"] == "processed" for result in report)
    frames = read_csv("video_frame_manifest.csv")
    assert [row["Review Status"] for row in frames] == ["accepted", "pending", "pending", "pending"]
    assert all(len(json.loads(row["Tool Annotations"])) == 2 for row in frames)
    for track in video_tools(video):
        reviewer = MultiToolVideoReviewer(args, video, frames, Tracker(), 1, track)
        assert all(reviewer.mask(index).any() for index in range(4))
    video_annotation.verify_videos(parse(monkeypatch, "verify-videos"))
    # Dataset synchronization must retain every referenced track mask and anchor.
    contents = {
        name: Path(name).read_bytes()
        for name in ("video_manifest.csv", "video_frame_manifest.csv")
    }
    contents[video["Filepath"]] = b"video"
    contents.update({
        path.as_posix(): b"mask" for path in Path("masks/videos").rglob("*.npz")
    })
    validate_references(contents, contents.__getitem__)
    track_anchor = json.loads(frames[0]["Tool Annotations"])["12"]["Anchor Path"]
    del contents[track_anchor]
    with pytest.raises(Conflict, match="missing Anchor Path"):
        validate_references(contents, contents.__getitem__)

    # Combined bundles must agree with the independently reviewed track masks.
    save_mask_bundle(frames[0]["Mask Path"], mask()[None], ["tool-12"])
    with pytest.raises(ValueError, match="Combined frame bundle"):
        video_annotation.verify_videos(parse(monkeypatch, "verify-videos"))
    with pytest.raises(ValueError, match="Combined frame bundle"):
        build_video_rows(tmp_path)

    prepare_videos(parse(monkeypatch, "prepare-videos", "--video", "1", "--reextract"))
    frames = read_csv("video_frame_manifest.csv")
    assert all(row["Review Status"] == "pending" and not row["Tool Annotations"] for row in frames)
    assert not list(Path("masks/videos").rglob("*.npz"))
