import csv
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import annotate
from annotations import IMAGE_OBJECT_FIELDS, read_csv, stable_media_id, write_csv
from masks import load_mask_bundle


def test_reopen_rejected_images_preserves_history_and_draft(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_csv(
        "image_manifest.csv",
        [
            {"Image ID": "image-a", "Filepath": "images/a.jpg"},
            {"Image ID": "image-b", "Filepath": "images/b.jpg"},
        ],
        ["Image ID", "Filepath"],
    )
    log = annotate.ReviewLog(Path("image_review.jsonl"))
    log.append("image-a", "rejected")
    log.append("image-b", "rejected")
    history = log.path.read_bytes()
    draft = annotate.state_path(log.path, "image-a")
    draft.parent.mkdir()
    draft.write_bytes(b"saved draft")
    manifest = Path("image_manifest.csv").read_bytes()
    monkeypatch.setattr(
        sys, "argv",
        ["annotate.py", "reopen-images", "image-a", "images/a.jpg", "images/b.jpg",
         "--data-dir", "."],
    )
    annotate.main()
    restored = annotate.ReviewLog(log.path)
    assert not restored.completed("image-a")
    assert not restored.completed("image-b")
    assert restored.decisions["image-a"] == {
        "key": "image-a", "decision": "pending", "action": "reopen",
        "previous_decision": "rejected",
    }
    assert log.path.read_bytes().startswith(history)
    assert len(log.path.read_text().splitlines()) == 4
    assert draft.read_bytes() == b"saved draft"
    assert Path("image_manifest.csv").read_bytes() == manifest


@pytest.mark.parametrize("target", ["unknown", "accepted"])
def test_reopen_validates_all_targets_before_writing(tmp_path, monkeypatch, target):
    monkeypatch.chdir(tmp_path)
    write_csv(
        "image_manifest.csv",
        [{"Image ID": key, "Filepath": f"images/{key}.jpg"}
         for key in ("rejected", "accepted")],
        ["Image ID", "Filepath"],
    )
    log = annotate.ReviewLog(Path("image_review.jsonl"))
    log.append("rejected", "rejected")
    log.append("accepted", "accepted")
    before = log.path.read_bytes()
    args = annotate.parse_args(
        ["reopen-images", "rejected", target, "--data-dir", "."]
    )
    with pytest.raises(ValueError, match="Unknown image|not rejected"):
        annotate.reopen_images(args)
    assert log.path.read_bytes() == before


def test_background_intake_review_and_export(tmp_path, monkeypatch):
    import prepare_manifests
    import verify_data
    from build_dataset import build_rows
    from dataset_merge import validate_references

    images = tmp_path / "images"
    raw = tmp_path / "raw-images"
    for directory in (images, raw):
        (directory / "background").mkdir(parents=True)
        for name in ("a", "b", "c"):
            Image.new("RGB", (12, 10)).save(directory / "background" / f"{name}.jpg")
    manifest = tmp_path / "image_manifest.csv"
    objects = tmp_path / "image_object_manifest.csv"
    write_csv(
        manifest,
        [],
        [
            "Image ID", "Filepath", "Sample ID", "Angle", "Capture Session ID",
            *prepare_manifests.METADATA_COLUMNS,
        ],
    )
    write_csv(objects, [], IMAGE_OBJECT_FIELDS)
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("Unexpected prompt"))
    prepare_manifests.main(images, raw, manifest)
    rows = read_csv(manifest)
    assert len(rows) == 3
    assert len({row["Sample ID"] for row in rows if row["Sample ID"]}) == 3
    assert all(not row["Tool IDs"] and not row["Angle"] for row in rows)
    prepare_manifests.main(images, raw, manifest)
    assert read_csv(manifest) == rows
    assert read_csv(objects) == []
    files = {
        path.relative_to(tmp_path).as_posix(): path.read_bytes()
        for path in [manifest, objects, *(images / "background").glob("*.jpg")]
    }
    validate_references(files, files.__getitem__)

    monkeypatch.setattr(verify_data, "ROOT", tmp_path)
    monkeypatch.setattr(verify_data, "IMAGES_DIR", images)
    issues, _ = verify_data.validate_manifest(read_csv(manifest), [])
    assert issues == []
    shared_sample = read_csv(manifest)
    shared_sample[1]["Sample ID"] = shared_sample[0]["Sample ID"]
    issues, _ = verify_data.validate_manifest(shared_sample, [])
    assert {issue["code"] for issue in issues} == {"shared_background_sample"}

    monkeypatch.setattr(annotate, "show_candidates", lambda *args: None)
    monkeypatch.setattr(
        annotate, "Sam3ImageBackend", lambda *args, **kwargs: pytest.fail("Loaded SAM3")
    )
    args = annotate.parse_args(["images", "--data-dir", str(tmp_path)])
    annotate.annotate_images(args)
    assert not (tmp_path / "image_review.jsonl").exists()

    args = annotate.parse_args(["images", "--background", "--data-dir", str(tmp_path)])
    commands = iter(["e", "r", "s"])
    monkeypatch.setattr("builtins.input", lambda _: next(commands))
    annotate.annotate_images(args)
    assert load_mask_bundle(tmp_path / "masks/images/background/a.npz").masks.shape == (
        0, 10, 12
    )
    review = annotate.ReviewLog(args.review_log)
    assert [review.decisions[row["Image ID"]]["decision"] for row in rows] == [
        "accepted",
        "rejected",
        "skipped",
    ]
    commands = iter(["e"])
    annotate.annotate_images(args)
    annotate.annotate_images(args)
    exported, _, skipped = build_rows(tmp_path, split_by="sample", include_videos=False)
    assert len(exported) == 2
    assert skipped == {"not_accepted": 1}
    assert all(
        row["base_eligible"] and row["objects"] == row["tool_ids"] == []
        for row in exported
    )


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("data_dir", [".", "data"])
@pytest.mark.parametrize("selection", [[], ["--tool-id", "7", "--sample-id", "12"]])
def test_image_cli_writes_local_outputs_and_resumes(
    tmp_path, monkeypatch, empty, data_dir, selection
):
    dataset = tmp_path / data_dir
    dataset.mkdir(exist_ok=True)
    monkeypatch.chdir(dataset)
    argv = ["annotate.py", "images", "--auto-accept", *selection]
    if data_dir == ".":
        argv.extend(["--data-dir", "."])
    monkeypatch.setattr(sys, "argv", argv)
    Path("images/7").mkdir(parents=True)
    Image.new("RGB", (12, 10)).save("images/7/tool.jpg")
    with Path("image_manifest.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["Filepath", "Image ID", "Sample ID"])
        writer.writeheader()
        writer.writerow(
            {
                "Filepath": "images/7/tool.jpg",
                "Sample ID": "12",
                "Image ID": stable_media_id("image", "images/7/tool.jpg"),
            }
        )
    write_csv(
        "image_object_manifest.csv",
        [
            {
                "Image ID": stable_media_id("image", "images/7/tool.jpg"),
                "Instance ID": "declared-0",
                "Tool ID": "7",
                "Tool Name": "iris",
                "Tool Class": "scissors",
                "Manufacturer": "Example Instruments",
                "Confidence": "0.8",
            }
        ],
        IMAGE_OBJECT_FIELDS,
    )
    calls = []

    class Backend:
        def __init__(self, *args, **kwargs):
            pass

        def predict(self, images, prompts):
            calls.append(prompts)
            mask = np.zeros((10, 12), dtype=np.bool_)
            mask[2:8, 3:9] = True
            candidates = (
                []
                if empty
                else [annotate.Candidate(mask, 0.9, prompts[0], "instance-0")]
            )
            return [candidates]

    monkeypatch.setattr(annotate, "Sam3ImageBackend", Backend)
    with monkeypatch.context() as context:
        context.chdir(tmp_path)
        annotate.main()
    row = read_csv("image_object_manifest.csv")[0]
    bundle = load_mask_bundle("masks/images/7/tool.npz")
    assert row["Confidence"] == "0.8"
    assert row["Manufacturer"] == "Example Instruments"
    assert row["Instance ID"] == "declared-0"
    if empty:
        assert bundle.identities == ()
        assert bundle.masks.shape == (0, 10, 12)
        assert row["Mask Path"] == ""
        assert row["Reviewed"] == ""
    else:
        assert bundle.identities == ("declared-0",)
        assert bundle.masks.shape == (1, 10, 12)
        assert Path(row["Mask Path"]) == Path("masks/images/7/tool.npz")
    assert row["Image ID"] == read_csv("image_manifest.csv")[0]["Image ID"]
    assert annotate.ReviewLog(Path("image_review.jsonl")).completed(row["Image ID"])
    with monkeypatch.context() as context:
        context.chdir(tmp_path)
        annotate.main()
    assert calls == [["scissors"]]


@pytest.mark.parametrize("skipped_first", [False, True])
def test_skipped_priority_is_stable_across_batches(
    tmp_path, monkeypatch, skipped_first
):
    monkeypatch.chdir(tmp_path)
    argv = [
        "annotate.py",
        "images",
        "--data-dir",
        ".",
        "--single-tool",
        "--batch-size",
        "2",
    ]
    if skipped_first:
        argv.append("--skipped-first")
    monkeypatch.setattr(sys, "argv", argv)
    Path("images").mkdir()
    keys = ["skip-a", "new-a", "accepted", "skip-b", "new-b", "rejected", "missing"]
    rows = [{"Image ID": key, "Filepath": f"images/{key}.jpg"} for key in keys]
    for row in rows[:-1]:
        Image.new("RGB", (8, 8)).save(row["Filepath"])
    write_csv("image_manifest.csv", rows, ["Image ID", "Filepath"])
    objects = [
        {
            "Image ID": key,
            "Instance ID": "instance-0",
            "Tool ID": "7",
            "Tool Class": "scissors",
            "Tool Name": "iris",
            "Confidence": "1",
        }
        for key in keys
    ]
    write_csv("image_object_manifest.csv", objects, IMAGE_OBJECT_FIELDS)
    log = annotate.ReviewLog(Path("image_review.jsonl"))
    for key in ("skip-a", "skip-b", "accepted"):
        log.append(key, "skipped")
    log.append("accepted", "accepted")
    log.append("rejected", "rejected")
    batches = []

    class Backend:
        def __init__(self, *args, **kwargs):
            pass

        def predict(self, images, prompts):
            batches.append(len(images))
            return [[] for _ in images]

    seen = []

    def review(image, candidates, *, key, **kwargs):
        seen.append(key)
        return "skipped", [], [], None, "clear"

    monkeypatch.setattr(annotate, "Sam3ImageBackend", Backend)
    monkeypatch.setattr(annotate, "review_candidates", review)
    annotate.main()
    expected = (
        ["skip-a", "skip-b", "new-a", "new-b"]
        if skipped_first
        else ["new-a", "new-b", "skip-a", "skip-b"]
    )
    assert seen == expected
    assert batches == [2, 2]
    assert [row["Image ID"] for row in read_csv("image_manifest.csv")] == keys


@pytest.mark.parametrize(
    "flags, expected",
    [
        ([], ["b1", "c1", "a1", "c2", "a2", "b2"]),
        (["--sample-order", "manifest"], ["a1", "a2", "b1", "c1", "c2", "b2"]),
        (["--skipped-first"], ["b2", "b1", "c1", "a1", "c2", "a2"]),
    ],
)
def test_multi_tool_review_spreads_sample_setups(tmp_path, monkeypatch, flags, expected):
    from image_review import ImageReview

    monkeypatch.chdir(tmp_path)
    Path("images/multi").mkdir(parents=True)
    keys = ["a0", "a1", "a2", "b1", "b2", "c1", "c2"]
    images = []
    objects = []
    for key in keys:
        filepath = f"images/multi/{key}.png"
        Image.new("RGB", (10, 10)).save(filepath)
        images.append({"Image ID": key, "Filepath": filepath, "Sample ID": key[0]})
        objects.extend({
            "Image ID": key, "Instance ID": f"{key}-{tool}", "Tool ID": tool,
            "Tool Class": "scissors", "Tool Name": "iris", "Confidence": "1",
        } for tool in ("15", "47"))
    write_csv("image_manifest.csv", images, ["Image ID", "Filepath", "Sample ID"])
    write_csv("image_object_manifest.csv", objects, IMAGE_OBJECT_FIELDS)
    log = annotate.ReviewLog(Path("image_review.jsonl"))
    log.append("a0", "accepted")
    log.append("b2", "skipped")

    class Backend:
        def __init__(self, *args, **kwargs):
            self.refine_crop = False

        def predict(self, images, prompts):
            return [[] for _ in images]

    seen = []

    def review(image, candidates, instances, *, key, **kwargs):
        seen.append(key)
        return ImageReview("skipped", instances, [], [])

    monkeypatch.setattr(annotate, "Sam3ImageBackend", Backend)
    monkeypatch.setattr(annotate, "review_image_instances", review)
    annotate.annotate_images(annotate.parse_args([
        "images", "--data-dir", ".", "--multi-tool", "--batch-size", "2", *flags,
    ]))
    assert seen == expected
    assert [row["Image ID"] for row in read_csv("image_manifest.csv")] == keys


@pytest.mark.parametrize(
    "count, commands, selected_index",
    [
        (1, ["a"], 0),
        (2, ["a", "a 0,1", "a 1"], 1),
        (0, ["a", "p lineman pliers", "a"], 0),
        (0, ["p alternatives", "a 1"], 1),
    ],
)
def test_default_single_tool_review_never_requires_instance_commands(
    tmp_path, monkeypatch, capsys, count, commands, selected_index
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["annotate.py", "images", "--data-dir", "."])
    Path("images/7").mkdir(parents=True)
    Image.new("RGB", (12, 10)).save("images/7/tool.jpg")
    write_csv(
        "image_manifest.csv",
        [
            {
                "Image ID": "image-test",
                "Filepath": "images/7/tool.jpg",
            }
        ],
        ["Image ID", "Filepath"],
    )
    write_csv(
        "image_object_manifest.csv",
        [
            {
                "Image ID": "image-test",
                "Instance ID": "internal-tool",
                "Tool ID": "7",
                "Tool Class": "pliers",
                "Tool Name": "lineman",
                "Confidence": "1",
            }
        ],
        IMAGE_OBJECT_FIELDS,
    )
    masks = np.zeros((2, 10, 12), dtype=np.bool_)
    masks[0, 1:4, 2:5] = True
    masks[1, 5:8, 7:10] = True

    class Backend:
        def __init__(self, *args, **kwargs):
            assert not kwargs["single_tool"]

        def predict(self, images, prompts):
            size = {"lineman pliers": 1, "alternatives": 2}.get(prompts[0], count)
            return [
                [
                    annotate.Candidate(mask, 0.9, prompt, f"candidate-{index}")
                    for index, mask in enumerate(masks[:size])
                ]
                for prompt in prompts
            ]

    monkeypatch.setattr(annotate, "Sam3ImageBackend", Backend)
    monkeypatch.setattr(annotate, "show_candidates", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        annotate,
        "review_image_instances",
        lambda *args, **kwargs: pytest.fail(
            "Single-tool image entered instance assignment"
        ),
    )
    responses = iter(commands)
    monkeypatch.setattr("builtins.input", lambda _: next(responses))
    annotate.main()
    output = capsys.readouterr().out
    assert "Single-tool review:" in output
    assert "Declared tools" not in output
    assert "internal-tool" not in output
    if count == 2:
        assert "Choose one mask with 'a INDEX'" in output
        assert "Accept exactly one mask" in output
    bundle = load_mask_bundle("masks/images/7/tool.npz")
    assert bundle.identities == ("internal-tool",)
    np.testing.assert_array_equal(bundle.masks[0], masks[selected_index])
    assert annotate.ReviewLog(Path("image_review.jsonl")).completed("image-test")


def test_auto_accept_rejects_multiple_single_tool_predictions():
    masks = np.ones((10, 12), dtype=np.bool_)
    candidates = [
        annotate.Candidate(masks, 0.9, "pliers", f"candidate-{index}")
        for index in range(2)
    ]
    with pytest.raises(ValueError, match="Multiple masks predicted"):
        annotate.review_candidates(
            Image.new("RGB", (12, 10)), candidates, key="image-test", auto_accept=True
        )


@pytest.mark.parametrize("flags", [[], ["--single-tool"]])
def test_fragment_merging_remains_opt_in(flags):
    args = annotate.parse_args(["images", *flags, "--merge-masks"])
    assert args.merge_masks
    assert args.single_tool == ("--single-tool" in flags)
    assert not annotate.parse_args(["images", *flags]).merge_masks


@pytest.mark.parametrize(
    "flags, expected_keys",
    [
        ([], ["single", "multi"]),
        (["--multi-tool"], ["multi"]),
        (["--single-tool"], ["single"]),
        (["--tool-id", "7"], ["single", "multi"]),
        (["--tool-id", "8"], ["multi"]),
        (["--tool-id", "70"], []),
        (["--tool-ids", "7", "8"], ["single", "multi"]),
        (["--tool-id", "8", "--tool-id", "7"], ["single", "multi"]),
        (["--sample-id", "single-sample"], ["single"]),
        (["--sample-id", "multi-sample"], ["multi"]),
        (["--sample-id", "missing"], []),
        (
            ["--sample-id", "multi-sample", "--sample-id", "single-sample"],
            ["single", "multi"],
        ),
        (["--tool-id", "7", "--sample-id", "multi-sample"], ["multi"]),
        (["--tool-id", "8", "--sample-id", "single-sample"], []),
        (["--tool-id", "7", "--single-tool"], ["single"]),
        (["--tool-id", "8", "--single-tool"], []),
        (["--sample-id", "single-sample", "--multi-tool"], []),
        (["--sample-id", "multi-sample", "--multi-tool"], ["multi"]),
    ],
)
def test_cli_selects_review_per_image_in_mixed_batch(
    tmp_path, monkeypatch, flags, expected_keys
):
    from image_review import ImageReview

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["annotate.py", "images", "--data-dir", ".", *flags]
    )
    Path("images").mkdir()
    images = []
    objects = []
    for key, tools in [("single", ["7"]), ("multi", ["7", "8"])]:
        filepath = f"images/{key}.jpg"
        Image.new("RGB", (12, 10)).save(filepath)
        images.append(
            {"Image ID": key, "Filepath": filepath, "Sample ID": f"{key}-sample"}
        )
        objects.extend(
            {
                "Image ID": key,
                "Instance ID": f"internal-{tool}",
                "Tool ID": tool,
                "Tool Class": "pliers",
                "Tool Name": "lineman",
                "Confidence": "1",
            }
            for tool in tools
        )
    write_csv("image_manifest.csv", images, ["Image ID", "Filepath", "Sample ID"])
    write_csv("image_object_manifest.csv", objects, IMAGE_OBJECT_FIELDS)

    class Backend:
        def __init__(self, *args, **kwargs):
            assert expected_keys, "No model should load when no images match"
            assert not kwargs["single_tool"]

        def predict(self, images, prompts):
            mask = np.ones((10, 12), dtype=np.bool_)
            return [
                [
                    annotate.Candidate(mask, 0.9, prompt, f"candidate-{index}")
                    for index in range(2)
                ]
                for prompt in prompts
            ]

    calls = []

    def single_review(image, candidates, *, key, **kwargs):
        calls.append((key, "simple"))
        assert len(candidates) == 2
        return "skipped", [], [], None, "clear"

    def multi_review(image, candidates, instances, *, key, **kwargs):
        calls.append((key, "explicit"))
        assert len(instances) == 2
        assert kwargs["show_tools"] is annotate.show_tool_review
        return ImageReview("skipped", instances, [], [])

    monkeypatch.setattr(annotate, "Sam3ImageBackend", Backend)
    def sample_review(images, sample_id, backend, **kwargs):
        for item in images:
            key = Path(item.filepath).stem
            calls.append((key, "simple"))
            assert len(item.candidates) == 2
            item.decision = "skipped"
        return False

    monkeypatch.setattr(annotate, "review_sample", sample_review)
    monkeypatch.setattr(annotate, "review_candidates", single_review)
    monkeypatch.setattr(annotate, "review_image_instances", multi_review)
    annotate.main()
    expected = [("single", "simple"), ("multi", "explicit")]
    expected = [item for item in expected if item[0] in expected_keys]
    assert calls == expected
    decisions = annotate.ReviewLog(Path("image_review.jsonl")).decisions
    assert set(decisions) == {key for key, _ in expected}


def test_tool_filters_are_mutually_exclusive():
    with pytest.raises(SystemExit) as error:
        annotate.parse_args(["images", "--single-tool", "--multi-tool"])
    assert error.value.code == 2


def test_multi_tool_review_mode_defaults_to_files():
    assert annotate.parse_args(["images", "--multi-tool"]).file_review
    assert annotate.parse_args(["images", "--file-review"]).file_review
    assert not annotate.parse_args(["images", "--live-review"]).file_review
    with pytest.raises(SystemExit):
        annotate.parse_args(["images", "--file-review", "--live-review"])


@pytest.mark.parametrize("tool_filter, count", [("--multi-tool", 1), ("--single-tool", 2)])
def test_tool_filter_with_no_matches_does_not_load_model(
    tmp_path, monkeypatch, capsys, tool_filter, count
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["annotate.py", "images", "--data-dir", ".", tool_filter],
    )
    write_csv(
        "image_manifest.csv",
        [{"Image ID": "single", "Filepath": "images/single.jpg"}],
        ["Image ID", "Filepath"],
    )
    write_csv(
        "image_object_manifest.csv",
        [
            {
                "Image ID": "single",
                "Instance ID": f"instance-{index}",
                "Tool ID": str(7 + index),
                "Tool Class": "pliers",
                "Tool Name": "lineman",
                "Confidence": "1",
            }
            for index in range(count)
        ],
        IMAGE_OBJECT_FIELDS,
    )
    monkeypatch.setattr(
        annotate,
        "Sam3ImageBackend",
        lambda *args, **kwargs: pytest.fail("No model should load"),
    )
    annotate.main()
    assert f"No unfinished {tool_filter[2:]} images available" in capsys.readouterr().out
    assert not Path("image_review.jsonl").exists()
