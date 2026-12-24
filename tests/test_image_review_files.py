from pathlib import Path

import numpy as np
import pytest
import matplotlib.pyplot as plt
from matplotlib.backend_bases import KeyEvent, MouseEvent
from PIL import Image

import annotate
import image_review_files
from annotations import IMAGE_OBJECT_FIELDS, write_csv
from image_review import Candidate, review_image_instances
from image_review_files import SavedImageReview
from image_review_state import ReviewHistory
from image_ui import select_region
from masks import load_mask_bundle


def declared_tools():
    return [
        {
            "Image ID": "image-1",
            "Instance ID": f"instance-{tool_id}",
            "Tool ID": tool_id,
            "Tool Class": tool_class,
            "Tool Name": name,
            "Confidence": "1",
        }
        for tool_id, tool_class, name in (
            ("15", "scissors", "lister_bandage"),
            ("47", "wire_twister", "cooley_baumgarten"),
        )
    ]


def test_file_review_cli_saves_previews_and_accepts_derived_candidates(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(image_review_files, "PREVIEW_SIZE", 160)
    source = Path("data/images/multi/pair.png")
    source.parent.mkdir(parents=True)
    Image.new("RGB", (20, 20), "gray").save(source)
    references = [
        ("ref-15-unreviewed", "images/15/unreviewed.png", "red", declared_tools()[0]),
        ("ref-15-reviewed", "images/15/reviewed.png", "green", {
            **declared_tools()[0], "Reviewed": "TRUE", "Mask Valid": "TRUE",
            "Visibility": "clear", "BBox X": "5", "BBox Y": "5",
            "BBox Width": "10", "BBox Height": "10",
        }),
        ("ref-47", "images/47/reference.png", "blue", declared_tools()[1]),
    ]
    for _, filepath, color, _ in references:
        path = Path("data") / filepath
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (20, 20), color).save(path)
    write_csv(
        "data/image_manifest.csv",
        [
            {"Image ID": "image-1", "Filepath": "images/multi/pair.png"},
            *({"Image ID": key, "Filepath": filepath} for key, filepath, _, _ in references),
        ],
        ["Image ID", "Filepath"],
    )
    write_csv(
        "data/image_object_manifest.csv",
        [
            *declared_tools(),
            *({**row, "Image ID": key, "Filepath": filepath} for key, filepath, _, row in references),
        ],
        IMAGE_OBJECT_FIELDS,
    )
    first = np.zeros((20, 20), dtype=np.bool_)
    second = first.copy()
    piece = first.copy()
    first[2:8, 2:8] = True
    second[11:16, 11:16] = True
    piece[17:19, 11:14] = True

    class Backend:
        def __init__(self, *args, **kwargs):
            self.refine_crop = False

        def predict(self, images, prompts):
            return [
                [Candidate(mask, .9, prompt, str(index))
                 for index, mask in enumerate((first | second, first, piece))]
                if prompt == "scissors" else []
                for prompt in prompts
            ]

    def unexpected_preview(*args, **kwargs):
        pytest.fail("File review should not open a preview window")

    monkeypatch.setattr(annotate, "Sam3ImageBackend", Backend)
    monkeypatch.setattr(annotate, "show_tool_review", unexpected_preview)
    monkeypatch.setattr(annotate, "show_candidates", unexpected_preview)
    directory = Path("mask-review/annotations/images/multi/pair")
    commands = iter([
        "merge 0,2", "subtract 3 1", "g 1 15", "g 0 47", "a", "g 4 47", "a",
    ])
    initial_mtime = []

    def read(prompt):
        assert (directory / "overview.png").is_file()
        assert (directory / "index.txt").is_file()
        mtime = (directory / "candidates/candidate-000.png").stat().st_mtime_ns
        if initial_mtime:
            assert mtime == initial_mtime[0]
        else:
            initial_mtime.append(mtime)
        return next(commands)

    monkeypatch.setattr("builtins.input", read)
    annotate.annotate_images(annotate.parse_args(["images", "--multi-tool"]))
    output = capsys.readouterr().out
    assert "Instance masks overlap" in output
    assert output.count("Mask candidates:") == 1
    assert output.count("Commands: p, g, click, box") == 1
    assert "a=accept, s=skip" in output
    assert "\n\n" in output
    bundle = load_mask_bundle("data/masks/images/multi/pair.npz")
    assert bundle.identities == ("instance-15", "instance-47")
    np.testing.assert_array_equal(bundle.masks[0], first)
    np.testing.assert_array_equal(bundle.masks[1], second | piece)
    assert len(list((directory / "candidates").glob("*.png"))) == 5
    index = (directory / "index.txt").read_text()
    assert "Decision: accepted" in index
    assert "candidate 3 minus candidates 1" in index
    assert "0: scissors | score 0.900 | excluded" in index
    assert "4: candidate 3 minus candidates 1 | score 0.900 | tool 47" in index
    assert "generator prompt: scissors" in index
    assert "candidate-004.png" in index
    history = sorted((directory / "history").glob("*.txt"))
    assert len(history) == 7
    assert len(list((directory / "history").glob("*.png"))) == 7
    assert "assets/candidates/" in history[0].read_text()
    assert "unresolved" in history[0].read_text()
    assert "Decision: accepted" in history[-1].read_text()
    assert (directory / "tools/tool-15.png").is_file()
    assert (directory / "tools/tool-47.png").is_file()
    assert "Tool 15 | images/15/reviewed.png | references/tool-15.png" in index
    assert "Tool 47 | images/47/reference.png | references/tool-47.png" in index
    with Image.open(directory / "references/tool-15.png") as reference:
        assert reference.size == (14, 14)
        assert reference.getpixel((0, 0)) == (0, 128, 0)
    with Image.open(directory / "references/tool-47.png") as reference:
        assert reference.size == (20, 20)
        assert reference.getpixel((0, 0)) == (0, 0, 255)
    with Image.open(directory / "overview.png") as overview:
        pixels = np.asarray(overview)
        assert np.any(np.all(pixels == [0, 128, 0], axis=2))
        assert np.any(np.all(pixels == [0, 0, 255], axis=2))
    assert not list(Path("data").glob("mask-review*"))


@pytest.mark.parametrize("exit_command, decision", [("q", "quit"), ("s", "skipped")])
def test_file_review_keeps_independent_click_candidates_and_refinements(
    tmp_path, monkeypatch, exit_command, decision
):
    monkeypatch.setattr(image_review_files, "PREVIEW_SIZE", 160)
    image = Image.new("RGB", (20, 20), "gray")
    first = np.zeros((20, 20), dtype=np.bool_)
    second = first.copy()
    first[2:8, 2:8] = True
    second[11:17, 11:17] = True
    candidates = [Candidate(mask, .9, "scissors", str(index)) for index, mask in enumerate((first, second))]
    history_path = tmp_path / "draft.npz"
    directory = tmp_path / "previews"
    clicks = []

    def spatial(points, seed):
        assert seed is None
        mask = first.copy()
        mask[8, int(points[0][0])] = True
        return Candidate(mask, .8, "SAM3 point prompts", "spatial")

    def collect(image, mask, points, title):
        assert not mask.any() and not points
        clicks.append(title)
        return [(3. + len(clicks), 4., 1)]

    def refine(seed, prompt):
        mask = seed.mask.copy()
        mask[8, 7] = True
        return Candidate(mask, .95, prompt, seed.identity), "Refined"

    def run(commands, initial):
        replies = iter(commands)
        def read(_):
            command = next(replies)
            if command == "g 3 15":
                draft = ReviewHistory(history_path, "same").current
                assert draft.assignments["instance-15"] == [0]
                assert len(draft.candidates) == 5
                assert draft.click_prompts[2].instance_id == ""
                assert draft.click_prompts[3].points == [(5., 4., 1)]
                assert draft.candidates[4].generator_prompt == "fine scissors"
            return command
        monkeypatch.setattr("builtins.input", read)
        return review_image_instances(
            image, initial, declared_tools(), key="image-1",
            show=lambda *_: pytest.fail("Unexpected window"), predict=lambda _: [],
            log=lambda *args, **kwargs: None,
            collect_points=collect, spatial=spatial, refine=refine,
            history=ReviewHistory(history_path, "same"),
            saved_review=SavedImageReview(directory, image, "pair", ["scissors"]),
        )

    result = run([
        "g 0 15", "click", "click", "refine candidate 2", "refine candidate 2 fine scissors",
        "g 3 15", "refine 15 fine scissors", exit_command,
    ], candidates)
    assert result.decision == decision
    assert len(clicks) == 2
    assert len(list((directory / "assets/candidates").glob("002-*.png"))) == 1
    assert len(list((directory / "assets/candidates").glob("003-*.png"))) == 1
    assert "Refined: fine scissors" in (directory / "index.txt").read_text()
    assert f"Decision: {decision}" in (directory / "index.txt").read_text()
    result = run(["undo", "redo", "g 1 47", "a"], [])
    assert result.decision == "accepted"
    assert result.selected[0].mask[8, 7]
    assert result.selected[0].mask[8, 5]
    assert not result.selected[0].mask[8, 4]
    assert (directory / "candidates/candidate-002.png").is_file()
    assert "Decision: accepted" in (directory / "index.txt").read_text()


def test_drawn_box_runs_text_prediction_only_inside_crop(tmp_path, monkeypatch):
    monkeypatch.setattr(image_review_files, "PREVIEW_SIZE", 120)
    image = Image.new("RGB", (20, 20), "gray")
    first = np.zeros((20, 20), dtype=np.bool_)
    second = first.copy()
    first[2:8, 2:8] = True
    second[11:17, 11:17] = True
    initial = [Candidate(mask, .9, "scissors", str(index)) for index, mask in enumerate((first, second))]
    bounds = (10, 10, 19, 19)
    rectangles = iter([None, bounds, bounds, bounds, bounds])
    calls = []
    spatial_boxes = []
    history = ReviewHistory()
    directory = tmp_path / "previews"

    def predict_crop(crop, prompt):
        calls.append((crop.size, prompt))
        if prompt == "miss":
            return []
        mask = np.ones((crop.height, crop.width), dtype=np.bool_)
        candidates = [Candidate(mask, .9, prompt, "crop-0")]
        if prompt == "scissors":
            candidates.append(Candidate(np.eye(crop.height, dtype=np.bool_), .8, prompt, "crop-1"))
        return candidates

    def box_spatial(box):
        spatial_boxes.append(box)
        return Candidate(second, .85, "SAM3 box prompt", "spatial")

    commands = iter([
        "g 0 15", "g 1 47", "box scissors", "box miss",
        "box scissors", "box forceps", "box", "g 4 47", "a",
    ])

    def read(_prompt):
        command = next(commands)
        if command == "box forceps":
            assert history.current.assignments["instance-47"] == [1]
            assert len(history.current.candidates) == 4
        if command == "g 4 47":
            assert history.current.assignments["instance-47"] == [1]
            assert len(history.current.candidates) == 6
            assert history.current.candidates[5].generator_prompt is None
        return command

    monkeypatch.setattr("builtins.input", read)
    result = review_image_instances(
        image, initial, declared_tools(), key="image-1",
        show=lambda *_: pytest.fail("Unexpected preview window"),
        predict=lambda _: pytest.fail("Unexpected full-image prediction"),
        log=lambda *args, **kwargs: None,
        collect_box=lambda *_: next(rectangles), predict_crop=predict_crop,
        box_spatial=box_spatial,
        history=history,
        saved_review=SavedImageReview(directory, image, "pair", ["scissors"]),
    )
    assert calls == [((9, 9), "miss"), ((9, 9), "scissors"), ((9, 9), "forceps")]
    assert spatial_boxes == [bounds]
    assert result.decision == "accepted"
    expected = np.zeros_like(second)
    expected[10:19, 10:19] = True
    np.testing.assert_array_equal(result.selected[1].mask, expected)
    assert history.current.assignments["instance-47"] == [4]
    assert "4: forceps | score 0.900 | tool 47" in (directory / "index.txt").read_text()


@pytest.mark.parametrize("target", ["2", "tool 15"])
@pytest.mark.parametrize("fill", [False, True])
def test_rectangle_edits_refined_mask_pixels(tmp_path, monkeypatch, target, fill):
    monkeypatch.setattr(image_review_files, "PREVIEW_SIZE", 120)
    image = Image.new("RGB", (20, 20), "gray")
    first = np.zeros((20, 20), dtype=np.bool_)
    second = first.copy()
    first[2:8, 2:8] = True
    second[11:17, 11:17] = True
    refined = first.copy()
    if fill:
        refined[4:6, 4:6] = False
        bounds = [None, (2, 2, 4, 4), (-1, 0, 1, 1), (3, 3, 7, 7)]
    else:
        refined[12:14, 12:14] = True
        bounds = [None, (0, 0, 1, 1), (0, 0, 20, 20), (11, 11, 15, 15)]
    initial = [Candidate(mask, .9, "scissors", str(index)) for index, mask in enumerate((first, second))]
    history = ReviewHistory(tmp_path / "draft.npz", "same")
    boxes = iter(bounds)
    records = []

    def collect(overlay, title):
        assert overlay.size == image.size
        assert overlay.getpixel((2, 2)) != image.getpixel((2, 2))
        if fill:
            assert overlay.getpixel((4, 4)) == image.getpixel((4, 4))
        else:
            assert overlay.getpixel((12, 12)) != image.getpixel((12, 12))
        return next(boxes)

    def refine(source, prompt):
        return Candidate(refined, .95, prompt, source.identity), "refined"

    setup = ["g 0 15", "g 1 47", "refine 15" if target == "tool 15" else "refine candidate 0"]
    new_index = 2 if target == "tool 15" else 3
    edit = f"{'fill-box' if fill else 'erase-box'} {target}"
    commands = iter([*setup, edit, edit, edit, edit, "undo", "redo", f"g {new_index} 15", "a"])

    def read(_):
        command = next(commands)
        if command == "redo":
            assert len(history.current.candidates) == new_index
        if command == f"g {new_index} 15":
            np.testing.assert_array_equal(history.current.candidates[new_index].mask, first)
        return command

    monkeypatch.setattr("builtins.input", read)
    result = review_image_instances(
        image, initial, declared_tools(), key="image-1",
        show=lambda *_: pytest.fail("Unexpected preview window"),
        predict=lambda _: pytest.fail("Unexpected model prediction"),
        log=lambda *args, **kwargs: records.append(kwargs),
        collect_box=collect, refine=refine, history=history,
        saved_review=SavedImageReview(tmp_path / "previews", image, "pair", ["scissors"]),
    )
    assert result.decision == "accepted"
    np.testing.assert_array_equal(result.selected[0].mask, first)
    np.testing.assert_array_equal(result.selected[1].mask, second)
    draft = ReviewHistory(tmp_path / "draft.npz", "same").current
    assert draft.assignments["instance-15"] == [new_index]
    assert len(draft.candidates) == new_index + 1
    assert draft.candidates[new_index].generator_prompt == "scissors"
    assert draft.candidates[new_index].score == .95
    if target == "2":
        np.testing.assert_array_equal(draft.candidates[2].mask, refined)
    count_field = "added_pixels" if fill else "removed_pixels"
    assert len([record for record in records if record.get(count_field) == 4]) == 1
    assert sum(record.get("action") == "command_failed" for record in records) == 2


@pytest.mark.parametrize("key, expected", [("enter", (2, 3, 9, 10)), ("escape", None)])
def test_crop_rectangle_selection(monkeypatch, key, expected):
    def draw_rectangle(*args, **kwargs):
        figure = plt.gcf()
        axis = figure.axes[0]
        figure.canvas.draw()
        for event, point in (
            ("button_press_event", (2.25, 3.25)),
            ("motion_notify_event", (8.75, 9.75)),
            ("button_release_event", (8.75, 9.75)),
        ):
            x, y = axis.transData.transform(point)
            figure.canvas.callbacks.process(
                event, MouseEvent(event, figure.canvas, x, y, button=1)
            )
        figure.canvas.callbacks.process(
            "key_press_event", KeyEvent("key_press_event", figure.canvas, key)
        )

    monkeypatch.setattr(plt, "show", draw_rectangle)
    assert select_region(Image.new("RGB", (20, 20))) == expected


def test_refinement_reuses_generator_prompt_after_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(image_review_files, "PREVIEW_SIZE", 120)
    image = Image.new("RGB", (20, 20), "gray")
    first = np.zeros((20, 20), dtype=np.bool_)
    second = first.copy()
    first[2:8, 2:8] = True
    second[11:17, 11:17] = True
    initial = [Candidate(mask, .9, "scissors", str(index)) for index, mask in enumerate((first, second))]
    history_path = tmp_path / "draft.npz"
    directory = tmp_path / "previews"
    prompts = []

    def refine(seed, prompt):
        prompts.append(prompt)
        return Candidate(seed.mask, .9, prompt, seed.identity, generator_prompt=prompt), "refined"

    def run(commands, candidates):
        replies = iter(commands)
        def read(_):
            command = next(replies)
            if command == "g 3 15":
                draft = ReviewHistory(history_path, "same").current
                assert draft.assignments["instance-15"] == [2]
                assert draft.candidates[3].generator_prompt == "metal tool"
            return command
        monkeypatch.setattr("builtins.input", read)
        return review_image_instances(
            image, candidates, declared_tools(), key="image-1",
            show=lambda *_: pytest.fail("Unexpected window"),
            predict=lambda prompt: [Candidate(first, .95, prompt, "predicted")],
            log=lambda *args, **kwargs: None, refine=refine,
            history=ReviewHistory(history_path, "same"),
            saved_review=SavedImageReview(directory, image, "pair", ["scissors"]),
        )

    assert run(["p metal tool", "g 2 15", "q"], initial).decision == "quit"
    draft = ReviewHistory(history_path, "same").current
    assert draft.candidates[2].generator_prompt == "metal tool"
    result = run([
        "g 1 47", "refine candidate 2", "g 3 15", "refine 15", "refine 15 bright metal", "refine 15", "a",
    ], [])
    assert result.decision == "accepted"
    assert prompts == ["metal tool", "metal tool", "bright metal", "bright metal"]
    assert result.selected[0].generator_prompt == "bright metal"
    assert "Refine prompt: bright metal" in (directory / "index.txt").read_text()
