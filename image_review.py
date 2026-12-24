"""Explicit image-instance assignment in the saved-file and live reviewers."""

from __future__ import annotations

import shlex
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from annotations import (
    canonical_tool_label,
    normalize_label,
    stable_media_id,
    validate_instance_metadata,
)
from image_ui import ToolPreview, read_review_command
from image_review_state import ReviewHistory, ReviewState, decode_state, encode_state
from mask_cleanup import clean_mask, parse_cleanup
from masks import mask_overlap
from image_local_edit import apply_local_edit, ensure_editable, find_tool
from image_refinement import predict_in_crop

if TYPE_CHECKING:
    from image_review_files import SavedImageReview


@dataclass(frozen=True)
class Candidate:
    mask: NDArray[np.bool_]
    score: float
    prompt: str
    identity: str
    visibility: str = "clear"
    generator_prompt: str | None = None


def legacy_text_prompt(prompt: str) -> str | None:
    """Recover text prompts from review records created before prompt provenance."""
    if not prompt or prompt.startswith((
        "SAM3", "candidate", "manually", "local", "split", "box prompt",
        "correct visible", "add visible",
    )):
        return None
    return prompt


def strongest_generator_prompt(candidates: Sequence[Candidate]) -> str | None:
    strongest = max(
        (candidate for candidate in candidates if candidate.generator_prompt),
        key=lambda candidate: candidate.score,
        default=None,
    )
    return strongest.generator_prompt if strongest is not None else None


@dataclass
class ImageReview:
    decision: str
    instances: list[dict[str, str]]
    selected: list[Candidate]
    ignored: list[Candidate]
    depth_order: list[str] = field(default_factory=list)


@dataclass
class ClickPrompt:
    instance_id: str
    points: list[tuple[float, float, int]] = field(default_factory=list)
    seed: NDArray[np.bool_] | None = None
    candidate_index: int | None = None
    separate: bool = False


def review_image_instances(
    image: Image.Image,
    candidates: Sequence[Candidate],
    instances: Sequence[dict[str, str]],
    *,
    key: str,
    show: Callable[[Image.Image, Sequence[Candidate], str], None],
    predict: Callable[[str], list[Candidate]],
    log: Callable[..., None],
    refine: Callable[[Candidate, str], tuple[Candidate | None, str]] | None = None,
    draw: (
        Callable[[Image.Image, NDArray[np.bool_], str], NDArray[np.bool_] | None] | None
    ) = None,
    collect_points: (
        Callable[
            [Image.Image, NDArray[np.bool_], list[tuple[float, float, int]], str],
            list[tuple[float, float, int]] | None,
        ]
        | None
    ) = None,
    spatial: (
        Callable[[list[tuple[float, float, int]], NDArray[np.bool_] | None], Candidate]
        | None
    ) = None,
    show_tools: (
        Callable[[Image.Image, Sequence[Candidate], str, Sequence[ToolPreview]], None]
        | None
    ) = None,
    history: ReviewHistory | None = None,
    box_spatial: (
        Callable[[tuple[float, float, float, float]], Candidate] | None
    ) = None,
    collect_box: (
        Callable[[Image.Image, str], tuple[int, int, int, int] | None] | None
    ) = None,
    predict_crop: Callable[[Image.Image, str], list[Candidate]] | None = None,
    inspect_order: (
        Callable[[Image.Image, Sequence[ToolPreview], str], None] | None
    ) = None,
    saved_review: SavedImageReview | None = None,
) -> ImageReview:
    import matplotlib.pyplot as plt

    history = history or ReviewHistory()
    state = history.current or ReviewState(
        [
            replace(candidate, generator_prompt=candidate.generator_prompt or legacy_text_prompt(candidate.prompt))
            for candidate in candidates
        ],
        [dict(row) for row in instances], shape=(image.height, image.width),
    )
    if state.shape != (image.height, image.width):
        raise ValueError("Saved review dimensions do not match the image.")
    validate_instance_metadata(state.instances)
    history.commit(state)
    inspect_pending = False
    command_text = ""
    blank = np.zeros((image.height, image.width), dtype=np.bool_)
    file_mode = saved_review is not None

    def assigned_candidate(
        row: dict[str, str],
        *,
        original: bool = False,
        apply_order: bool = True,
        review_state: ReviewState | None = None,
    ) -> Candidate:
        current = review_state or state
        identity = row["Instance ID"]
        fragments = [
            current.candidates[index] for index in current.assignments.get(identity, [])
        ]
        generator = strongest_generator_prompt(fragments)
        if not original and identity in current.refinements:
            generator = current.refinements[identity].generator_prompt or generator
        if not original and apply_order and identity in current.ordered:
            part = current.ordered[identity]
            return replace(part, generator_prompt=part.generator_prompt or generator)
        if not original and identity in current.cleaned:
            return replace(
                current.cleaned[identity], visibility=current.states.get(identity, "clear"),
                generator_prompt=current.cleaned[identity].generator_prompt or generator,
            )
        if not original and identity in current.refinements:
            return replace(
                current.refinements[identity], visibility=current.states.get(identity, "clear"),
                generator_prompt=generator,
            )
        mask = (
            np.logical_or.reduce([part.mask for part in fragments])
            if fragments
            else np.zeros((image.height, image.width), dtype=np.bool_)
        )
        return Candidate(
            mask,
            max((part.score for part in fragments), default=0),
            row["Tool Class"],
            identity,
            current.states.get(identity, "clear"),
            generator,
        )

    def indices(text: str) -> list[int]:
        values = sorted({int(value) for value in text.split(",")})
        if not values or any(value < 0 or value >= len(state.candidates) for value in values):
            raise ValueError("Provide valid comma-separated candidate indices.")
        missing = sorted(set(values) & state.removed)
        if missing:
            raise ValueError(
                f"Candidates {missing} have been removed; select active candidates."
            )
        return values

    def assign_candidates(row: dict[str, str], values: list[int]) -> None:
        identity = row["Instance ID"]
        ensure_editable(state, row)
        if any(not state.candidates[index].mask.any() for index in values):
            raise ValueError("Cannot assign an empty mask as visible.")
        if any(
            set(values) & set(assigned)
            for owner, assigned in state.assignments.items()
            if owner != identity
        ):
            raise ValueError("Clear the other tool's assignment before reusing a candidate.")
        state.before_edits.pop(identity, None)
        state.assignments[identity] = values
        state.active_prompts.pop(identity, None)
        state.cleaned.pop(identity, None)
        state.refinements.pop(identity, None)
        state.excluded.difference_update(values)
        state.ignored.difference_update(values)
        if state.states.get(identity) not in {"clear", "partial", "severe"}:
            state.states[identity] = "clear"

    def append_candidates(parts: Sequence[Candidate], *, generated: bool = False) -> list[int]:
        start = len(state.candidates)
        state.candidates.extend(
            replace(part, identity=f"candidate-{start + index}")
            for index, part in enumerate(parts)
        )
        added = list(range(start, len(state.candidates)))
        if generated:
            state.generated.update(added)
        return added

    def reconcile_ownership(previous: ReviewState) -> None:
        """Keep existing pixel decisions where the claimant masks did not change."""
        changed = blank.copy()
        for row in state.instances:
            identity = row["Instance ID"]
            old_mask = assigned_candidate(
                row, apply_order=False, review_state=previous
            ).mask
            new_mask = assigned_candidate(row, apply_order=False).mask
            changed |= old_mask ^ new_mask
        for identity in list(state.ownership):
            state.ownership[identity] &= ~changed
            if not state.ownership[identity].any():
                del state.ownership[identity]
        state.ordered.clear()
        if state.ownership:
            owned = np.logical_or.reduce(list(state.ownership.values()))
            for row in state.instances:
                identity = row["Instance ID"]
                source = assigned_candidate(row, apply_order=False)
                mask = source.mask & (~owned | state.ownership.get(identity, blank))
                state.ordered[identity] = replace(source, mask=mask)

    def record(action: str) -> None:
        log(
            key,
            "in_progress",
            action=action,
            command=command_text,
            locked_tool_ids=[
                row["Tool ID"]
                for row in state.instances
                if row["Instance ID"] in state.locked
            ],
            ownership_pixels={
                identity: int(np.count_nonzero(mask))
                for identity, mask in state.ownership.items()
            },
            assignments={
                identity: [
                    {
                        "index": index,
                        "candidate_id": state.candidates[index].identity,
                        "prompt": state.candidates[index].prompt,
                        "generator_prompt": state.candidates[index].generator_prompt,
                        "score": state.candidates[index].score,
                    }
                    for index in values
                ]
                for identity, values in state.assignments.items()
            },
            visibility=dict(state.states),
            excluded=sorted(state.excluded),
            ignored=sorted(state.ignored),
            removed=sorted(state.removed),
            cleaned=sorted(state.cleaned),
            depth_order_tool_ids=list(state.depth_order),
            refinements={
                identity: {
                    "prompt": candidate.prompt, "score": candidate.score,
                    "generator_prompt": candidate.generator_prompt,
                }
                for identity, candidate in state.refinements.items()
            },
        )

    def save_preview(decision: str = "in_progress") -> None:
        if saved_review is not None:
            saved_review.save(
                state,
                [assigned_candidate(row) for row in state.instances],
                command=command_text,
                decision=decision,
            )

    while True:
        raw_selected = [assigned_candidate(row, apply_order=False) for row in state.instances]
        overlap = mask_overlap(np.stack([part.mask for part in raw_selected]))
        overlap_pixels = int(np.count_nonzero(overlap))
        overlapping_tools = [
            row["Tool ID"]
            for row, part in zip(state.instances, raw_selected, strict=True)
            if np.any(part.mask & overlap)
        ]
        labels = []
        tools = {row["Instance ID"]: row["Tool ID"] for row in state.instances}
        for index, candidate in enumerate(state.candidates):
            if index in state.removed:
                labels.append(replace(candidate, prompt="[removed]"))
                continue
            owner = next(
                (
                    identity
                    for identity, values in state.assignments.items()
                    if index in values
                ),
                "unassigned",
            )
            if owner in tools:
                owner = f"tool {tools[owner]}"
            if index in state.ignored:
                owner = "ignore"
            elif index in state.excluded:
                owner = "excluded"
            labels.append(replace(candidate, prompt=f"{candidate.prompt} [{owner}]"))
        previews = []
        if not file_mode:
            for row, source in zip(state.instances, raw_selected, strict=True):
                identity = row["Instance ID"]
                original = None
                edit_note = ""
                if identity in state.ordered:
                    original = source.mask
                    edit_note = "Ordered mask — order reset to undo"
                elif identity in state.before_edits:
                    original = state.before_edits[identity].mask
                    edit_note = "Local edit — undo to restore"
                elif identity in state.refinements or identity in state.cleaned:
                    original = assigned_candidate(row, original=True).mask
                    if identity in state.cleaned:
                        edit_note = f"Cleaned mask — unclean {row['Tool ID']} to undo"
                previews.append(
                    ToolPreview(
                        row["Tool ID"],
                        canonical_tool_label(row["Tool Name"], row["Tool Class"], {}),
                        assigned_candidate(row).mask,
                        original,
                        edit_note=edit_note,
                        candidate_index=(
                            state.assignments[identity][0] if state.assignments.get(identity) else None
                        ),
                        disputed=source.mask & overlap if overlap_pixels else None,
                    )
                )
        if file_mode:
            save_preview()
        elif show_tools is None:
            if state.ordered:
                show(
                    image,
                    [
                        replace(assigned_candidate(row), prompt=f"tool {row['Tool ID']}")
                        for row in state.instances
                    ],
                    f"{key} — resolved tool masks (source candidate numbers unchanged)",
                )
            else:
                show(image, labels, key)
        else:
            show_tools(image, labels, key, previews)
        if inspect_pending and inspect_order is not None and not file_mode:
            inspect_order(image, previews, key)
            record("inspect_order")
        inspect_pending = False
        detailed_status = not file_mode or command_text in {"", "status"}
        if file_mode and not detailed_status:
            assignments = " | ".join(
                f"{row['Tool ID']}: {state.assignments.get(row['Instance ID']) or state.states.get(row['Instance ID'], 'unresolved')}"
                for row in state.instances
            )
            unresolved = mask_overlap(np.stack([assigned_candidate(row).mask for row in state.instances]))
            overlap_note = f" | overlap: {int(np.count_nonzero(unresolved))} px" if unresolved.any() else ""
            print(f"Candidates: {len(state.candidates) - len(state.removed)} | {assignments}{overlap_note}")
        elif state.depth_order:
            inspection_hint = (
                "Inspect overview.png and the earlier saved revisions, then 'a' to accept."
                if file_mode else
                "Inspect the close-ups, then 'a' to accept; 'inspect' reopens them."
            )
            print(
                f"Front-to-back order: {' > '.join(state.depth_order)}. "
                f"{inspection_hint} 'order reset' undoes ordering."
            )
        elif overlap_pixels:
            unresolved = mask_overlap(
                np.stack([assigned_candidate(row).mask for row in state.instances])
            )
            print(
                f"Overlap: {int(np.count_nonzero(unresolved))} unresolved of {overlap_pixels} disputed pixels claimed by tools {', '.join(overlapping_tools)}. "
                "Correct boundaries or use 'order TOOL_ID ...' from front to back. "
                "Use 'order impossible' to reject an arrangement without a consistent order."
            )
        if detailed_status:
            print(
                f"Mask candidates: {len(state.candidates) - len(state.removed)} active (numbers match the preview)"
            )
            for index, candidate in enumerate(labels):
                if index in state.removed:
                    continue
                source = state.candidates[index]
                generator_note = (
                    f" | generator: {source.generator_prompt}"
                    if source.generator_prompt and source.generator_prompt != source.prompt
                    else ""
                )
                print(f"  {index}: {candidate.prompt} | score {candidate.score:.2f}{generator_note}")
            if len(state.removed) == len(state.candidates):
                prompt = state.instances[0]["Tool Class"]
                reason = (
                    "All candidates were removed."
                    if state.removed
                    else "No masks were predicted."
                )
                print(
                    f"{reason} Try 'p {prompt}' or a more specific prompt. "
                    "Do not accept an empty annotation for a visible tool."
                )
            print("Declared tools (use Tool ID in commands):")
            for row in state.instances:
                identity = row["Instance ID"]
                print(
                    f"  tool {row['Tool ID']} | {canonical_tool_label(row['Tool Name'], row['Tool Class'], {})} | "
                    f"confidence {row['Confidence']} | "
                    f"{state.states.get(identity, 'unresolved')} | masks {state.assignments.get(identity, [])}"
                    + (
                        " | refined (restore TOOL_ID to undo)"
                        if identity in state.refinements
                        else ""
                    )
                    + (
                        " | cleaned (unclean TOOL_ID to undo)"
                        if identity in state.cleaned
                        else ""
                    )
                )
            for row in state.instances:
                saved = [
                    f"{index} ({len(prompt.points)} clicks)"
                    for index, prompt in sorted(state.click_prompts.items())
                    if prompt.instance_id == row["Instance ID"]
                ]
                if saved:
                    current = state.active_prompts.get(row["Instance ID"])
                    active_label = current.candidate_index if current is not None else None
                    print(
                        f"  tool {row['Tool ID']} click prompts: {', '.join(saved)}; active: {active_label}"
                    )
            if len(state.instances) == 1 and state.candidates:
                identity = state.instances[0]["Instance ID"]
                available = [
                    index
                    for index, candidate in enumerate(state.candidates)
                    if candidate.mask.any()
                    and index not in state.excluded
                    and index not in state.ignored
                ]
                if available and identity not in state.assignments and identity not in state.states:
                    tool_id = state.instances[0]["Tool ID"]
                    assignment = f"{available[0]} {tool_id}" if file_mode else f"{tool_id} {available[0]}"
                    print(
                        f"If candidate {available[0]} covers this tool, enter "
                        f"'g {assignment}', then 'a'. "
                        "Group multiple pieces with comma-separated candidate numbers."
                    )
        if file_mode and not command_text:
            print(
                "Commands: p, g, click, box, refine, merge, subtract, erase-box, fill-box, "
                "a=accept, s=skip, undo, status, help, q=quit."
            )
        if file_mode and command_text == "help":
            print(
                "g INDEX TOOL_ID=assign; merge 0,2=combine candidates; "
                "subtract BASE_INDEX 1,2=subtract candidate masks; "
                "erase-box INDEX|tool TOOL_ID=erase pixels in a drawn rectangle; "
                "fill-box INDEX|tool TOOL_ID=fill pixels in a drawn rectangle; "
                "click=create candidate; box [TEXT]=create crop candidates; "
                "refine candidate INDEX [TEXT]=new refined candidate; "
                "refine TOOL_ID [TEXT]|all=refine assigned masks; a=accept; "
                "p TEXT=add predictions; u TOOL_ID=clear; v TOOL_ID STATE=visibility; "
                "undo/redo; status; s=skip; r=reject; q=quit; "
                "help all=other commands"
            )
        if not file_mode or command_text == "help all":
            assignment_help = (
                "g INDEX TOOL_ID=assign/group; merge 0,2=combine; "
                "subtract BASE_INDEX 1,2=derive remainder; "
                if file_mode else
                "g TOOL_ID 0,2=assign/group; "
                "subtract TOOL_ID BASE_INDEX OTHER_TOOL_IDS=derive remainder; "
            )
            spatial_help = (
                "click=create candidate; box [TEXT]=spatial or text prompt on crop; "
                if file_mode else
                "click TOOL_ID [new|INDEX|reset]=revise/new SAM3 points; "
                "box TOOL_ID [TEXT]=text prompt in a drawn crop; box TOOL_ID L T R B=spatial box prompt on crop; "
            )
            print(
                assignment_help
                + "u TOOL_ID=clear; "
                "v TOOL_ID clear|partial|severe|occluded|absent; "
                + spatial_help
                + "polygon TOOL_ID=SAM3 polygon prompt; "
                "draw TOOL_ID=trace/edit a mask; "
                "erase-box INDEX|tool TOOL_ID=create candidate with rectangle erased; "
                "fill-box INDEX|tool TOOL_ID=create candidate with rectangle filled; "
                "clean TOOL_ID [OP SIZE]=optional cleanup; unclean TOOL_ID=undo cleanup; "
                "refine candidate INDEX [TEXT]=new refined candidate; "
                "refine TOOL_ID [TEXT]|all=crop refinement; restore TOOL_ID|all=original mask; "
                "order TOOL_ID ...=front-to-back overlap resolution; order reset=undo; order impossible=reject arrangement; "
                "inspect=inspect ordered masks; "
                "remove 0,2=discard candidates; x 0,2=exclude; i 0,2=ignore; p TEXT=add predictions; "
                'n TOOL_ID "CLASS" "NAME" CONFIDENCE=declare extra tool; '
                "correct/add TOOL_ID x,y,label ...; "
                "paint TOOL_ID add|erase x,y ...; brush TOOL_ID add|erase R x,y ...; "
                "own TOOL_ID X Y=resolve crossing; split FROM TO x,y ...; "
                "lock/unlock TOOL_ID; discard [confirm]; undo / redo; reset=restart current image (undoable); "
                "a=accept; e=all absent; s=skip; r=reject; q=quit"
            )
        print()
        response = read_review_command("review> ").strip()
        if not file_mode:
            plt.close("all")
        command, _, argument = response.partition(" ")
        command_text = response
        if file_mode and (
            command == "help" and argument in {"", "all"}
            or command == "status" and not argument
        ):
            continue
        before = encode_state(state)
        try:
            if command in {"undo", "redo"}:
                if argument:
                    raise ValueError("Use undo or redo without arguments.")
                state = history.move(-1 if command == "undo" else 1)
                log(key, "in_progress", action=command)
                continue
            if command == "reset":
                if argument:
                    raise ValueError("Use reset to restore the original image predictions.")
                state = decode_state(history.baseline)
                log(key, "in_progress", action="reset_image")
                continue
            if command in {"lock", "unlock"}:
                row = find_tool(state, argument.strip())
                identity = row["Instance ID"]
                if command == "lock":
                    if not assigned_candidate(row).mask.any():
                        raise ValueError("Assign a visible mask before locking it.")
                    state.locked.add(identity)
                else:
                    state.locked.discard(identity)
                record(command)
                continue
            if file_mode and command == "click":
                if argument:
                    raise ValueError("Use click to create a new candidate.")
                if collect_points is None or spatial is None:
                    raise ValueError("SAM3 point prompting is unavailable.")
                points = collect_points(image, blank, [], "New mask candidate")
                if points is None:
                    continue
                prediction = spatial(points, None)
                if prediction.mask.shape != blank.shape or prediction.mask.dtype != np.bool_:
                    raise ValueError("SAM3 must return a boolean full-image mask.")
                if not prediction.mask.any():
                    raise ValueError("SAM3 returned an empty mask.")
                (index,) = append_candidates(
                    [replace(prediction, generator_prompt=None)], generated=True
                )
                state.click_prompts[index] = ClickPrompt("", list(points), candidate_index=index)
                log(key, "in_progress", action="click_candidate", candidate_index=index, points=points)
                record("click_candidate")
                print(f"Candidate {index}: {prediction.prompt} | score {prediction.score:.2f}")
                continue
            if file_mode and command == "box":
                prompt = argument.strip()
                if collect_box is None or (predict_crop if prompt else box_spatial) is None:
                    raise ValueError("Box prompting is unavailable.")
                box = collect_box(image, f"Crop prompt: {prompt}" if prompt else "SAM3 box prompt")
                if box is None:
                    continue
                left, top, right, bottom = box
                if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
                    raise ValueError("Choose a nonempty rectangle inside the image.")
                if prompt:
                    assert predict_crop is not None
                    box_candidates = [
                        replace(part, generator_prompt=part.generator_prompt or prompt)
                        for part in predict_in_crop(image, box, prompt, predict_crop)
                    ]
                else:
                    assert box_spatial is not None
                    prediction = box_spatial(box)
                    if prediction.mask.shape != blank.shape or prediction.mask.dtype != np.bool_:
                        raise ValueError("SAM3 must return a boolean full-image mask.")
                    box_candidates = [replace(prediction, generator_prompt=None)] if prediction.mask.any() else []
                added = append_candidates(box_candidates, generated=True)
                log(
                    key, "in_progress", action="box_candidate", prompt=prompt or None,
                    bounds=box, candidate_indices=added,
                )
                record("box_candidate")
                print(f"Created candidates {added}." if added else "No masks returned.")
                continue
            if command in {"erase-box", "fill-box"}:
                fill = command == "fill-box"
                action = command.replace("-", "_")
                edit = "filled in" if fill else "erased from"
                if collect_box is None:
                    raise ValueError("Interactive rectangle selection is unavailable.")
                target, _, tool_id = argument.partition(" ")
                if target == "tool":
                    row = find_tool(state, tool_id.strip())
                    source = assigned_candidate(row)
                    description = f"tool {row['Tool ID']}"
                else:
                    values = indices(argument)
                    if len(values) != 1:
                        raise ValueError(f"Use {command} INDEX or {command} tool TOOL_ID.")
                    index = values[0]
                    source = state.candidates[index]
                    description = f"candidate {index}"
                if not source.mask.any():
                    raise ValueError("Choose a nonempty mask.")
                rgb = image.convert("RGB")
                tint = Image.blend(rgb, Image.new("RGB", rgb.size, "#20e080"), 0.45)
                overlay = Image.composite(tint, rgb, Image.fromarray(source.mask))
                title = (
                    f"Fill pixels in {description}"
                    if fill else f"Erase pixels from {description}"
                )
                box = collect_box(overlay, title)
                if box is None:
                    continue
                left, top, right, bottom = box
                if not (
                    0 <= left < right <= image.width
                    and 0 <= top < bottom <= image.height
                ):
                    raise ValueError("Choose a nonempty rectangle inside the image.")
                mask = source.mask.copy()
                region = mask[top:bottom, left:right]
                changed = int(np.count_nonzero(region != fill))
                if not changed:
                    raise ValueError(
                        "The rectangle is already filled."
                        if fill else "The rectangle contains no selected-mask pixels."
                    )
                region[:] = fill
                if not mask.any():
                    raise ValueError("Erasing this rectangle would leave an empty mask.")
                (index,) = append_candidates(
                    [
                        replace(
                            source,
                            mask=mask,
                            prompt=f"candidate with box {edit} {description}",
                        )
                    ],
                    generated=True,
                )
                log(
                    key, "in_progress", action=action, source=description,
                    bounds=box, candidate_index=index,
                    added_pixels=changed if fill else 0,
                    removed_pixels=0 if fill else changed,
                )
                record(action)
                print(
                    f"Created candidate {index} with {changed} pixels {'added' if fill else 'removed'}. "
                    "Inspect and assign it with g."
                )
                continue
            if command == "refine" and argument.split(maxsplit=1)[:1] == ["candidate"]:
                _, _, rest = argument.partition(" ")
                index_text, _, override = rest.partition(" ")
                if not index_text:
                    raise ValueError("Use refine candidate INDEX [TEXT].")
                values = indices(index_text)
                if len(values) != 1:
                    raise ValueError("Refine one candidate at a time.")
                index = values[0]
                source_candidate = state.candidates[index]
                if not source_candidate.mask.any():
                    raise ValueError("Choose a nonempty candidate.")
                if refine is None:
                    raise ValueError("Crop refinement is unavailable.")
                prompt = override.strip() or source_candidate.generator_prompt
                if not prompt:
                    owner = next((
                        row for row in state.instances
                        if index in state.assignments.get(row["Instance ID"], [])
                    ), None)
                    if owner is None:
                        raise ValueError(f"Candidate {index} has no generator prompt. Use refine candidate {index} TEXT.")
                    prompt = canonical_tool_label(owner["Tool Name"], owner["Tool Class"], {})
                replacement, message = refine(source_candidate, prompt)
                added = []
                if replacement is not None:
                    if replacement.mask.shape != blank.shape or replacement.mask.dtype != np.bool_ or not replacement.mask.any():
                        raise ValueError("Refinement must return a nonempty boolean full-image mask.")
                    added = append_candidates([
                        replace(replacement, generator_prompt=replacement.generator_prompt or prompt)
                    ], generated=True)
                    print(f"Candidate {added[0]} refined from {index} | {prompt}")
                else:
                    print(f"Candidate {index}: {message}")
                log(
                    key, "in_progress", action="candidate_refinement", source_index=index,
                    prompt=prompt, candidate_indices=added, applied=bool(added), message=message,
                )
                record("candidate_refinement")
                continue
            if command in {"correct", "add", "box", "paint", "brush", "split", "own"}:
                if command == "box":
                    target, _, text = argument.partition(" ")
                    try:
                        numeric = bool([float(value) for value in text.split()])
                    except ValueError:
                        numeric = False
                    if not numeric:
                        row = find_tool(state, target)
                        ensure_editable(state, row)
                        if collect_box is None or predict_crop is None:
                            raise ValueError("Interactive crop prompting is unavailable.")
                        label = canonical_tool_label(row["Tool Name"], row["Tool Class"], {})
                        prompt = text.strip() or label
                        box = collect_box(image, f"Tool {target} — {label} | {prompt}")
                        if box is None:
                            continue
                        additions = predict_in_crop(image, box, prompt, predict_crop)
                        start = len(state.candidates)
                        state.candidates.extend(
                            replace(
                                candidate, identity=f"candidate-{start + index}",
                                generator_prompt=candidate.generator_prompt or prompt,
                            )
                            for index, candidate in enumerate(additions)
                        )
                        added = list(range(start, len(state.candidates)))
                        log(
                            key, "in_progress", action="box_text_prompt", tool_id=target,
                            prompt=prompt, bounds=box, candidate_indices=added,
                        )
                        if len(added) == 1:
                            assign_candidates(row, added)
                            print(f"Tool {target}: assigned crop candidate {added[0]}.")
                        elif added:
                            print(f"Crop prompt returned candidates {added}. Inspect them and assign the best one.")
                        else:
                            print("Crop prompt returned no masks; previous assignment retained.")
                        record("box_text_prompt")
                        continue
                apply_local_edit(
                    command, argument, state,
                    lambda row, raw: assigned_candidate(row, apply_order=not raw),
                    spatial, box_spatial,
                )
                inspect_pending = command == "own"
                record(command)
                continue
            if command == "discard":
                used = {index for values in state.assignments.values() for index in values}
                unused = (
                    set(range(len(state.candidates)))
                    - used - state.ignored - state.removed - state.excluded
                )
                if argument.strip() == "confirm":
                    state.excluded.update(unused)
                    record("discard_unused")
                elif not argument:
                    message = f"Unused proposals: {sorted(unused)}. Preview them, then use discard confirm (undoable)."
                    print(message)
                else:
                    raise ValueError("Use discard to preview or discard confirm to apply.")
                continue
            if command in {"q", "s", "r"}:
                record(command)
                decision = {"q": "quit", "s": "skipped", "r": "rejected"}[command]
                save_preview(decision)
                return ImageReview(
                    decision,
                    state.instances,
                    [],
                    [],
                )
            if command == "inspect":
                if argument or not (state.ownership or state.depth_order):
                    raise ValueError("Use inspect after setting a front-to-back order.")
                if file_mode:
                    assert saved_review is not None
                    print(f"Inspect {saved_review.directory / 'overview.png'} and the earlier revisions in history/.")
                    continue
                if inspect_order is None:
                    raise ValueError("Overlap inspection is unavailable in this reviewer.")
                inspect_pending = True
            elif command == "order":
                if argument.strip() == "reset":
                    for row in state.instances:
                        if not np.array_equal(
                            assigned_candidate(row).mask,
                            assigned_candidate(row, apply_order=False).mask,
                        ):
                            ensure_editable(state, row)
                    state.ordered.clear()
                    state.depth_order.clear()
                    state.ownership.clear()
                    record("reset_overlap_order")
                    continue
                if argument.strip() == "impossible":
                    record("incompatible_depth_order")
                    save_preview("rejected")
                    return ImageReview("rejected", state.instances, [], [])
                tool_ids = argument.replace(",", " ").split()
                by_tool = {
                    row["Tool ID"]: part
                    for row, part in zip(state.instances, raw_selected, strict=True)
                }
                if not tool_ids or len(set(tool_ids)) != len(tool_ids):
                    raise ValueError(
                        "List each Tool ID once, front to back: order TOOL_ID ..."
                    )
                if any(tool_id not in by_tool for tool_id in tool_ids):
                    raise ValueError(
                        "Unknown Tool ID in order. Use the declared physical Tool IDs."
                    )
                if any(not by_tool[tool_id].mask.any() for tool_id in tool_ids):
                    raise ValueError(
                        "Only tools with assigned visible masks can be ordered."
                    )
                missing = set(overlapping_tools) - set(tool_ids)
                if missing:
                    raise ValueError(
                        f"Include every overlapping tool in the order; missing: {', '.join(sorted(missing))}."
                    )
                if not overlap_pixels:
                    raise ValueError(
                        "No assigned instance masks overlap; ordering is unnecessary."
                    )
                resolved: dict[str, Candidate] = {}
                removed_pixels: dict[str, int] = {}
                occupied = blank.copy()
                for tool_id in tool_ids:
                    source = by_tool[tool_id]
                    mask = source.mask & ~occupied
                    if not mask.any():
                        raise ValueError(
                            f"Ordering would erase tool {tool_id}. Correct duplicate masks, change the order, "
                            f"or explicitly mark 'v {tool_id} occluded' if fully hidden. Previous order retained."
                        )
                    if source.identity in state.locked and not np.array_equal(
                        mask, assigned_candidate(find_tool(state, tool_id)).mask
                    ):
                        raise ValueError(
                            f"Ordering would change locked tool {tool_id}; unlock it first."
                        )
                    resolved[source.identity] = replace(source, mask=mask)
                    removed_pixels[tool_id] = int(
                        np.count_nonzero(source.mask & occupied)
                    )
                    occupied |= source.mask
                state.ordered = resolved
                state.ownership = {
                    identity: part.mask & overlap
                    for identity, part in resolved.items()
                }
                state.depth_order = tool_ids
                inspect_pending = True
                log(
                    key,
                    "in_progress",
                    action="overlap_order",
                    depth_order_tool_ids=list(state.depth_order),
                    depth_order_instance_ids=[
                        by_tool[tool_id].identity for tool_id in tool_ids
                    ],
                    overlap_pixels=overlap_pixels,
                    removed_pixels=removed_pixels,
                )
                print(
                    "Ordering applied to disputed pixels only. Inspect the preview before 'a'; unchanged crossing decisions survive edits."
                )
            elif command == "n":
                fields = shlex.split(argument)
                if len(fields) == 4:
                    tool_id, tool_class, name, confidence = fields
                    identity = stable_media_id("instance", f"{key}/{tool_id}")
                elif len(fields) == 5:
                    identity, tool_id, tool_class, name, confidence = fields
                else:
                    raise ValueError('Use: n TOOL_ID "CLASS" "NAME" CONFIDENCE.')
                row = {
                    "Image ID": key,
                    "Instance ID": identity,
                    "Tool ID": tool_id,
                    "Tool Class": normalize_label(tool_class),
                    "Tool Name": normalize_label(name),
                    "Confidence": confidence,
                }
                validate_instance_metadata([*state.instances, row])
                state.instances.append(row)
                log(key, "in_progress", action="declare", instance=row)
            elif command == "p" and argument:
                additions = predict(argument)
                added = append_candidates([
                    replace(
                        candidate,
                        generator_prompt=candidate.generator_prompt or argument,
                    )
                    for candidate in additions
                ])
                print(f"Prompt {argument!r}: candidates {added}." if file_mode else f"Prompt {argument!r} returned {len(added)} mask candidate(s).")
                log(
                    key,
                    "in_progress",
                    action="reprompt",
                    prompt=argument,
                    candidate_indices=added,
                )
            elif file_mode and command in {"merge", "subtract"}:
                if command == "merge":
                    if not argument.strip():
                        raise ValueError("Use merge 0,2 to combine at least two candidates.")
                    sources = indices(",".join(argument.replace(",", " ").split()))
                    if len(sources) < 2:
                        raise ValueError("Use merge 0,2 to combine at least two candidates.")
                    mask = np.logical_or.reduce([state.candidates[index].mask for index in sources])
                    prompt = f"candidate merge {','.join(map(str, sources))}"
                    score = max(state.candidates[index].score for index in sources)
                    generator = strongest_generator_prompt([state.candidates[index] for index in sources])
                else:
                    base, _, others = argument.partition(" ")
                    if not base or not others.strip():
                        raise ValueError("Use subtract BASE_INDEX OTHER_INDEX[,OTHER_INDEX...].")
                    bases = indices(base)
                    sources = indices(",".join(others.replace(",", " ").split()))
                    if len(bases) != 1 or bases[0] in sources:
                        raise ValueError("Use subtract BASE_INDEX OTHER_INDEX[,OTHER_INDEX...].")
                    source = state.candidates[bases[0]].mask
                    mask = source & ~np.logical_or.reduce([state.candidates[index].mask for index in sources])
                    if np.array_equal(mask, source):
                        raise ValueError("These candidates do not overlap; nothing was subtracted.")
                    prompt = f"candidate {bases[0]} minus candidates {','.join(map(str, sources))}"
                    score = state.candidates[bases[0]].score
                    generator = state.candidates[bases[0]].generator_prompt
                    sources = bases + sources
                if not mask.any():
                    raise ValueError("The resulting mask is empty.")
                index = len(state.candidates)
                state.candidates.append(Candidate(
                    mask, score, prompt, f"candidate-{index}", generator_prompt=generator,
                ))
                state.generated.add(index)
                log(key, "in_progress", action=command, source_indices=sources, candidate_index=index)
                record(command)
                print(f"Created candidate {index}.")
            elif command in {"draw", "subtract", "click", "polygon"}:
                parts = argument.split()
                if (
                    (command in {"draw", "polygon"} and len(parts) != 1)
                    or (command == "subtract" and len(parts) != 3)
                    or (
                        command == "click"
                        and (
                            len(parts) not in {1, 2}
                            or (
                                len(parts) == 2
                                and parts[1] not in {"reset", "new"}
                                and not parts[1].isdigit()
                            )
                        )
                    )
                ):
                    raise ValueError(
                        "Use draw TOOL_ID or subtract TOOL_ID BASE_INDEX OTHER_TOOL_ID[,OTHER_TOOL_ID...]; click TOOL_ID [new|INDEX|reset] or polygon TOOL_ID for SAM3 prompts."
                    )
                target_tool = parts[0]
                by_tool = {row["Tool ID"]: row for row in state.instances}
                if target_tool not in by_tool:
                    raise ValueError(
                        "Unknown Tool ID. Use an ID from the declared tools list."
                    )
                ensure_editable(state, by_tool[target_tool])
                target_instance = by_tool[target_tool]["Instance ID"]
                details: dict[str, object]
                click_prompt: ClickPrompt | None = None
                if command == "click":
                    if collect_points is None or spatial is None:
                        raise ValueError(
                            "SAM3 point prompting is unavailable in this reviewer."
                        )
                    option = parts[1] if len(parts) == 2 else ""
                    if option == "new":
                        click_prompt = ClickPrompt(target_instance, separate=True)
                    elif option.isdigit():
                        selected_index = indices(option)[0]
                        click_prompt = state.click_prompts.get(selected_index)
                        if (
                            click_prompt is None
                            or click_prompt.instance_id not in {"", target_instance}
                        ):
                            raise ValueError(
                                f"Candidate {selected_index} has no click prompt for tool {target_tool}."
                            )
                    else:
                        click_prompt = state.active_prompts.get(target_instance)
                        if click_prompt is None:
                            matching = [
                                state.click_prompts[index]
                                for index in state.assignments.get(target_instance, [])
                                if index in state.click_prompts
                                and state.click_prompts[index].instance_id in {"", target_instance}
                            ]
                            click_prompt = (
                                matching[-1]
                                if matching
                                else ClickPrompt(target_instance)
                            )
                        if option == "reset":
                            click_prompt = replace(click_prompt, points=[], seed=None)
                    edit_index = click_prompt.candidate_index
                    if edit_index is not None and any(
                        edit_index in assigned
                        for owner, assigned in state.assignments.items()
                        if owner != target_instance
                    ):
                        raise ValueError(
                            f"Candidate {edit_index} is assigned to another tool; clear that assignment before editing it."
                        )
                    context_candidate = (
                        state.candidates[edit_index]
                        if edit_index is not None
                        else assigned_candidate(by_tool[target_tool])
                    )
                    context = blank if option == "new" else context_candidate.mask
                    label = (
                        f"candidate {edit_index}"
                        if edit_index is not None
                        else "new prompt"
                    )
                    points = collect_points(
                        image,
                        context,
                        list(click_prompt.points),
                        f"Tool {target_tool} — {canonical_tool_label(by_tool[target_tool]['Tool Name'], by_tool[target_tool]['Tool Class'], {})} — {label}",
                    )
                    if points is None:
                        continue
                    click_prompt = replace(click_prompt, instance_id=target_instance, points=list(points))
                    click_prompt.points = list(points)
                    state.active_prompts[target_instance] = click_prompt
                    if edit_index is not None:
                        state.click_prompts[edit_index] = click_prompt
                    seed = click_prompt.seed
                    if seed is None and option not in {"new", "reset"} and context.any():
                        seed = context
                    prediction = spatial(points, seed)
                    if (
                        prediction.mask.shape != (image.height, image.width)
                        or prediction.mask.dtype != np.bool_
                    ):
                        raise ValueError("SAM3 must return a boolean full-image mask.")
                    derived = replace(
                        prediction,
                        generator_prompt=(context_candidate.generator_prompt if seed is not None else None),
                    )
                    details = {
                        "prompt_kind": "points",
                        "points": points,
                        "polygon_seed": click_prompt.seed is not None,
                        "revised_candidate": edit_index,
                        "new_portion": click_prompt.separate,
                    }
                elif command in {"draw", "polygon"}:
                    if command == "polygon" and spatial is None:
                        raise ValueError(
                            "SAM3 polygon prompting is unavailable in this reviewer."
                        )
                    if draw is None:
                        raise ValueError(
                            "Polygon drawing is unavailable in this reviewer."
                        )
                    source = assigned_candidate(by_tool[target_tool])
                    drawn = draw(
                        image,
                        source.mask.copy(),
                        f"Tool {target_tool} — {canonical_tool_label(by_tool[target_tool]['Tool Name'], by_tool[target_tool]['Tool Class'], {})}",
                    )
                    if drawn is None:
                        continue
                    if (
                        drawn.shape != (image.height, image.width)
                        or drawn.dtype != np.bool_
                    ):
                        raise ValueError(
                            "Drawing must return a boolean full-image mask."
                        )
                    derived = Candidate(
                        drawn,
                        1.0,
                        f"manually drawn tool {target_tool}",
                        f"candidate-{len(state.candidates)}",
                        generator_prompt=source.generator_prompt,
                    )
                    details = {"method": "polygon"}
                    if command == "polygon":
                        if not drawn.any():
                            raise ValueError(
                                "Draw a nonempty coarse polygon around the target tool first."
                            )
                        assert spatial is not None
                        click_prompt = ClickPrompt(target_instance, seed=drawn.copy())
                        state.active_prompts[target_instance] = click_prompt
                        prediction = spatial([], drawn)
                        if (
                            prediction.mask.shape != (image.height, image.width)
                            or prediction.mask.dtype != np.bool_
                        ):
                            raise ValueError(
                                "SAM3 must return a boolean full-image mask."
                            )
                        derived = replace(
                            prediction, identity=f"candidate-{len(state.candidates)}",
                            generator_prompt=source.generator_prompt,
                        )
                        details = {"prompt_kind": "polygon_mask"}
                else:
                    bases = indices(parts[1])
                    if len(bases) != 1:
                        raise ValueError(
                            "Choose exactly one combined candidate as BASE_INDEX."
                        )
                    source_index = bases[0]
                    removed_tools = list(dict.fromkeys(parts[2].split(",")))
                    if target_tool in removed_tools:
                        raise ValueError("Cannot subtract the target tool from itself.")
                    remainder = state.candidates[source_index].mask.copy()
                    for tool_id in removed_tools:
                        if tool_id not in by_tool:
                            raise ValueError(f"Unknown Tool ID {tool_id} to subtract.")
                        remove = assigned_candidate(by_tool[tool_id]).mask
                        if not remove.any():
                            raise ValueError(
                                f"Assign or draw a correct visible mask for tool {tool_id} before subtracting it."
                            )
                        remainder &= ~remove
                    if np.array_equal(remainder, state.candidates[source_index].mask):
                        raise ValueError(
                            "The selected masks do not overlap the combined candidate; nothing was subtracted."
                        )
                    derived = replace(
                        state.candidates[source_index],
                        mask=remainder,
                        identity=f"candidate-{len(state.candidates)}",
                        prompt=f"candidate {source_index} minus tools {','.join(removed_tools)}",
                    )
                    details = {
                        "source_index": source_index,
                        "source_candidate_id": state.candidates[source_index].identity,
                        "subtracted_tool_ids": removed_tools,
                    }
                for other in state.instances:
                    if other["Instance ID"] in state.locked:
                        derived = replace(
                            derived, mask=derived.mask & ~assigned_candidate(other).mask
                        )
                if not derived.mask.any():
                    raise ValueError(
                        "The resulting mask is empty; the tool was not assigned."
                    )
                state.before_edits[target_instance] = assigned_candidate(by_tool[target_tool])
                edit_index = (
                    click_prompt.candidate_index
                    if command == "click" and click_prompt is not None
                    else None
                )
                keep_parts = (
                    command == "click"
                    and click_prompt is not None
                    and (edit_index is not None or click_prompt.separate)
                )
                if edit_index is None:
                    new_index = len(state.candidates)
                    derived = replace(derived, identity=f"candidate-{new_index}")
                    state.candidates.append(derived)
                else:
                    new_index = edit_index
                    state.candidates[new_index] = replace(
                        derived, identity=state.candidates[new_index].identity
                    )
                if keep_parts:
                    state.assignments[target_instance] = sorted(
                        set(state.assignments.get(target_instance, [])) | {new_index}
                    )
                else:
                    state.excluded.update(
                        set(state.assignments.get(target_instance, [])) & state.generated
                    )
                    state.assignments[target_instance] = [new_index]
                state.excluded.discard(new_index)
                state.ignored.discard(new_index)
                state.generated.add(new_index)
                if click_prompt is not None:
                    click_prompt.candidate_index = new_index
                    state.click_prompts[new_index] = click_prompt
                else:
                    state.active_prompts.pop(target_instance, None)
                state.cleaned.pop(target_instance, None)
                state.refinements.pop(target_instance, None)
                if state.states.get(target_instance) not in {"clear", "partial", "severe"}:
                    state.states[target_instance] = "clear"
                log(
                    key,
                    "in_progress",
                    action=command,
                    tool_id=target_tool,
                    instance_id=target_instance,
                    candidate_index=new_index,
                    **details,
                )
                record(f"{command}_assignment")
                print(
                    f"Tool {target_tool}: {'updated' if edit_index is not None else 'assigned new'} candidate {new_index}. Inspect its colored pixels before accepting."
                )
                if command == "subtract":
                    print(
                        f"Combined candidate {source_index} is unchanged. Exclude it with 'x {source_index}' when no longer needed."
                    )
            elif command in {"clean", "unclean"}:
                target, _, options = argument.partition(" ")
                cleanup_row = next(
                    (row for row in state.instances if row["Tool ID"] == target), None
                )
                if cleanup_row is None:
                    raise ValueError("Use clean TOOL_ID [OP SIZE] or unclean TOOL_ID.")
                ensure_editable(state, cleanup_row)
                identity = cleanup_row["Instance ID"]
                if command == "unclean":
                    if options.strip():
                        raise ValueError("Use unclean TOOL_ID.")
                    state.cleaned.pop(identity, None)
                    record("undo_cleanup")
                    continue
                operation, size = parse_cleanup(options)
                source = assigned_candidate(cleanup_row)
                if not source.mask.any():
                    raise ValueError("Assign a visible mask before cleanup.")
                protected = blank.copy()
                for other in state.instances:
                    if other["Instance ID"] != identity:
                        protected |= assigned_candidate(other).mask
                for index in state.ignored:
                    protected |= state.candidates[index].mask
                result = clean_mask(source.mask, operation, size, protected=protected)
                if not result.any():
                    raise ValueError(
                        "Cleanup would erase the whole tool; previous mask retained. Try a smaller size."
                    )
                added = int(np.count_nonzero(result & ~source.mask))
                removed_pixels = int(np.count_nonzero(source.mask & ~result))
                state.cleaned[identity] = replace(source, mask=result)
                log(
                    key,
                    "in_progress",
                    action="cleanup",
                    tool_id=target,
                    instance_id=identity,
                    operation=operation,
                    size=size,
                    added_pixels=added,
                    removed_pixels=removed_pixels,
                )
                record("cleanup_assignment")
                print(
                    f"Tool {target}: cleanup added {added} and removed {removed_pixels} pixels. Inspect the preview; 'unclean {target}' undoes all cleanup for this tool."
                )
            elif command in {"refine", "restore"}:
                target, _, prompt_override = argument.partition(" ")
                targets = (
                    state.instances
                    if target == "all"
                    else [row for row in state.instances if row["Tool ID"] == target]
                )
                if not targets:
                    raise ValueError(f"Use {command} TOOL_ID or {command} all.")
                if target == "all" and prompt_override:
                    raise ValueError(
                        "Prompt overrides apply to one Tool ID, not all tools."
                    )
                if command == "refine" and refine is None:
                    raise ValueError("Crop refinement is unavailable in this reviewer.")
                if (
                    command == "refine"
                    and target != "all"
                    and not state.assignments.get(targets[0]["Instance ID"])
                ):
                    assignment = f"INDEX {target}" if file_mode else f"{target} INDEX"
                    raise ValueError(
                        f"Assign tool {target} a mask with 'g {assignment}' before refinement."
                    )
                for row in targets:
                    if row["Instance ID"] in state.locked:
                        if target == "all":
                            continue
                        ensure_editable(state, row)
                    identity = row["Instance ID"]
                    if command == "restore":
                        state.cleaned.pop(identity, None)
                        state.refinements.pop(identity, None)
                        print(
                            f"Tool {row['Tool ID']}: restored original assigned mask."
                        )
                    elif state.assignments.get(identity):
                        assert refine is not None
                        seed = assigned_candidate(row)
                        prompt = prompt_override.strip() or seed.generator_prompt or canonical_tool_label(
                            row["Tool Name"], row["Tool Class"], {}
                        )
                        replacement, message = refine(seed, prompt)
                        if replacement is not None:
                            if (
                                replacement.mask.shape != (image.height, image.width)
                                or not replacement.mask.any()
                            ):
                                raise ValueError(
                                    "Refinement must return a nonempty full-image mask."
                                )
                            state.cleaned.pop(identity, None)
                            state.refinements[identity] = replace(
                                replacement, identity=identity,
                                generator_prompt=replacement.generator_prompt or prompt,
                            )
                        print(f"Tool {row['Tool ID']}: {message}")
                        log(
                            key,
                            "in_progress",
                            action="crop_refinement",
                            tool_id=row["Tool ID"],
                            instance_id=identity,
                            prompt=prompt,
                            applied=replacement is not None,
                            message=message,
                        )
                    else:
                        print(
                            f"Tool {row['Tool ID']}: no visible mask assigned; skipped refinement."
                        )
                record(command)
            elif command in {"g", "u", "v"}:
                target, _, value = argument.partition(" ")
                if file_mode and command == "g":
                    if not target or not value.strip():
                        raise ValueError("Use g INDEX TOOL_ID.")
                    target, value = value.strip(), target
                target_row = next(
                    (row for row in state.instances if row["Tool ID"] == target), None
                )
                if target_row is None:
                    # Accept old commands while keeping Tool IDs the primary interface.
                    target_row = next(
                        (row for row in state.instances if row["Instance ID"] == target), None
                    )
                if target_row is None:
                    raise ValueError(
                        "Unknown Tool ID. Use an ID from the declared tools list."
                    )
                row = target_row
                identity = row["Instance ID"]
                ensure_editable(state, row)
                if command == "g":
                    if not value.strip():
                        assignment = f"0 {row['Tool ID']}" if file_mode else f"{row['Tool ID']} 0"
                        raise ValueError(
                            f"Provide a candidate number: g {assignment} (or 0,2 to group pieces)."
                        )
                    assign_candidates(row, indices(value))
                elif command == "u":
                    state.before_edits.pop(identity, None)
                    state.active_prompts.pop(identity, None)
                    state.cleaned.pop(identity, None)
                    state.refinements.pop(identity, None)
                    state.assignments.pop(identity, None)
                    state.states.pop(identity, None)
                else:
                    if value not in {
                        "clear",
                        "partial",
                        "severe",
                        "occluded",
                        "absent",
                    }:
                        raise ValueError("Invalid visibility state.")
                    state.states[identity] = value
                    if value in {"occluded", "absent"}:
                        state.before_edits.pop(identity, None)
                        state.active_prompts.pop(identity, None)
                        state.cleaned.pop(identity, None)
                        state.refinements.pop(identity, None)
                        state.assignments.pop(identity, None)
                record(
                    {
                        "g": "assign_fragments",
                        "u": "clear_assignment",
                        "v": "visibility",
                    }[command]
                )
            elif command == "remove":
                values = indices(argument)
                for row in state.instances:
                    if set(values) & set(state.assignments.get(row["Instance ID"], [])):
                        ensure_editable(state, row)
                cleared_tools = []
                for row in state.instances:
                    identity = row["Instance ID"]
                    if set(values) & set(state.assignments.get(identity, [])):
                        state.assignments.pop(identity, None)
                        state.states.pop(identity, None)
                        state.cleaned.pop(identity, None)
                        state.refinements.pop(identity, None)
                        state.active_prompts.pop(identity, None)
                        cleared_tools.append(row["Tool ID"])
                for index in values:
                    state.click_prompts.pop(index, None)
                for owner, saved_prompt in list(state.active_prompts.items()):
                    if saved_prompt.candidate_index in values:
                        state.active_prompts.pop(owner)
                state.removed.update(values)
                state.excluded.difference_update(values)
                state.ignored.difference_update(values)
                state.generated.difference_update(values)
                for index in values:
                    # Leave an empty slot so candidate numbers and colors never shift.
                    state.candidates[index] = replace(state.candidates[index], mask=blank)
                record("remove_candidates")
                print(
                    f"Removed candidates {values}; remaining candidate numbers are unchanged."
                )
                if cleared_tools:
                    print(
                        f"Cleared assignments for tools {', '.join(cleared_tools)}. Assign new masks before accepting."
                    )
            elif command in {"x", "i"}:
                values = indices(argument)
                if any(
                    set(values) & set(assigned) for assigned in state.assignments.values()
                ):
                    raise ValueError(
                        "Clear the tool assignment before excluding its candidates."
                    )
                state.excluded.difference_update(values)
                state.ignored.difference_update(values)
                (state.ignored if command == "i" else state.excluded).update(values)
                record("ignore" if command == "i" else "exclude")
            elif command in {"a", "e"}:
                if command == "e":
                    if state.locked:
                        raise ValueError("Unlock tools before marking the whole image absent.")
                    state.ownership.clear()
                    state.ordered.clear()
                    state.depth_order.clear()
                    state.active_prompts.clear()
                    state.click_prompts.clear()
                    state.cleaned.clear()
                    state.refinements.clear()
                    state.assignments.clear()
                    state.states = {row["Instance ID"]: "absent" for row in state.instances}
                    state.excluded.update(
                        set(range(len(state.candidates))) - state.ignored - state.removed
                    )
                validate_instance_metadata(state.instances)
                for row in state.instances:
                    identity = row["Instance ID"]
                    visibility = state.states.get(identity)
                    if visibility is None or (
                        visibility in {"clear", "partial", "severe"}
                        and not state.assignments.get(identity)
                    ):
                        if len(state.removed) == len(state.candidates):
                            raise ValueError(
                                f"Resolve tool {row['Tool ID']} before acceptance. No mask candidates "
                                f"are available; try 'p {row['Tool Class']}' or a more specific prompt. "
                                f"Use 'v {row['Tool ID']} absent' or 'v {row['Tool ID']} occluded' "
                                "only if the tool is absent or fully hidden."
                            )
                        assignment = f"INDEX {row['Tool ID']}" if file_mode else f"{row['Tool ID']} INDEX"
                        raise ValueError(
                            f"Resolve tool {row['Tool ID']} before acceptance. Assign its mask with "
                            f"'g {assignment}' (comma-separated indices combine pieces), "
                            f"or explicitly mark it 'v {row['Tool ID']} absent' or "
                            f"'v {row['Tool ID']} occluded' if appropriate."
                        )
                used = {index for values in state.assignments.values() for index in values}
                unresolved = (
                    set(range(len(state.candidates)))
                    - used - state.excluded - state.ignored - state.removed
                )
                if unresolved and not file_mode:
                    raise ValueError(
                        f"Assign, exclude, or ignore candidates {sorted(unresolved)}."
                    )
                selected = [assigned_candidate(row) for row in state.instances]
                if mask_overlap(np.stack([part.mask for part in selected])).any():
                    raise ValueError(
                        "Instance masks overlap. Correct boundaries or use 'order TOOL_ID ...' "
                        "from front to back, inspect the result, then 'a'. "
                        "Use 'order impossible' to reject incompatible arrangements."
                    )
                if unresolved:
                    state.excluded.update(unresolved)
                    print(f"Excluded unused candidates {sorted(unresolved)}.")
                record("resolved")
                save_preview("accepted")
                return ImageReview(
                    "accepted",
                    state.instances,
                    selected,
                    [state.candidates[index] for index in sorted(state.ignored)],
                    list(state.depth_order),
                )
            else:
                raise ValueError("Invalid review command.")
        except ValueError as error:
            state = decode_state(before)
            log(key, "in_progress", action="command_failed", command=response, message=str(error))
            print(error)
        except BaseException:
            state = decode_state(before)
            raise
        finally:
            if command not in {"undo", "redo", "reset"}:
                previous = decode_state(before)
                reconcile_ownership(previous)
                for row in state.instances:
                    identity = row["Instance ID"]
                    if identity not in state.locked & previous.locked:
                        continue
                    old_mask = assigned_candidate(row, review_state=previous).mask
                    if not np.array_equal(assigned_candidate(row).mask, old_mask):
                        state = previous
                        message = (
                            f"Edit would change locked tool {row['Tool ID']}; "
                            "unlock it first. Previous masks retained."
                        )
                        log(
                            key, "in_progress", action="command_failed",
                            command=response, message=message,
                        )
                        print(message)
                        break
            history.commit(state)
