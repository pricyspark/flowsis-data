from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from itertools import zip_longest
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image

from annotations import (
    CAPTURE_SESSION_FIELD,
    IMAGE_ID_FIELD,
    IMAGE_OBJECT_FIELDS,
    canonical_tool_label,
    extend_image_manifest,
    image_mask_path,
    is_background_image,
    load_taxonomy_aliases,
    normalize_label,
    normalize_tool_name,
    read_csv,
    stable_media_id,
    tool_metadata,
    write_csv,
    write_image_manifests,
    validate_instance_metadata,
)
from masks import mask2xywh, save_mask_bundle
from mask_cleanup import clean_mask, parse_cleanup
from image_review import Candidate, legacy_text_prompt, review_image_instances
from image_refinement import predict_box_in_crop, refine_tool
from image_ui import (
    candidate_color,
    collect_clicks,
    draw_tool_mask,
    read_review_command,
    select_region,
    show_overlap_review,
    show_tool_review,
)
from image_spatial import Sam3SpatialBackend
from image_sample_review import (
    SampleBackend,
    SampleImage,
    edit_single_tool,
    review_sample,
)
from image_review_state import ReviewHistory, state_path
from image_review_files import SavedImageReview, single_tool_references


class ReviewLog:
    """Append-only decisions; the latest decision for a key wins on resume."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.decisions: dict[str, dict[str, Any]] = {}
        self.resolved: dict[str, dict[str, Any]] = {}
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    record = json.loads(line)
                    self.decisions[str(record["key"])] = record
                    if record.get("action") == "resolved":
                        self.resolved[str(record["key"])] = record

    def completed(self, key: str) -> bool:
        return self.decisions.get(key, {}).get("decision") in {
            "accepted",
            "rejected",
        }

    def append(self, key: str, decision: str, **values: Any) -> None:
        record = {"key": key, "decision": decision, **values}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, sort_keys=True, default=str) + "\n")
            file.flush()
        self.decisions[key] = record
        if record.get("action") == "resolved":
            self.resolved[key] = record


def _as_numpy(value: Any) -> NDArray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def extract_candidates(
    output: Mapping[str, Any] | None,
    *,
    prompt: str,
    identity_prefix: str = "instance",
    keep_empty: bool = False,
) -> list[Candidate]:
    if output is None or output.get("masks") is None:
        return []
    masks = _as_numpy(output["masks"])
    if masks.ndim == 2:
        masks = masks[None]
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim != 3:
        raise ValueError(f"Expected candidate masks [N,H,W], got {masks.shape}.")
    scores_value = output.get("scores")
    scores = (
        np.ones(len(masks), dtype=np.float32)
        if scores_value is None
        else _as_numpy(scores_value).reshape(-1)
    )
    object_ids = output.get("object_ids")
    identities = (
        [f"{identity_prefix}-{index}" for index in range(len(masks))]
        if object_ids is None
        else [str(value) for value in _as_numpy(object_ids).reshape(-1).tolist()]
    )
    if len(scores) != len(masks) or len(identities) != len(masks):
        raise ValueError("SAM3 masks, scores, and identities must align.")
    return [
        Candidate(mask.astype(np.bool_, copy=False), float(score), prompt, identity, generator_prompt=prompt)
        for mask, score, identity in zip(masks, scores, identities, strict=True)
        if keep_empty or bool(mask.any())
    ]


def mask_iou(left: NDArray[np.bool_], right: NDArray[np.bool_]) -> float:
    intersection = np.count_nonzero(left & right)
    union = np.count_nonzero(left | right)
    return intersection / union if union else 0.0


def deduplicate_candidates(
    candidates: Iterable[Candidate], *, threshold: float = 0.9
) -> list[Candidate]:
    kept: list[Candidate] = []
    for candidate in sorted(
        candidates,
        key=lambda item: (item.identity.startswith("instance-"), item.score),
        reverse=True,
    ):
        if any(
            mask_iou(candidate.mask, existing.mask) >= threshold for existing in kept
        ):
            continue
        kept.append(candidate)
    return kept


def image_prompt(row: Mapping[str, str], style: str, aliases: Mapping[str, str]) -> str:
    tool_class = " ".join(row.get("Tool Class", "").strip().split())
    tool_name = normalize_tool_name(row.get("Tool Name", ""), aliases)
    if style == "tool-class":
        prompt = tool_class or tool_name
    elif style == "name-and-class":
        prompt = canonical_tool_label(tool_name, tool_class, aliases)
    else:
        raise ValueError(f"Unknown image prompt style {style!r}.")
    if not prompt:
        raise ValueError("An image row must have a Tool Class or Tool Name prompt.")
    return prompt


def image_prompts(
    instances: Sequence[Mapping[str, str]], style: str, aliases: Mapping[str, str]
) -> list[str]:
    """Include names when several tools share a class in this image."""
    classes = [
        " ".join(row.get("Tool Class", "").casefold().split()) for row in instances
    ]
    counts = Counter(classes)
    prompts = [
        image_prompt(
            row, "name-and-class" if counts[tool_class] > 1 else style, aliases
        )
        for row, tool_class in zip(instances, classes, strict=True)
    ]
    return list(dict.fromkeys(prompts))


def show_candidates(
    image: Image.Image,
    candidates: Sequence[Candidate],
    title: str,
    *,
    focus: bool = False,
) -> None:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 8))
    axis.imshow(image)
    boxes: list[list[int]] = []
    for index, candidate in enumerate(candidates):
        overlay = np.zeros((*candidate.mask.shape, 4), dtype=np.float32)
        overlay[candidate.mask] = (*candidate_color(index), 0.48)
        axis.imshow(overlay, interpolation="nearest")
        box = mask2xywh(candidate.mask)
        if box is not None:
            boxes.append(box)
            x, y, width, height = box
            axis.text(
                x,
                y,
                f"{index}: {candidate.prompt} {candidate.score:.2f}",
                color="white",
                bbox={"facecolor": "black", "alpha": 0.7},
            )
            axis.add_patch(
                plt.Rectangle(
                    (x, y), width, height, fill=False, color=candidate_color(index)
                )
            )
    if boxes and focus:
        left = min(box[0] for box in boxes)
        top = min(box[1] for box in boxes)
        right = max(box[0] + box[2] for box in boxes)
        bottom = max(box[1] + box[3] for box in boxes)
        padding = max(1, int(np.ceil(0.2 * max(right - left, bottom - top))))
        axis.set_xlim(
            max(0, left - padding) - 0.5,
            min(image.width, right + padding) - 0.5,
        )
        axis.set_ylim(
            min(image.height, bottom + padding) - 0.5,
            max(0, top - padding) - 0.5,
        )
    axis.set_title(title)
    axis.axis("off")
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.001)


def _parse_indices(text: str, count: int) -> list[int]:
    if not text.strip():
        return list(range(count))
    indices = sorted({int(value) for value in text.split(",")})
    if any(index < 0 or index >= count for index in indices):
        raise ValueError(f"Candidate index must be between 0 and {count - 1}.")
    return indices


def review_candidates(
    image: Image.Image,
    candidates: Sequence[Candidate],
    *,
    key: str,
    auto_accept: bool,
    allow_occluded: bool = False,
    review_log: ReviewLog | None = None,
    backend: SampleBackend | None = None,
    default_prompt: str = "",
    normalize_prompt: Callable[[str], str] = str,
) -> tuple[str, list[Candidate], list[Candidate], str | None, str]:
    """Return decision, selected/ignored candidates, new prompt, and visibility."""
    import matplotlib.pyplot as plt

    if auto_accept:
        if len(candidates) > 1:
            raise ValueError(
                "Multiple masks predicted for a single-tool image. "
                "Disable --auto-accept and choose one mask, or explicitly enable --merge-masks."
            )
        return "accepted", list(candidates), [], None, "clear"
    candidates = list(candidates)
    before_cleanup: dict[int, Candidate] = {}
    visibility = "clear"
    visibility_by_index = {index: "clear" for index in range(len(candidates))}
    ignored_indices: set[int] = set()
    while True:
        show_candidates(image, candidates, key, focus=True)
        print(f"Single-tool review: {len(candidates)} mask candidate(s).")
        if not candidates:
            print(
                "No masks predicted. Use 'p TEXT' to try another prompt, or 's' to skip."
            )
        elif len(candidates) > 1:
            print(
                "Multiple masks predicted. Inspect the numbered preview and choose one with 'a INDEX'."
            )
        print(
            "a [INDEX]=accept one mask, e=accept empty, r=reject, s=skip, "
            "p TEXT=re-prompt, i [0,2]=mark ignore regions, "
            "v STATE [0,2]=set visibility, "
            "clean [INDEX] [OP SIZE]=optional cleanup, unclean [INDEX]=undo cleanup, "
            + ("click; box [TEXT]; refine [TEXT]; " if backend is not None else "")
            + ("o [0,2]=retain occluded tracks, " if allow_occluded else "")
            + "q=quit"
        )
        response = read_review_command("review> ").strip()
        plt.close("all")
        command, _, argument = response.partition(" ")
        try:
            if backend is not None and command in {"click", "box", "refine"}:
                current = [
                    replace(candidate, visibility=visibility_by_index[index])
                    for index, candidate in enumerate(candidates)
                    if index not in ignored_indices and candidate.mask.any()
                ]
                replacement = edit_single_tool(
                    image,
                    command,
                    argument.strip(),
                    current,
                    backend,
                    default_prompt=default_prompt,
                    normalize_prompt=normalize_prompt,
                )
                if replacement is not None:
                    candidates = replacement
                    before_cleanup.clear()
                    ignored_indices.clear()
                    visibility_by_index = {
                        index: candidate.visibility
                        for index, candidate in enumerate(candidates)
                    }
                continue
            if command in {"clean", "unclean"}:
                parts = argument.split()
                if parts and parts[0].isdigit():
                    index = _parse_indices(parts.pop(0), len(candidates))[0]
                elif len(candidates) == 1:
                    index = 0
                else:
                    raise ValueError(
                        "Choose a candidate: clean INDEX [OP SIZE] or unclean INDEX."
                    )
                if command == "unclean":
                    if parts:
                        raise ValueError("Use unclean [INDEX].")
                    if index in before_cleanup:
                        candidates[index] = before_cleanup.pop(index)
                    if review_log is not None:
                        review_log.append(
                            key,
                            "in_progress",
                            action="undo_cleanup",
                            candidate_index=index,
                        )
                    continue
                operation, size = parse_cleanup(" ".join(parts))
                source = candidates[index]
                if not source.mask.any():
                    raise ValueError("Select a nonempty mask before cleanup.")
                protected = np.zeros_like(source.mask)
                for ignored_index in ignored_indices - {index}:
                    protected |= candidates[ignored_index].mask
                result = clean_mask(source.mask, operation, size, protected=protected)
                if not result.any():
                    raise ValueError(
                        "Cleanup would erase the whole tool; previous mask retained. Try a smaller size."
                    )
                before_cleanup.setdefault(index, source)
                candidates[index] = replace(source, mask=result)
                added = int(np.count_nonzero(result & ~source.mask))
                removed_pixels = int(np.count_nonzero(source.mask & ~result))
                if review_log is not None:
                    review_log.append(
                        key,
                        "in_progress",
                        action="cleanup",
                        candidate_index=index,
                        operation=operation,
                        size=size,
                        added_pixels=added,
                        removed_pixels=removed_pixels,
                    )
                print(
                    f"Candidate {index}: cleanup added {added} and removed {removed_pixels} pixels. Inspect the preview; 'unclean {index}' undoes all cleanup."
                )
                continue
            if command == "a":
                if not argument.strip() and len(candidates) > 1:
                    raise ValueError(
                        "Choose one mask with 'a INDEX'; masks are not merged by default."
                    )
                accepted_indices = (
                    set(_parse_indices(argument, len(candidates))) - ignored_indices
                )
                if len(accepted_indices) != 1:
                    raise ValueError(
                        "Accept exactly one mask. Use 'p TEXT' to try another prompt, "
                        "'s' to skip, or 'e' only for an empty image."
                    )
                if not candidates[next(iter(accepted_indices))].mask.any():
                    raise ValueError(
                        "The selected mask is empty. Try another prompt or skip this image."
                    )
                return (
                    "accepted",
                    [
                        replace(
                            candidates[index],
                            visibility=visibility_by_index[index],
                        )
                        for index in sorted(accepted_indices)
                    ],
                    [candidates[index] for index in sorted(ignored_indices)],
                    None,
                    visibility,
                )
            if command == "e":
                return (
                    "accepted",
                    [],
                    [candidates[index] for index in sorted(ignored_indices)],
                    None,
                    visibility,
                )
            if command == "i":
                ignored_indices = set(_parse_indices(argument, len(candidates)))
                if review_log is not None:
                    review_log.append(
                        key,
                        "in_progress",
                        action="ignore",
                        indices=sorted(ignored_indices),
                    )
                continue
            if command == "o" and allow_occluded:
                selected = [
                    replace(candidates[index], visibility="occluded")
                    for index in _parse_indices(argument, len(candidates))
                ]
                return "accepted", selected, [], None, "occluded"
            if command == "r":
                return "rejected", [], [], None, visibility
            if command == "s":
                return "skipped", [], [], None, visibility
            if command == "p" and argument:
                if review_log is not None:
                    review_log.append(
                        key, "in_progress", action="reprompt", prompt=argument
                    )
                return "reprompt", [], [], argument, visibility
            if command == "v":
                state, _, indices_text = argument.partition(" ")
                if state not in {"clear", "partial", "severe"}:
                    raise ValueError("Visibility must be clear, partial, or severe.")
                indices = _parse_indices(indices_text, len(candidates))
                for index in indices:
                    visibility_by_index[index] = state
                visibility = state
                if review_log is not None:
                    review_log.append(
                        key,
                        "in_progress",
                        action="visibility",
                        visibility=state,
                        indices=indices,
                    )
                continue
            if command == "q":
                return "quit", [], [], None, visibility
        except ValueError as error:
            print(error)
            continue
        print("Invalid review command.")


def merge_candidates(candidates: list[Candidate]) -> list[Candidate]:
    """Union one prompt's tool fragments, keeping the strongest candidate's metadata."""
    if len(candidates) < 2:
        return candidates
    strongest = max(candidates, key=lambda candidate: candidate.score)
    return [
        replace(
            strongest,
            mask=np.logical_or.reduce([candidate.mask for candidate in candidates]),
        )
    ]


class Sam3ImageBackend:
    def __init__(
        self,
        model_name: str,
        device: torch.device,
        threshold: float,
        *,
        refine_crop: bool = True,
        single_tool: bool = False,
    ) -> None:
        from transformers import Sam3Model, Sam3Processor

        self.model_name = model_name
        self.model = Sam3Model.from_pretrained(model_name).to(device).eval()
        self.processor = Sam3Processor.from_pretrained(model_name)
        self.device = device
        self.threshold = threshold
        self.refine_crop = refine_crop
        self.single_tool = single_tool
        self._spatial_backend: Sam3SpatialBackend | None = None
        self._spatial_active = False

    def spatial(
        self,
        image: Image.Image,
        points: list[tuple[float, float, int]],
        seed: NDArray[np.bool_] | None = None,
        *,
        box: tuple[float, float, float, float] | None = None,
    ) -> Candidate:
        if not self._spatial_active:
            # Keep only one large image encoder on the accelerator at a time.
            self.model.to("cpu")
            self._spatial_active = True
        if self._spatial_backend is None:
            self._spatial_backend = Sam3SpatialBackend(self.model_name, self.device)
        spatial_backend = self._spatial_backend
        if box is not None and not points and seed is None:
            return predict_box_in_crop(
                image,
                box,
                lambda crop, local_box: spatial_backend.segment(crop, [], box=local_box),
            )
        return spatial_backend.segment(image, points, seed, box=box)

    def predict(
        self, images: Sequence[Image.Image], prompts: Sequence[str]
    ) -> list[list[Candidate]]:
        if self._spatial_active:
            assert self._spatial_backend is not None
            self._spatial_backend.offload()
            self.model.to(self.device)
            self._spatial_active = False
        candidates = self._predict(images, prompts)
        if self.single_tool:
            candidates = [merge_candidates(result) for result in candidates]
        if not self.refine_crop:
            return candidates

        crops: list[Image.Image] = []
        crop_prompts: list[str] = []
        regions: list[tuple[int, int, int, int, int]] = []
        for index, (image, prompt, initial) in enumerate(
            zip(images, prompts, candidates, strict=True)
        ):
            if len(initial) != 1:
                continue
            box = mask2xywh(initial[0].mask)
            if box is None:
                continue
            x, y, width, height = box
            padding = max(1, int(np.ceil(0.2 * max(width, height))))
            left, top = max(0, x - padding), max(0, y - padding)
            right = min(image.width, x + width + padding)
            bottom = min(image.height, y + height + padding)
            if (left, top, right, bottom) == (0, 0, image.width, image.height):
                continue
            crops.append(image.crop((left, top, right, bottom)))
            crop_prompts.append(prompt)
            regions.append((index, left, top, right, bottom))

        if not crops:
            return candidates
        refined = self._predict(crops, crop_prompts)
        if self.single_tool:
            refined = [merge_candidates(result) for result in refined]
        for (index, left, top, right, bottom), result in zip(
            regions, refined, strict=True
        ):
            result = deduplicate_candidates(result)
            if len(result) != 1:
                continue
            candidate = result[0]
            mask = candidate.mask
            image = images[index]
            if (
                (left > 0 and mask[:, 0].any())
                or (top > 0 and mask[0, :].any())
                or (right < image.width and mask[:, -1].any())
                or (bottom < image.height and mask[-1, :].any())
            ):
                # A mask touching an interior crop edge may cut off the tool.
                continue
            full_mask = np.zeros((image.height, image.width), dtype=np.bool_)
            full_mask[top:bottom, left:right] = mask
            original = candidates[index][0]
            candidates[index] = [
                replace(candidate, mask=full_mask, identity=original.identity)
            ]
        return candidates

    @torch.inference_mode()
    def _predict(
        self, images: Sequence[Image.Image], prompts: Sequence[str]
    ) -> list[list[Candidate]]:
        inputs = self.processor(
            images=list(images), text=list(prompts), return_tensors="pt"
        ).to(self.device)
        outputs = self.model(**inputs)
        results = self.processor.post_process_instance_segmentation(
            outputs,
            threshold=self.threshold,
            mask_threshold=0.5,
            target_sizes=inputs["original_sizes"].tolist(),
        )
        return [
            extract_candidates(result, prompt=prompt)
            for result, prompt in zip(results, prompts, strict=True)
        ]


def _visibility_flags(visibility: str) -> dict[str, str]:
    severe = visibility == "severe"
    visible = visibility not in {"occluded", "absent"}
    return {
        "Visibility": visibility,
        "Reviewed": "TRUE",
        "Annotation Complete": "TRUE",
        "Mask Valid": str(visible).upper(),
        "Class Valid": str(visible and not severe).upper(),
        "Base Valid": str(visible and not severe).upper(),
        "Visible": str(visible).upper(),
        "Annotation Confidence": "1.0",
    }


def _replace_scope(
    rows: list[dict[str, object]],
    replacements: list[dict[str, object]],
    *,
    scope: Mapping[str, object],
) -> list[dict[str, object]]:
    retained = [
        row
        for row in rows
        if not all(str(row.get(key, "")) == str(value) for key, value in scope.items())
    ]
    return retained + replacements


def resolved_image_rows(
    instances: Sequence[Mapping[str, str]],
    selected: Sequence[Candidate],
    mask_path: Path,
) -> list[dict[str, object]]:
    """Produce rows and bundle indices from explicitly resolved tool identities."""
    validate_instance_metadata(instances)
    by_id = {candidate.identity: candidate for candidate in selected}
    if len(by_id) != len(selected) or set(by_id) != {
        row["Instance ID"] for row in instances
    }:
        raise ValueError(
            "Every declared instance must have exactly one resolved annotation."
        )
    rows = []
    indices = {
        candidate.identity: index
        for index, candidate in enumerate(
            candidate for candidate in selected if candidate.mask.any()
        )
    }
    for source in instances:
        candidate = by_id[source["Instance ID"]]
        box = mask2xywh(candidate.mask)
        if candidate.visibility not in {
            "clear",
            "partial",
            "severe",
            "occluded",
            "absent",
        }:
            raise ValueError("Invalid resolved visibility.")
        visible = candidate.visibility in {"clear", "partial", "severe"}
        if visible != (box is not None):
            raise ValueError(
                "Visible tools require masks; absent or occluded tools require empty masks."
            )
        row: dict[str, object] = {
            field: source.get(field, "") for field in IMAGE_OBJECT_FIELDS
        }
        row.update(
            {
                "BBox X": box[0] if box else "",
                "BBox Y": box[1] if box else "",
                "BBox Width": box[2] if box else "",
                "BBox Height": box[3] if box else "",
                "Mask Path": str(mask_path) if visible else "",
                "Mask Index": indices[candidate.identity] if visible else -1,
                **_visibility_flags(candidate.visibility),
            }
        )
        if not visible:
            # The existing training builder consumes Reviewed mask rows only.
            # Retain resolution and identity without presenting a positive annotation.
            row["Reviewed"] = "FALSE"
        rows.append(row)
    return rows


def image_review_batches(
    queue: Sequence[dict[str, str]],
    sources: Mapping[str, Sequence[Mapping[str, str]]],
    batch_size: int,
) -> list[tuple[str | None, list[dict[str, str]]]]:
    """Keep assigned single-tool samples intact; batch other images as before."""
    samples: dict[str, list[dict[str, str]]] = {}
    for row in queue:
        sample_id = row.get("Sample ID", "").strip()
        if sample_id and len(sources[row[IMAGE_ID_FIELD]]) == 1:
            samples.setdefault(sample_id, []).append(row)
    batches: list[tuple[str | None, list[dict[str, str]]]] = []
    pending: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in queue:
        sample_id = row.get("Sample ID", "").strip()
        if sample_id in samples and len(sources[row[IMAGE_ID_FIELD]]) == 1:
            if sample_id in seen:
                continue
            if pending:
                batches.append((None, pending))
                pending = []
            batches.append((sample_id, samples[sample_id]))
            seen.add(sample_id)
        else:
            pending.append(row)
            if len(pending) == batch_size:
                batches.append((None, pending))
                pending = []
    if pending:
        batches.append((None, pending))
    return batches


def spread_multi_tool_samples(
    queue: Sequence[dict[str, str]],
    rows: Sequence[Mapping[str, str]],
    sources: Mapping[str, Sequence[Mapping[str, str]]],
    review: ReviewLog,
) -> list[dict[str, str]]:
    """Take one pending image per setup per pass, starting with least-reviewed setups."""
    def sample_key(row: Mapping[str, str]) -> tuple[str, str]:
        sample = row.get("Sample ID", "").strip()
        return ("sample", sample) if sample else ("image", row[IMAGE_ID_FIELD])

    accepted = Counter(
        sample_key(row)
        for row in rows
        if len(sources.get(row[IMAGE_ID_FIELD], [])) > 1
        and review.decisions.get(row[IMAGE_ID_FIELD], {}).get("decision") == "accepted"
    )
    groups: dict[bool, dict[tuple[str, str], list[dict[str, str]]]] = {}
    for row in queue:
        if len(sources[row[IMAGE_ID_FIELD]]) > 1:
            skipped = review.decisions.get(row[IMAGE_ID_FIELD], {}).get("decision") == "skipped"
            groups.setdefault(skipped, {}).setdefault(sample_key(row), []).append(row)

    reordered = []
    for samples in groups.values():
        ordered = sorted(samples, key=lambda sample: accepted[sample])
        for round_rows in zip_longest(*(samples[sample] for sample in ordered)):
            reordered.extend(row for row in round_rows if row is not None)
    multi = iter(reordered)
    return [
        next(multi) if len(sources[row[IMAGE_ID_FIELD]]) > 1 else row
        for row in queue
    ]


def successful_sample_prompts(
    rows: Sequence[Mapping[str, str]], review: ReviewLog
) -> dict[str, list[str]]:
    prompts: dict[str, list[str]] = {}
    for row in rows:
        sample_id = row.get("Sample ID", "")
        key = row[IMAGE_ID_FIELD]
        if not sample_id or review.decisions.get(key, {}).get("decision") != "accepted":
            continue
        resolved = review.resolved.get(key, {})
        texts = [
            item.get("generator_prompt", legacy_text_prompt(item["prompt"]))
            for fragments in resolved.get("assignments", {}).values()
            for item in fragments
        ]
        texts.extend(
            item.get("generator_prompt", legacy_text_prompt(item["prompt"]))
            for item in resolved.get("refinements", {}).values()
        )
        texts.append(legacy_text_prompt(review.decisions[key].get("prompt", "")))
        for text in texts:
            if text:
                if text not in prompts.setdefault(sample_id, []):
                    prompts[sample_id].append(text)
    return prompts


def review_fingerprint(
    image: Image.Image,
    instances: Sequence[Mapping[str, str]],
    args: argparse.Namespace,
) -> str:
    digest = hashlib.sha256(np.asarray(image).tobytes())
    metadata = {
        "shape": image.size,
        "model": args.model,
        "threshold": args.threshold,
        "prompt_mode": args.image_prompt,
        "discovery_prompts": args.discovery_prompt,
        "canonical_prompts": args.canonical_prompt,
        "instances": [
            {
                field: row.get(field, "")
                for field in (
                    IMAGE_ID_FIELD, "Instance ID", "Tool ID", "Tool Name",
                    "Tool Class", "Confidence",
                )
            }
            for row in instances
        ],
    }
    digest.update(json.dumps(metadata, sort_keys=True).encode())
    return digest.hexdigest()


def review_background_images(
    queue: Sequence[Mapping[str, str]], root: Path, mask_dir: Path, review: ReviewLog
) -> None:
    import matplotlib.pyplot as plt

    decisions = {"e": "accepted", "r": "rejected", "s": "skipped"}
    for row in queue:
        filepath = row["Filepath"]
        with Image.open(root / filepath) as source:
            image = source.convert("RGB")
        try:
            show_candidates(image, [], filepath)
            while True:
                command = read_review_command(
                    "e=accept empty, r=reject, s=skip, q=quit > "
                ).strip()
                if command == "q":
                    return
                if command in decisions:
                    break
                print("Choose e, r, s, or q.")
        except EOFError:
            return
        finally:
            plt.close("all")
        if command == "e":
            save_mask_bundle(
                image_mask_path(mask_dir, filepath),
                np.zeros((0, image.height, image.width), dtype=np.bool_),
                [],
            )
        review.append(row[IMAGE_ID_FIELD], decisions[command])


def annotate_images(args: argparse.Namespace) -> None:
    manifest = extend_image_manifest(args.manifest)
    rows = read_csv(manifest)
    mask_paths = [image_mask_path(args.mask_dir, row["Filepath"]) for row in rows]
    if len(set(mask_paths)) != len(mask_paths):
        raise ValueError("Image filenames map to duplicate mask paths.")
    object_rows: list[dict[str, object]] = (
        list(read_csv(args.object_manifest)) if args.object_manifest.is_file() else []
    )
    sources: dict[str, list[dict[str, str]]] = {}
    for obj in object_rows:
        sources.setdefault(str(obj[IMAGE_ID_FIELD]), []).append(
            {field: str(value) for field, value in obj.items()}
        )
    tool_ids = set(args.tool_id)
    sample_ids = set(args.sample_id)
    targets = []
    for row in rows:
        if is_background_image(row["Filepath"]) != args.background:
            continue
        instances = sources.get(row[IMAGE_ID_FIELD], [])
        if args.multi_tool and len(instances) <= 1:
            continue
        if args.single_tool and len(instances) != 1:
            continue
        if tool_ids and not any(obj["Tool ID"] in tool_ids for obj in instances):
            continue
        if sample_ids and row.get("Sample ID") not in sample_ids:
            continue
        targets.append(row)
    review = ReviewLog(args.review_log)
    for row in targets:
        instances = sources.get(row[IMAGE_ID_FIELD], [])
        if args.background:
            if instances:
                raise ValueError(f"Background image has declared tools: {row['Filepath']}")
            continue
        if review.completed(row[IMAGE_ID_FIELD]):
            continue
        if not instances:
            raise ValueError(
                f"{row['Filepath']} has no declared instances. Run prepare_manifests.py or annotate.py declare."
            )
        validate_instance_metadata(instances)
        if len(instances) > 1 and args.merge_masks:
            raise ValueError(
                f"{row['Filepath']}: --merge-masks cannot merge multiple declared tools."
            )
        if len(instances) > 1 and args.auto_accept:
            raise ValueError(
                "Multi-tool images require explicit review; --auto-accept cannot assign identities."
            )
    root = manifest.parent
    aliases = load_taxonomy_aliases(args.aliases_json)
    missing = [
        row["Filepath"] for row in targets if not (root / row["Filepath"]).is_file()
    ]
    if missing:
        print(
            f"Skipping {len(missing)} manifest images that are not present below {root}."
        )
    queue = [
        row
        for row in targets
        if not review.completed(row[IMAGE_ID_FIELD])
        and (root / row["Filepath"]).is_file()
    ]
    queue.sort(
        key=lambda row: (
            review.decisions.get(row[IMAGE_ID_FIELD], {}).get("decision") == "skipped"
        )
        != args.skipped_first
    )
    if args.sample_order == "spread" and not args.background:
        queue = spread_multi_tool_samples(queue, rows, sources, review)
    if not queue:
        kind = ""
        if args.background:
            kind = "background "
        elif args.multi_tool:
            kind = "multi-tool "
        elif args.single_tool:
            kind = "single-tool "
        print(f"No unfinished {kind}images available for review.")
        return
    if args.background:
        review_background_images(queue, root, args.mask_dir, review)
        return
    reference_for = single_tool_references(root, rows, sources) if args.file_review else None
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    backend = Sam3ImageBackend(
        args.model,
        device,
        args.threshold,
        refine_crop=args.refine_crop,
        single_tool=args.merge_masks,
    )
    for sample_id, pending in image_review_batches(queue, sources, args.batch_size):
        images = [Image.open(root / row["Filepath"]).convert("RGB") for row in pending]
        inherited_prompts = successful_sample_prompts(rows, review)
        prompt_lists = []
        for row in pending:
            prompt_lists.append(
                list(
                    dict.fromkeys(
                        image_prompts(
                            sources[row[IMAGE_ID_FIELD]], args.image_prompt, aliases
                        )
                        + (
                            inherited_prompts.get(row.get("Sample ID", ""), [])
                            if len(sources[row[IMAGE_ID_FIELD]]) > 1
                            else []
                        )
                        + [
                            normalize_tool_name(prompt, aliases)
                            for prompt in [
                                *(args.discovery_prompt or []),
                                *(args.canonical_prompt or []),
                            ]
                        ]
                    )
                )
            )
        # A mixed batch also keeps single-tool candidates unchanged for review.
        multi_batch = any(len(sources[row[IMAGE_ID_FIELD]]) > 1 for row in pending)
        original_refine = getattr(backend, "refine_crop", args.refine_crop)
        if multi_batch:
            backend.refine_crop = False
        histories: dict[str, ReviewHistory] = {}
        fresh_indices = []
        for index, (row, image) in enumerate(zip(pending, images, strict=True)):
            key = row[IMAGE_ID_FIELD]
            if len(sources[key]) > 1:
                histories[key] = ReviewHistory(
                    state_path(args.review_log, key),
                    review_fingerprint(image, sources[key], args),
                )
            if key not in histories or histories[key].current is None:
                fresh_indices.append(index)
            else:
                print(
                    f"Restoring saved multi-tool review for {row['Filepath']} "
                    "(reset restores initial predictions)."
                )
        predicted: list[list[Candidate]] = [[] for _ in images]
        for offset in range(0, len(fresh_indices), args.batch_size):
            indices = fresh_indices[offset : offset + args.batch_size]
            results = backend.predict(
                [images[index] for index in indices],
                [prompt_lists[index][0] for index in indices],
            )
            for index, result in zip(indices, results, strict=True):
                predicted[index] = result
        for index in fresh_indices:
            for prompt in prompt_lists[index][1:]:
                predicted[index].extend(backend.predict([images[index]], [prompt])[0])
        sample_images = [
            SampleImage(image, row["Filepath"], candidates, prompts[0])
            for row, image, candidates, prompts in zip(
                pending, images, predicted, prompt_lists, strict=True
            )
        ]
        quit_sample = False
        if sample_id is not None and not args.auto_accept:
            quit_sample = review_sample(
                sample_images,
                sample_id,
                backend,
                normalize_prompt=lambda text: normalize_tool_name(text, aliases),
                batch_size=args.batch_size,
            )
        for row, image, initial, prompts, sample_image in zip(
            pending, images, predicted, prompt_lists, sample_images, strict=True
        ):
            key = row[IMAGE_ID_FIELD]
            instances = sources[key]
            active_prompt = prompts[0]
            candidates = [
                replace(candidate, identity=f"candidate-{index}")
                for index, candidate in enumerate(initial)
            ]
            explicit = len(instances) > 1
            print(
                f"\nReviewing {row['Filepath']} ({key}); prompts: {', '.join(prompts)}"
            )
            if not explicit:
                tool = instances[0]
                print(
                    f"Tool {tool['Tool ID']} | {tool['Tool Class']} | {tool['Tool Name']}"
                )
            grouped_review = sample_id is not None and not args.auto_accept
            if grouped_review:
                if sample_image.decision == "pending":
                    continue
                decision = sample_image.decision
                selected = sample_image.selected
                ignored = [
                    sample_image.candidates[index]
                    for index in sorted(sample_image.ignored)
                ]
                active_prompt = sample_image.prompt
            while not explicit and not grouped_review:
                decision, selected, ignored, replacement_prompt, _ = review_candidates(
                    image,
                    candidates,
                    key=key,
                    auto_accept=args.auto_accept,
                    review_log=review,
                    backend=backend,
                    default_prompt=prompts[0],
                    normalize_prompt=lambda text: normalize_tool_name(text, aliases),
                )
                if decision != "reprompt":
                    break
                assert replacement_prompt is not None
                active_prompt = normalize_tool_name(replacement_prompt, aliases)
                candidates = backend.predict([image], [active_prompt])[0]
            if explicit:
                if args.auto_accept:
                    raise ValueError(
                        "Ambiguous candidates require explicit assignment; disable --auto-accept."
                    )
                duplicate_pairs = []
                for left in range(len(candidates)):
                    for right in range(left + 1, len(candidates)):
                        iou = mask_iou(candidates[left].mask, candidates[right].mask)
                        if iou >= 0.9:
                            duplicate_pairs.append(f"{left}/{right} ({iou:.0%})")
                if duplicate_pairs:
                    if args.file_review:
                        print("Similar candidates (IoU): " + ", ".join(duplicate_pairs))
                    else:
                        print(
                            "Nearly identical mask candidates (intersection over union): "
                            + ", ".join(duplicate_pairs)
                            + ".\nInspect whether these cover one tool or a combined region. "
                            "All candidates are available for assignment; exclude unused alternatives with x INDEX."
                        )
                # Reprompting appends candidates without replacing assigned fragments.
                backend.refine_crop = False
                saved_review = (
                    SavedImageReview(
                        args.review_preview_dir / Path(row["Filepath"]).with_suffix(""),
                        image,
                        f"{row['Filepath']} ({key})",
                        prompts,
                        reference_for=reference_for,
                    )
                    if args.file_review else None
                )
                result = review_image_instances(
                    image,
                    candidates,
                    instances,
                    key=key,
                    show=show_candidates,
                    show_tools=show_tool_review,
                    saved_review=saved_review,
                    history=histories[key],
                    box_spatial=lambda box: backend.spatial(image, [], box=box),
                    collect_box=select_region,
                    predict_crop=lambda crop, text: backend.predict(
                        [crop], [normalize_tool_name(text, aliases)]
                    )[0],
                    inspect_order=show_overlap_review,
                    draw=draw_tool_mask,
                    collect_points=collect_clicks,
                    spatial=lambda points, seed: backend.spatial(image, points, seed),
                    refine=lambda seed, prompt: refine_tool(
                        image,
                        seed,
                        normalize_tool_name(prompt, aliases),
                        lambda crop, text: backend.predict([crop], [text])[0],
                    ),
                    predict=lambda prompt: backend.predict(
                        [image], [normalize_tool_name(prompt, aliases)]
                    )[0],
                    log=review.append,
                )
                decision, selected, ignored = (
                    result.decision,
                    result.selected,
                    result.ignored,
                )
                instances = result.instances
            elif decision == "accepted" and selected:
                active_prompt = selected[0].prompt
                selected = [replace(selected[0], identity=instances[0]["Instance ID"])]
            backend.refine_crop = False if multi_batch else original_refine
            if decision == "quit":
                return
            if decision == "accepted":
                mask_path = image_mask_path(args.mask_dir, row["Filepath"])
                normalized = [
                    {
                        **source,
                        "Tool Class": normalize_label(source["Tool Class"]),
                        "Tool Name": normalize_label(
                            normalize_tool_name(source["Tool Name"], aliases)
                        ),
                    }
                    for source in instances
                ]
                if explicit or selected:
                    replacements = resolved_image_rows(
                        normalized,
                        selected,
                        mask_path.resolve().relative_to(manifest.parent.resolve()),
                    )
                else:
                    # Preserve legacy accepted-empty semantics for single-tool captures.
                    replacements = [
                        {
                            field: (
                                source.get(field, "")
                                if field
                                in {
                                    IMAGE_ID_FIELD,
                                    "Instance ID",
                                    "Tool ID",
                                    "Tool Class",
                                    "Tool Name",
                                    "Manufacturer",
                                    "Confidence",
                                }
                                else ""
                            )
                            for field in IMAGE_OBJECT_FIELDS
                        }
                        for source in normalized
                    ]
                visible = [candidate for candidate in selected if candidate.mask.any()]
                masks = (
                    np.stack([candidate.mask for candidate in visible])
                    if visible
                    else np.zeros((0, image.height, image.width), dtype=np.bool_)
                )
                save_mask_bundle(
                    mask_path,
                    masks,
                    [candidate.identity for candidate in visible],
                    ignore=(
                        np.logical_or.reduce([candidate.mask for candidate in ignored])
                        if ignored
                        else None
                    ),
                )
                object_rows = _replace_scope(
                    object_rows, replacements, scope={IMAGE_ID_FIELD: key}
                )
                write_image_manifests(manifest, rows, args.object_manifest, object_rows)
            review.append(
                key,
                decision,
                prompt=active_prompt,
                instances=[
                    {
                        "instance_id": candidate.identity,
                        "visibility": candidate.visibility,
                    }
                    for candidate in selected
                ],
                depth_order_tool_ids=result.depth_order if explicit else [],
            )
            if explicit and decision == "accepted":
                state_path(args.review_log, key).unlink(missing_ok=True)
        backend.refine_crop = original_refine
        if quit_sample:
            return


def reopen_images(args: argparse.Namespace) -> None:
    """Return rejected images to the review queue without clearing their drafts."""
    rows = read_csv(args.manifest)
    by_target = {
        target: row
        for row in rows
        for target in (row[IMAGE_ID_FIELD], row["Filepath"])
    }
    review = ReviewLog(args.review_log)
    targets: dict[str, dict[str, str]] = {}
    for target in args.targets:
        if target not in by_target:
            raise ValueError(f"Unknown image ID or manifest filepath: {target}")
        row = by_target[target]
        key = row[IMAGE_ID_FIELD]
        if review.decisions.get(key, {}).get("decision") != "rejected":
            raise ValueError(f"Image is not rejected: {row['Filepath']}")
        targets[key] = row
    for key, row in targets.items():
        review.append(key, "pending", action="reopen", previous_decision="rejected")
        print(f"Reopened {row['Filepath']} for review.")


def declare_instances(args: argparse.Namespace) -> None:
    """Declare known physical tools across images, a setup folder, or a sample."""
    tool_ids = list(dict.fromkeys(args.tool_id))
    metadata = [tool_metadata(args.object_manifest, tool_id) for tool_id in tool_ids]
    if args.instance_id and len(tool_ids) != 1:
        raise ValueError("--instance-id requires exactly one Tool ID.")
    manifest = extend_image_manifest(args.manifest)
    images = read_csv(manifest)
    objects = read_csv(args.object_manifest) if args.object_manifest.is_file() else []
    review = ReviewLog(args.review_log)
    if args.sample_id is not None:
        targets = [row for row in images if row.get("Sample ID") == args.sample_id]
        if not targets:
            raise ValueError(f"No images have Sample ID {args.sample_id}.")
    else:
        targets = []
        by_path = {row["Filepath"]: row for row in images}
        filepaths = args.filepath or []
        if args.folder is not None:
            folder = Path(args.folder)
            multi = (manifest.parent / "images/multi").resolve()
            if folder.is_absolute() or ".." in folder.parts:
                raise ValueError(
                    "Folder must be an ID or relative path under images/multi/."
                )
            if folder.parts[:2] == ("images", "multi"):
                folder = manifest.parent / folder
            else:
                folder = multi / folder
            if not folder.resolve().is_relative_to(multi) or not folder.is_dir():
                raise ValueError(
                    f"Expected an existing folder under images/multi/: {args.folder}"
                )
            filepaths = [
                path.relative_to(manifest.parent.resolve()).as_posix()
                for path in sorted(folder.resolve().rglob("*"))
                if path.is_file()
                and path.suffix.lower()
                in {
                    ".avif",
                    ".heic",
                    ".heif",
                    ".jpg",
                    ".jpeg",
                    ".png",
                    ".tif",
                    ".tiff",
                    ".bmp",
                    ".webp",
                }
                and path.resolve().is_relative_to(multi)
            ]
            if not filepaths:
                raise ValueError(f"No images found in folder: {args.folder}")
        for filepath in dict.fromkeys(filepaths):
            image_mask_path(Path("masks/images"), filepath)
            if (
                not filepath.startswith("images/")
                or not (manifest.parent / filepath).is_file()
            ):
                raise ValueError(
                    f"Expected an existing image below images/: {filepath}"
                )
            if filepath not in by_path:
                row = {
                    "Filepath": filepath,
                    IMAGE_ID_FIELD: stable_media_id("image", filepath),
                }
                images.append(row)
                by_path[filepath] = row
            targets.append(by_path[filepath])
    additions = []
    for image in targets:
        if is_background_image(image["Filepath"]):
            raise ValueError(f"Cannot declare tools in a background image: {image['Filepath']}")
        key = image[IMAGE_ID_FIELD]
        existing = [row for row in objects if row[IMAGE_ID_FIELD] == key]
        if review.completed(key) or any(
            row.get("Reviewed", "").upper() == "TRUE" for row in existing
        ):
            if not args.reopen:
                raise ValueError(
                    "Image already reviewed. Use --reopen to clear annotations and review again."
                )
        for tool in metadata:
            instance = {
                IMAGE_ID_FIELD: key,
                "Instance ID": args.instance_id
                or stable_media_id("instance", f"{key}/{tool['Tool ID']}"),
                **tool,
            }
            validate_instance_metadata([*existing, instance])
            existing.append(instance)
            additions.append(instance)
    target_ids = {row[IMAGE_ID_FIELD] for row in targets}
    if args.reopen:
        identity_fields = {
            IMAGE_ID_FIELD,
            "Instance ID",
            "Tool ID",
            "Tool Class",
            "Tool Name",
            "Manufacturer",
            "Confidence",
        }
        objects = [
            (
                {
                    field: row.get(field, "") if field in identity_fields else ""
                    for field in IMAGE_OBJECT_FIELDS
                }
                if row[IMAGE_ID_FIELD] in target_ids
                else row
            )
            for row in objects
        ]
    write_image_manifests(
        manifest, images, args.object_manifest, [*objects, *additions]
    )
    extend_image_manifest(manifest)
    for instance in additions:
        review.append(
            instance[IMAGE_ID_FIELD],
            "pending",
            action="declare",
            instance=instance,
            **({"discard_checkpoint": True} if args.reopen else {}),
        )
    if args.reopen:
        for key in target_ids:
            state_path(args.review_log, key).unlink(missing_ok=True)
    print(f"Declared tools {', '.join(tool_ids)} in {len(targets)} image(s).")


def _shared(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default="facebook/sam3")
    parser.add_argument("--device")
    parser.add_argument("--auto-accept", action="store_true")
    parser.add_argument("--aliases-json", type=Path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and review SAM3 annotations."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    reopen = commands.add_parser(
        "reopen-images", help="Return rejected images to pending review."
    )
    reopen.add_argument("targets", nargs="+", help="Image IDs or manifest filepaths.")
    reopen.add_argument("--manifest", type=Path, default=Path("image_manifest.csv"))
    reopen.add_argument("--review-log", type=Path, default=Path("image_review.jsonl"))
    declare = commands.add_parser(
        "declare",
        help="Declare known tools in images, a multi-tool folder, or a sample.",
    )
    declare.add_argument("--manifest", type=Path, default=Path("image_manifest.csv"))
    declare.add_argument(
        "--object-manifest", type=Path, default=Path("image_object_manifest.csv")
    )
    declare.add_argument("--review-log", type=Path, default=Path("image_review.jsonl"))
    target = declare.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--filepath",
        action="append",
        help="Image path; may be repeated. Adds new images to the manifest.",
    )
    target.add_argument(
        "--folder",
        help="Setup folder ID or path under images/multi/; includes all nested images.",
    )
    target.add_argument(
        "--sample-id", help="Declare the tool in every image of this existing sample."
    )
    declare.add_argument(
        "--instance-id", help="Optional per-image instance identifier."
    )
    declare.add_argument(
        "--tool-id",
        "--tool-ids",
        required=True,
        nargs="+",
        action="extend",
        help="Known physical Tool IDs; metadata is read from the object manifest.",
    )
    declare.add_argument(
        "--reopen",
        action="store_true",
        help="Clear previous annotations for targeted images and reopen review.",
    )
    images = commands.add_parser("images")
    _shared(images)
    images.add_argument("--manifest", type=Path, default=Path("image_manifest.csv"))
    images.add_argument(
        "--object-manifest",
        type=Path,
        default=Path("image_object_manifest.csv"),
    )
    images.add_argument("--mask-dir", type=Path, default=Path("masks/images"))
    images.add_argument("--review-log", type=Path, default=Path("image_review.jsonl"))
    review_mode = images.add_mutually_exclusive_group()
    review_mode.add_argument(
        "--file-review",
        action="store_true",
        default=True,
        help="Use saved PNG previews and terminal commands for multi-tool review (default).",
    )
    review_mode.add_argument(
        "--live-review",
        dest="file_review",
        action="store_false",
        help="Use live Matplotlib previews and the original multi-tool review commands.",
    )
    images.add_argument(
        "--review-preview-dir",
        type=Path,
        default=Path("mask-review/annotations"),
        help="Local directory for file-review previews, relative to the current directory.",
    )
    images.add_argument(
        "--tool-id",
        "--tool-ids",
        nargs="+",
        action="extend",
        default=[],
        help=(
            "Review only images containing any of these declared Tool IDs; may be "
            "repeated. Multi-tool images retain all instances for review."
        ),
    )
    images.add_argument(
        "--sample-id",
        action="append",
        default=[],
        help=(
            "Review only images in this Sample ID; may be repeated. Combined with "
            "--tool-id, images must match both filters."
        ),
    )
    images.add_argument(
        "--skipped-first",
        action="store_true",
        help="Review previously skipped images first (default: skipped images last).",
    )
    images.add_argument(
        "--sample-order",
        choices=("spread", "manifest"),
        default="spread",
        help="Spread multi-tool review across sample setups (default), or use manifest order.",
    )
    tool_filter = images.add_mutually_exclusive_group()
    tool_filter.add_argument(
        "--background",
        action="store_true",
        help="Visually review table-only images without running SAM3.",
    )
    tool_filter.add_argument(
        "--single-tool",
        action="store_true",
        help="Review only images with one declared tool; skip multi-tool images.",
    )
    tool_filter.add_argument(
        "--multi-tool",
        action="store_true",
        help="Review only images with multiple declared tools; skip single-tool images.",
    )
    images.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Maximum SAM3 inference batch size; sample review shows all pending views.",
    )
    images.add_argument("--threshold", type=float, default=0.5)
    images.add_argument(
        "--merge-masks",
        action="store_true",
        help=(
            "Opt in to merging predicted fragments for single-tool images in both "
            "inference passes. Default: review one mask without merging. "
            "Cannot be used with pending multi-tool images."
        ),
    )
    images.add_argument(
        "--refine-crop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Refine single-tool masks with a second SAM3 pass on a padded crop "
            "(default: enabled). Keep the original prediction if refinement is "
            "ambiguous or touches an interior crop edge."
        ),
    )
    images.add_argument(
        "--image-prompt",
        choices=("tool-class", "name-and-class"),
        default="tool-class",
        help=(
            "Prompt SAM3 with Tool Class (default; includes names for shared classes), "
            "or always combine Tool Name and Tool Class."
        ),
    )
    images.add_argument(
        "--discovery-prompt",
        action="append",
        help="Broad prompt to discover additional instruments in multi-tool images.",
    )
    images.add_argument(
        "--canonical-prompt",
        action="append",
        help="Canonical tool-name prompt to add to multi-tool discovery.",
    )

    from video_annotation import add_video_commands

    add_video_commands(commands)
    data_paths = (
        "manifest",
        "object_manifest",
        "review_log",
        "mask_dir",
        "frame_manifest",
        "video_dir",
        "frame_dir",
        "image_object_manifest",
        "output_dir",
        "preview_dir",
    )
    for command in commands.choices.values():
        command.add_argument(
            "--data-dir",
            type=Path,
            default=Path("data"),
            help=(
                "Dataset directory; dataset path options are relative to it "
                "(default: data)."
            ),
        )
    args = parser.parse_args(argv)
    if args.command == "images" and args.background:
        if args.auto_accept or args.tool_id:
            parser.error("--background cannot be used with --auto-accept or --tool-id.")
    if (video_id := getattr(args, "video_id", None)) and video_id.isdecimal():
        try:
            args.video = int(video_id)
        except ValueError:
            parser.error("Use --video with a valid video number.")
        args.video_id = None
    for name in data_paths:
        if hasattr(args, name):
            setattr(args, name, args.data_dir / getattr(args, name))
    return args


def main() -> None:
    args = parse_args()
    if args.command == "reopen-images":
        reopen_images(args)
    elif args.command == "declare":
        declare_instances(args)
    elif args.command == "images":
        if args.batch_size <= 0:
            raise ValueError("batch-size must be positive.")
        annotate_images(args)
    else:
        from video_annotation import (
            annotate_videos,
            list_videos,
            prepare_videos,
            verify_videos,
        )

        if args.command == "prepare-videos":
            prepare_videos(args)
        elif args.command == "verify-videos":
            verify_videos(args)
        elif args.command == "list-videos":
            list_videos(args)
        elif args.command == "export-video-training":
            from video_export import export_video_training

            export_video_training(args)
        else:
            annotate_videos(args)


if __name__ == "__main__":
    main()
