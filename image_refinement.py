"""Segmentation on image crops and refinement of assigned tool masks."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from masks import mask2xywh

if TYPE_CHECKING:
    from image_review import Candidate


def padded_crop(
    box: tuple[float, float, float, float],
    shape: tuple[int, int],
    padding: float,
) -> tuple[int, int, int, int]:
    left, top, right, bottom = box
    margin = max(1, math.ceil(padding * max(right - left, bottom - top)))
    return (
        max(0, math.floor(left) - margin),
        max(0, math.floor(top) - margin),
        min(shape[1], math.ceil(right) + margin),
        min(shape[0], math.ceil(bottom) + margin),
    )


def tool_crop(
    mask: NDArray[np.bool_], padding: float = 0.2
) -> tuple[int, int, int, int]:
    box = mask2xywh(mask)
    if box is None:
        raise ValueError("Assign a nonempty mask before refining this tool.")
    x, y, width, height = box
    return padded_crop(
        (x, y, x + width, y + height), (mask.shape[0], mask.shape[1]), padding
    )


def touches_crop_edge(
    mask: NDArray[np.bool_], bounds: tuple[int, int, int, int], shape: tuple[int, int]
) -> bool:
    left, top, right, bottom = bounds
    return bool(
        (left > 0 and mask[:, 0].any())
        or (top > 0 and mask[0, :].any())
        or (right < shape[1] and mask[:, -1].any())
        or (bottom < shape[0] and mask[-1, :].any())
    )


def predict_box_in_crop(
    image: Image.Image,
    box: tuple[float, float, float, float],
    predict: Callable[[Image.Image, tuple[float, float, float, float]], Candidate],
) -> Candidate:
    """Run a spatial box prompt on a padded crop, expanding if the mask is clipped."""
    x1, y1, x2, y2 = box
    if not all(math.isfinite(value) for value in box) or not (
        0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height
    ):
        raise ValueError("Box must have ordered corners inside the image.")

    shape = image.height, image.width
    full_bounds = (0, 0, image.width, image.height)
    previous_bounds = None
    for padding in (0.2, 0.4, 0.8):
        bounds = padded_crop(box, shape, padding)
        if bounds == full_bounds:
            break
        if bounds == previous_bounds:
            continue
        previous_bounds = bounds
        left, top, right, bottom = bounds
        crop = image.crop(bounds)
        candidate = predict(crop, (x1 - left, y1 - top, x2 - left, y2 - top))
        if (
            candidate.mask.shape != (crop.height, crop.width)
            or candidate.mask.dtype != np.bool_
        ):
            raise ValueError(
                "Crop prediction must be a boolean mask matching the selected crop."
            )
        if touches_crop_edge(candidate.mask, bounds, shape):
            continue
        mask = np.zeros(shape, dtype=np.bool_)
        mask[top:bottom, left:right] = candidate.mask
        return replace(candidate, mask=mask)

    return predict(image, box)


def predict_in_crop(
    image: Image.Image,
    bounds: tuple[int, int, int, int],
    prompt: str,
    predict: Callable[[Image.Image, str], list[Candidate]],
) -> list[Candidate]:
    """Run text segmentation on a selected crop and place its masks in the full image."""
    left, top, right, bottom = bounds
    if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
        raise ValueError("Choose a nonempty crop inside the image.")
    shape = (bottom - top, right - left)
    with image.crop(bounds) as crop:
        predictions = predict(crop, prompt)
    candidates = []
    for candidate in predictions:
        if candidate.mask.shape != shape or candidate.mask.dtype != np.bool_:
            raise ValueError("Crop prediction must be a boolean mask matching the selected crop.")
        if candidate.mask.any():
            mask = np.zeros((image.height, image.width), dtype=np.bool_)
            mask[top:bottom, left:right] = candidate.mask
            candidates.append(replace(candidate, mask=mask))
    return candidates


def refine_tool(
    image: Image.Image,
    seed: Candidate,
    prompt: str,
    predict: Callable[[Image.Image, str], list[Candidate]],
) -> tuple[Candidate | None, str]:
    """Select a crop prediction by agreement with the assigned tool, never by class alone."""
    if seed.mask.shape != (image.height, image.width) or not seed.mask.any():
        raise ValueError("Assign a nonempty, full-image mask before refinement.")
    previous_bounds = None
    for padding in (0.2, 0.4, 0.8):
        bounds = tool_crop(seed.mask, padding)
        if bounds == previous_bounds:
            break
        previous_bounds = bounds
        left, top, right, bottom = bounds
        crop = image.crop(bounds)
        reference = seed.mask[top:bottom, left:right]
        ranked = []
        for candidate in predict(crop, prompt):
            if candidate.mask.shape != reference.shape:
                raise ValueError(
                    "Crop prediction dimensions do not match the original image crop."
                )
            intersection = int(np.count_nonzero(reference & candidate.mask))
            union = int(np.count_nonzero(reference | candidate.mask))
            overlap = intersection / union if union else 0.0
            coverage = intersection / int(np.count_nonzero(reference))
            ranked.append((overlap, coverage, candidate))
        ranked.sort(key=lambda item: item[0], reverse=True)
        if not ranked or ranked[0][0] < 0.25 or ranked[0][1] < 0.5:
            return (
                None,
                "No prediction reliably matches the source mask; previous mask retained.",
            )
        if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.1:
            return (
                None,
                "Ambiguous crop predictions match the source mask; previous mask retained.",
            )
        candidate = ranked[0][2]
        mask = candidate.mask
        if touches_crop_edge(mask, bounds, (image.height, image.width)):
            continue
        full_mask = np.zeros_like(seed.mask)
        full_mask[top:bottom, left:right] = mask
        return replace(
            candidate,
            mask=full_mask,
            identity=seed.identity,
            visibility=seed.visibility,
            generator_prompt=prompt,
        ), (f"Refined on crop {bounds}; inspect the result.")
    return (
        None,
        "Refinement touches an interior crop edge after expansion; previous mask retained.",
    )
