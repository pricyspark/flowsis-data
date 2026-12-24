"""Mouse controls and frame previews for the video annotation."""

from __future__ import annotations

import gc
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from image_review import Candidate
from image_refinement import tool_crop
from image_ui import collect_clicks, select_region  # Shared image and video prompts.
from video_data import Mask


def overlay_preview(
    image: Image.Image, mask: Mask, color: tuple[int, int, int] = (0, 204, 77)
) -> Image.Image:
    """Blend the mask over the supplied image without creating RGBA buffers."""
    with Image.fromarray(mask) as source:
        foreground = np.asarray(source.resize(image.size, Image.Resampling.NEAREST))
    pixels = np.array(image)
    pixels[foreground] = (
        pixels[foreground].astype(np.uint16) * 3
        + np.asarray(color, dtype=np.uint16) * 2
    ) // 5
    return Image.fromarray(pixels)


def render_preview(
    image: Image.Image,
    mask: Mask,
    bounds: tuple[int, int, int, int],
    size: int = 768,
) -> Image.Image:
    view = image.crop(bounds)
    view.thumbnail((size, size), Image.Resampling.LANCZOS)
    left, top, right, bottom = bounds
    return overlay_preview(view, mask[top:bottom, left:right])


def save_contact_sheet(
    items: list[tuple[Image.Image, str]], destination: Path, size: int = 768
) -> None:
    """Save up to twelve bounded thumbnails without creating GUI figures."""
    columns = min(4, len(items))
    rows = math.ceil(len(items) / columns)
    with Image.new("RGB", (columns * size, rows * (size + 40)), "#202020") as sheet:
        draw = ImageDraw.Draw(sheet)
        for index, (image, title) in enumerate(items):
            x, y = (index % columns) * size, (index // columns) * (size + 40)
            draw.text((x + 8, y + 8), title, fill="white")
            sheet.paste(image, (x + (size - image.width) // 2, y + 40))
        sheet.save(destination, format="PNG")


def show_frame(
    image: Image.Image,
    mask: Mask,
    title: str,
    candidates: list[Candidate],
    zoom: bool = True,
) -> None:
    import matplotlib.pyplot as plt

    plt.close("all")
    gc.collect()
    figure, axis = plt.subplots(figsize=(9, 8))
    visible = mask.copy()
    for candidate in candidates:
        visible |= candidate.mask
    bounds = (
        tool_crop(visible, padding=0.4)
        if zoom and visible.any()
        else (0, 0, image.width, image.height)
    )
    left, top, right, bottom = bounds
    view = render_preview(image, mask, bounds, size=1024)
    for index, candidate in enumerate(candidates):
        color = plt.get_cmap("tab10")(index % 10)
        view = overlay_preview(
            view,
            candidate.mask[top:bottom, left:right],
            (round(color[0] * 255), round(color[1] * 255), round(color[2] * 255)),
        )
        rows, columns = np.nonzero(candidate.mask)
        if len(rows):
            axis.text(
                int(columns.min()),
                int(rows.min()),
                f"{index}: {candidate.prompt} {candidate.score:.2f}",
                color="white",
                bbox={"facecolor": "black", "alpha": 0.7},
            )
    axis.imshow(
        view,
        extent=(left - 0.5, right - 0.5, bottom - 0.5, top - 0.5),
        interpolation="nearest",
    )
    axis.set_title(title)
    axis.axis("off")
    plt.show(block=False)
    plt.pause(0.001)


TOOL_COLORS = (
    (0, 204, 77), (30, 150, 255), (255, 155, 30), (235, 70, 180),
    (160, 100, 255), (235, 220, 40),
)


def render_tool_overview(
    image: Image.Image, overlays: list[tuple[Mask, str]], size: int,
    *, show_overlap: bool = True,
) -> tuple[Image.Image, int]:
    from masks import mask_overlap

    overview = image.copy()
    overview.thumbnail((size, size), Image.Resampling.LANCZOS)
    for index, (mask, _) in enumerate(overlays):
        overview = overlay_preview(overview, mask, TOOL_COLORS[index % len(TOOL_COLORS)])
    overlap_pixels = 0
    if show_overlap:
        overlap = mask_overlap(np.stack([mask for mask, _ in overlays]))
        overlap_pixels = int(overlap.sum())
        if overlap_pixels:
            overview = overlay_preview(overview, overlap, (255, 0, 0))
    draw = ImageDraw.Draw(overview)
    for index, (mask, _) in enumerate(overlays):
        rows, columns = np.nonzero(mask)
        if len(rows):
            x = int(columns.min() * overview.width / image.width)
            y = int(rows.min() * overview.height / image.height)
            draw.text((x, y), str(index), fill="white", stroke_width=2, stroke_fill="black")
    return overview, overlap_pixels


def save_frame_view(
    image: Image.Image,
    overlays: list[tuple[Mask, str]],
    candidates: list[Candidate],
    directory: Path,
    title: str,
    zoom: bool,
    size: int,
) -> None:
    """Publish stable IDE previews with full-resolution tool and candidate crops."""
    from annotations import atomic_write_text
    from image_review_files import _save_png

    directory.mkdir(parents=True, exist_ok=True)
    full = (0, 0, image.width, image.height)
    overview, overlap = render_tool_overview(image, overlays, size)
    _save_png(overview, directory / "overview.png")
    lines = [
        title, f"Full frame: {image.width} x {image.height}",
        f"Overlapping pixels (red): {overlap}",
        "Crop pixels are at original resolution. Add the crop origin to obtain full-frame coordinates.",
        "",
    ]
    for index, (mask, label) in enumerate(overlays):
        bounds = tool_crop(mask, padding=0.4) if zoom and mask.any() else full
        left, top, right, bottom = bounds
        panel = overlay_preview(
            image.crop(bounds), mask[top:bottom, left:right],
            TOOL_COLORS[index % len(TOOL_COLORS)],
        )
        name = f"tool-{index}.png"
        _save_png(panel, directory / name)
        lines.append(f"{name}: {label} | bounds L T R B = {bounds}")
    for index, candidate in enumerate(candidates):
        bounds = tool_crop(candidate.mask, padding=0.4) if zoom and candidate.mask.any() else full
        left, top, right, bottom = bounds
        panel = overlay_preview(image.crop(bounds), candidate.mask[top:bottom, left:right])
        name = f"candidate-{index}.png"
        _save_png(panel, directory / name)
        lines.append(f"{name}: {candidate.prompt} {candidate.score:.2f} | bounds = {bounds}")
    candidate_overview = directory / "candidates.png"
    if candidates:
        view, _ = render_tool_overview(
            image, [(candidate.mask, candidate.prompt) for candidate in candidates],
            size, show_overlap=False,
        )
        _save_png(view, candidate_overview)
    else:
        candidate_overview.unlink(missing_ok=True)
    for prefix, count in (("candidate", len(candidates)), ("tool", len(overlays))):
        for path in directory.glob(f"{prefix}-*.png"):
            index = path.stem.removeprefix(f"{prefix}-")
            if index.isdecimal() and int(index) >= count:
                path.unlink()
    atomic_write_text(directory / "status.txt", "\n".join(lines) + "\n")
