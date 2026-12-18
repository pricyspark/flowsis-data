"""Saved, individually numbered mask previews for terminal image review."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import textwrap
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from annotations import (
    IMAGE_ID_FIELD,
    atomic_write_text,
    canonical_tool_label,
    is_background_image,
    parse_bool,
)
from image_refinement import tool_crop
from masks import mask_overlap

if TYPE_CHECKING:
    from image_review import Candidate
    from image_review_state import ReviewState


PREVIEW_SIZE = 960


def single_tool_references(
    root: Path,
    images: Sequence[Mapping[str, str]],
    instances: Mapping[str, Sequence[Mapping[str, str]]],
) -> Callable[[str], tuple[Image.Image, str] | None]:
    """Find local single-tool photographs, loading a reference only when requested."""
    by_tool: dict[str, list[tuple[str, Mapping[str, str], str]]] = {}
    for image in images:
        declared = instances.get(image[IMAGE_ID_FIELD], [])
        filepath = image["Filepath"]
        if (
            len(declared) != 1
            or is_background_image(filepath)
            or Path(filepath).parts[:2] == ("images", "multi")
        ):
            continue
        row = declared[0]
        if row.get("Visibility") in {"absent", "occluded"}:
            continue
        by_tool.setdefault(row["Tool ID"], []).append(
            (filepath, row, image.get("Angle", ""))
        )

    def reviewed(row: Mapping[str, str]) -> bool:
        try:
            return parse_bool(row.get("Reviewed")) and parse_bool(row.get("Mask Valid"))
        except ValueError:
            return False

    def bounds(row: Mapping[str, str]) -> tuple[int, int, int, int] | None:
        if not reviewed(row):
            return None
        try:
            x, y, width, height = (
                int(row.get(field, "")) for field in
                ("BBox X", "BBox Y", "BBox Width", "BBox Height")
            )
        except ValueError:
            return None
        if x < 0 or y < 0 or width <= 0 or height <= 0:
            return None
        margin = max(1, round(0.15 * max(width, height)))
        return x - margin, y - margin, x + width + margin, y + height + margin

    @lru_cache(maxsize=32)
    def reference(tool_id: str) -> tuple[Image.Image, str] | None:
        ranked = sorted(
            by_tool.get(tool_id, []),
            key=lambda item: (
                {"clear": 2, "": 1}.get(item[1].get("Visibility", ""), 0),
                bounds(item[1]) is not None,
                reviewed(item[1]),
                item[2] in {"0", "0.0"},
            ),
            reverse=True,
        )
        for filepath, row, _ in ranked:
            path = root / filepath
            if not path.is_file():
                continue
            try:
                with Image.open(path) as source:
                    view = source.convert("RGB")
            except OSError:
                continue
            crop = bounds(row)
            if crop is not None:
                left, top, right, bottom = crop
                clipped = (
                    max(0, left), max(0, top), min(view.width, right), min(view.height, bottom),
                )
                if clipped[0] < clipped[2] and clipped[1] < clipped[3]:
                    view = view.crop(clipped)
            view.thumbnail((PREVIEW_SIZE, PREVIEW_SIZE), Image.Resampling.LANCZOS)
            return view, filepath
        return None

    return reference


def _save_png(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
        try:
            image.save(file, format="PNG", compress_level=1)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _publish_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.close()
            shutil.copyfile(source, temporary)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def _overlay(
    image: Image.Image, mask: NDArray[np.bool_], *, color: str = "#20e080"
) -> Image.Image:
    pixels = Image.fromarray(mask).resize(image.size, Image.Resampling.NEAREST)
    tinted = Image.blend(image, Image.new("RGB", image.size, color), 0.45)
    return Image.composite(tinted, image, pixels)


def _panel(image: Image.Image, title: str, *, height: int | None = None) -> Image.Image:
    height = PREVIEW_SIZE if height is None else height
    lines = "\n".join(textwrap.fill(line, width=75) for line in title.splitlines())
    header = 18 + 25 * (lines.count("\n") + 1)
    panel = Image.new("RGB", (PREVIEW_SIZE, height + header), "#222222")
    draw = ImageDraw.Draw(panel)
    draw.multiline_text((12, 8), lines, fill="white", font=ImageFont.load_default(size=18))
    panel.paste(
        image,
        ((PREVIEW_SIZE - image.width) // 2, header + (height - image.height) // 2),
    )
    return panel


def _sheet(panels: Sequence[Image.Image], columns: int) -> Image.Image:
    width = max(panel.width for panel in panels)
    height = max(panel.height for panel in panels)
    rows = (len(panels) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * width, rows * height), "#222222")
    for index, panel in enumerate(panels):
        sheet.paste(panel, ((index % columns) * width, (index // columns) * height))
    return sheet


class SavedImageReview:
    """Current overview and immutable previews referenced by each saved revision."""

    def __init__(
        self, directory: Path, image: Image.Image, title: str, prompts: Sequence[str],
        reference_for: Callable[[str], tuple[Image.Image, str] | None] | None = None,
    ) -> None:
        self.directory = directory.resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.image = image
        self.title = title
        self.prompts = list(prompts)
        self.reference_for = reference_for
        self.reference_assets: dict[str, tuple[Path, str] | None] = {}
        self.raw = image.copy()
        self.raw.thumbnail((PREVIEW_SIZE, PREVIEW_SIZE), Image.Resampling.LANCZOS)
        digest = hashlib.sha256(f"{image.size}/{PREVIEW_SIZE}".encode())
        digest.update(image.tobytes())
        self.image_digest = digest.hexdigest()
        self.raw_path = Path("assets") / f"raw-{self.image_digest[:16]}.png"
        if not (self.directory / self.raw_path).is_file():
            _save_png(self.raw, self.directory / self.raw_path)
        self.revision_dir = self.directory / "history"
        self.revision_dir.mkdir(exist_ok=True)
        self.revision = max(
            (int(path.stem) for path in self.revision_dir.glob("*.txt") if path.stem.isdecimal()),
            default=0,
        )
        self.previous_index = ""
        self.current_assets: dict[Path, Path] = {}
        self.previous_files = {
            path.relative_to(self.directory)
            for folder, prefix in (
                ("candidates", "candidate-"), ("tools", "tool-"), ("references", "tool-"),
            )
            for path in (self.directory / folder).glob(f"{prefix}*.png")
            if folder != "candidates" or path.stem.removeprefix(prefix).isdecimal()
        }
        print(f"Saved previews: {self.directory}")
        print("Open index.txt and overview.png. Individual candidates are in candidates/.")

    def _digest(
        self, mask: NDArray[np.bool_], title: str, disputed: NDArray[np.bool_] | None = None
    ) -> str:
        digest = hashlib.sha256(self.image_digest.encode())
        digest.update(title.encode())
        digest.update(np.packbits(mask))
        if disputed is not None:
            digest.update(np.packbits(disputed))
        return digest.hexdigest()[:16]

    def _crop(
        self, mask: NDArray[np.bool_], disputed: NDArray[np.bool_] | None = None
    ) -> Image.Image:
        left, top, right, bottom = tool_crop(mask)
        crop = self.image.crop((left, top, right, bottom))
        crop.thumbnail((PREVIEW_SIZE, PREVIEW_SIZE), Image.Resampling.LANCZOS)
        view = _overlay(crop, mask[top:bottom, left:right])
        if disputed is not None:
            view = _overlay(view, disputed[top:bottom, left:right], color="#ff00ff")
        return view

    def _candidate(self, index: int, candidate: Candidate) -> Path:
        title = f"Candidate {index} | score {candidate.score:.3f}\n{candidate.prompt}"
        if candidate.generator_prompt and candidate.generator_prompt != candidate.prompt:
            title += f"\nGenerator prompt: {candidate.generator_prompt}"
        path = Path("assets/candidates") / f"{index:03d}-{self._digest(candidate.mask, title)}.png"
        if not (self.directory / path).is_file():
            panels = [_panel(_overlay(self.raw, candidate.mask), title)]
            if candidate.mask.any():
                panels.append(_panel(self._crop(candidate.mask), "Mask close-up"))
            _save_png(_sheet(panels, len(panels)), self.directory / path)
        return path

    def _reference(self, tool_id: str) -> tuple[Path, str] | None:
        if tool_id not in self.reference_assets:
            reference = self.reference_for(tool_id) if self.reference_for is not None else None
            if reference is None:
                self.reference_assets[tool_id] = None
            else:
                image, filepath = reference
                digest = hashlib.sha256(f"{filepath}/{image.size}".encode())
                digest.update(image.tobytes())
                path = Path("assets/references") / f"tool-{quote(tool_id, safe='')}-{digest.hexdigest()[:16]}.png"
                if not (self.directory / path).is_file():
                    _save_png(image, self.directory / path)
                self.reference_assets[tool_id] = (path, filepath)
        return self.reference_assets[tool_id]

    def save(
        self,
        state: ReviewState,
        selected: Sequence[Candidate],
        *,
        command: str = "",
        decision: str = "in_progress",
    ) -> None:
        owners = {
            index: row["Tool ID"]
            for row in state.instances
            for index in state.assignments.get(row["Instance ID"], [])
        }
        current_assets = {Path("raw.png"): self.raw_path}
        candidate_lines: list[tuple[str, Path | None, Path | None]] = []
        for index, candidate in enumerate(state.candidates):
            if index in state.removed:
                candidate_lines.append((f"{index}: removed | {candidate.prompt}", None, None))
                continue
            path = self._candidate(index, candidate)
            current = Path("candidates") / f"candidate-{index:03d}.png"
            current_assets[current] = path
            if index in state.ignored:
                status = "ignored"
            elif index in state.excluded:
                status = "excluded"
            else:
                status = f"tool {owners[index]}" if index in owners else "unassigned"
            description = f"{index}: {candidate.prompt} | score {candidate.score:.3f} | {status}"
            if candidate.generator_prompt:
                description += f" | generator prompt: {candidate.generator_prompt}"
            if index in state.click_prompts:
                description += f" | points {state.click_prompts[index].points}"
            candidate_lines.append((description, current, path))

        overlap = mask_overlap(np.stack([part.mask for part in selected]))
        tool_paths = []
        tool_lines: list[tuple[str, Path | None, Path | None]] = []
        reference_lines: list[tuple[str, Path | None, Path | None]] = []
        reference_paths: list[Path | None] = []
        for row, candidate in zip(state.instances, selected, strict=True):
            identity = row["Instance ID"]
            label = canonical_tool_label(row["Tool Name"], row["Tool Class"], {})
            status = state.states.get(identity, "unresolved")
            assigned = state.assignments.get(identity, [])
            title = f"Tool {row['Tool ID']} | {label}\n{status} | candidates {assigned}"
            if candidate.generator_prompt:
                title += f"\nRefine prompt: {candidate.generator_prompt}"
            if identity in state.refinements:
                title += f"\nRefined: {state.refinements[identity].prompt}"
            if identity in state.locked:
                title += " | locked"
            disputed = candidate.mask & overlap
            if disputed.any():
                title += "\nMagenta: overlapping pixels"
            digest = self._digest(candidate.mask, title, disputed)
            tool_id = quote(row["Tool ID"], safe="")
            path = Path("assets/tools") / f"tool-{tool_id}-{digest}.png"
            current = Path("tools") / f"tool-{tool_id}.png"
            current_assets[current] = path
            if not (self.directory / path).is_file():
                view = (
                    self._crop(candidate.mask, disputed) if candidate.mask.any()
                    else Image.new("RGB", (1, 1), "#222222")
                )
                _save_png(_panel(view, title), self.directory / path)
            tool_paths.append(path)
            description = title.replace("\n", " | ")
            tool_lines.append((description, current, path))
            if self.reference_for is not None:
                reference = self._reference(row["Tool ID"])
                if reference is None:
                    reference_paths.append(None)
                    reference_lines.append((f"Tool {row['Tool ID']} | No local single-tool reference", None, None))
                else:
                    reference_path, filepath = reference
                    reference_current = Path("references") / f"tool-{tool_id}.png"
                    current_assets[reference_current] = reference_path
                    reference_paths.append(reference_path)
                    reference_lines.append((f"Tool {row['Tool ID']} | {filepath}", reference_current, reference_path))

        overview_parts = [self.title, self.raw_path.as_posix(), *(path.as_posix() for path in tool_paths)]
        if self.reference_for is not None:
            overview_parts.append("single-tool-reference-layout")
        overview_parts.extend(path.as_posix() if path else "missing reference" for path in reference_paths)
        overview_digest = hashlib.sha256("\n".join(overview_parts).encode()).hexdigest()[:16]
        overview = Path("assets") / f"overview-{overview_digest}.png"
        current_assets[Path("overview.png")] = overview
        if not (self.directory / overview).is_file():
            panels = [_panel(self.raw, f"Original image\n{self.title}")]
            for position, path in enumerate(tool_paths):
                with Image.open(self.directory / path) as source:
                    tool_panel = source.convert("RGB")
                if self.reference_for is not None:
                    ref_path = reference_paths[position]
                    tool_id = state.instances[position]["Tool ID"]
                    height = PREVIEW_SIZE // 2
                    if ref_path is not None:
                        with Image.open(self.directory / ref_path) as source:
                            reference_view = source.convert("RGB")
                        if not selected[position].mask.any():
                            row = state.instances[position]
                            label = canonical_tool_label(row["Tool Name"], row["Tool Class"], {})
                            status = state.states.get(row["Instance ID"], "unresolved")
                            panels.append(_panel(
                                reference_view,
                                f"Single-tool reference | Tool {tool_id}\n{label}\n{status}",
                            ))
                            continue
                        reference_view.thumbnail((PREVIEW_SIZE, height), Image.Resampling.LANCZOS)
                        ref_title = f"Single-tool reference | Tool {tool_id}"
                    else:
                        reference_view = Image.new("RGB", (1, 1), "#222222")
                        ref_title = f"Tool {tool_id} | No local single-tool reference"
                    reference_panel = _panel(reference_view, ref_title, height=height)
                    combined = Image.new("RGB", (PREVIEW_SIZE, reference_panel.height + tool_panel.height), "#222222")
                    combined.paste(reference_panel, (0, 0))
                    combined.paste(tool_panel, (0, reference_panel.height))
                    tool_panel = combined
                panels.append(tool_panel)
            _save_png(_sheet(panels, min(3, len(panels))), self.directory / overview)

        def index_text(archive: bool) -> str:
            def line(entry: tuple[str, Path | None, Path | None]) -> str:
                description, current, saved = entry
                path = saved if archive else current
                return f"{description} | {path.as_posix()}" if path is not None else description

            return "\n".join([
                self.title,
                f"Decision: {decision}",
                f"Configured prompts: {', '.join(self.prompts)}",
                f"Raw image: {self.raw_path.as_posix() if archive else 'raw.png'}",
                f"Overview: {overview.as_posix() if archive else 'overview.png'}",
                f"Overlapping assigned pixels: {int(np.count_nonzero(overlap))}",
                f"Depth order: {', '.join(state.depth_order) or 'unset'}",
                "",
                "DECLARED TOOLS",
                *(line(entry) for entry in tool_lines),
                *(["", "SINGLE-TOOL REFERENCES", *(line(entry) for entry in reference_lines)] if reference_lines else []),
                "",
                "CANDIDATES",
                *(line(entry) for entry in candidate_lines),
                "",
            ])

        index = index_text(archive=True)
        if index == self.previous_index:
            return
        self.revision += 1
        snapshot = self.revision_dir / f"{self.revision:04d}.png"
        header = (
            f"Revision {self.revision:04d} | {command or 'initial review'}\n"
            f"Paths relative to {self.directory}\n"
            f"Saved overview: {snapshot.relative_to(self.directory).as_posix()}\n\n"
        )
        for destination, source in current_assets.items():
            if self.current_assets.get(destination) != source or not (self.directory / destination).is_file():
                _publish_copy(self.directory / source, self.directory / destination)
        for path in self.previous_files - current_assets.keys():
            (self.directory / path).unlink(missing_ok=True)
        try:
            os.link(self.directory / overview, snapshot)
        except OSError:
            _publish_copy(self.directory / overview, snapshot)
        atomic_write_text(self.revision_dir / f"{self.revision:04d}.txt", header + index)
        atomic_write_text(self.directory / "index.txt", header + index_text(archive=False))
        self.previous_index = index
        self.current_assets = current_assets
        self.previous_files = set(current_assets)
