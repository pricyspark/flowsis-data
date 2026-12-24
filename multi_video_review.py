"""Review independent tool tracks on one shared physical video."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

import numpy as np

from annotations import write_csv
from masks import load_mask_bundle, save_mask_bundle
from video_annotation import VideoReviewer
from video_backend import Sam3VideoBackend
from video_data import (
    FRAME_FIELDS,
    TRACK_FIELDS,
    Mask,
    VideoLog,
    file_hash,
    frame_mask_bundle,
    frame_review_status,
    frame_tools,
    read_mask,
    resolve_path,
    tool_annotations,
    track_frame,
    track_video,
    validate_video_frames,
    video_tools,
)
from video_ui import render_tool_overview


class MultiToolVideoReviewer(VideoReviewer):
    def __init__(
        self,
        args: argparse.Namespace,
        video: dict[str, str],
        all_frames: list[dict[str, str]],
        backend: Sam3VideoBackend,
        number: int,
        tool: dict[str, str],
        *,
        initial_frame: int | None = None,
    ):
        args = argparse.Namespace(**vars(args))
        if args.preview_dir == args.data_dir / "previews/videos":
            args.preview_dir = args.review_preview_dir / "snapshots"
        self.parent_video = video
        self.parent_frames = sorted(
            (row for row in all_frames if row["Video ID"] == video["Video ID"]),
            key=lambda row: int(row["Frame Index"]),
        )
        self.parent_all_frames = all_frames
        self.video_number = number
        track = track_video(video, tool)
        super().__init__(
            args, track, [track_frame(row, track) for row in self.parent_frames], backend
        )
        self.initial_frame = initial_frame
        self.saved_states = [
            {field: row.get(field, "") for field in TRACK_FIELDS} for row in self.frames
        ]
        self.file_review = args.file_review is not False
        self.stay = True
        print(f"Active tool {tool['Tool ID']}: {tool['Tool Name']}. Use tool ID to switch tracks.")

    @property
    def number(self) -> int:
        return self.video_number

    def progress(self, start: int, stop: int) -> list[int]:
        pending = super().progress(start, stop)
        counts = {tool["Tool ID"]: 0 for tool in video_tools(self.parent_video)}
        for parent in self.parent_frames[start:stop + 1]:
            for tool, annotation in frame_tools(self.parent_video, parent):
                if annotation["Review Status"] == "accepted" and self.log.acceptance_matches(
                    self.root, self.parent_video, annotation
                ):
                    counts[tool["Tool ID"]] += 1
        print("All tracks: " + ", ".join(
            f"Tool {tool_id}: {count}/{stop - start + 1} accepted"
            for tool_id, count in counts.items()
        ))
        return pending

    def is_finished(self) -> bool:
        return all(
            annotation["Review Status"] == "rejected"
            or (
                annotation["Review Status"] == "accepted"
                and self.log.acceptance_matches(self.root, self.parent_video, annotation)
            )
            for row in self.parent_frames
            for _, annotation in frame_tools(self.parent_video, row)
        )

    def valid_tool(self, tool_id: str) -> bool:
        return any(tool["Tool ID"] == tool_id for tool in video_tools(self.parent_video))

    def other_tool_mask(self, index: int, tool_id: str) -> Mask:
        if tool_id != self.video["Tool ID"]:
            for tool, annotation in frame_tools(self.parent_video, self.parent_frames[index]):
                if tool["Tool ID"] == tool_id:
                    return read_mask(
                        self.root,
                        annotation,
                        (int(self.video["Height"]), int(self.video["Width"])),
                    )
        return super().other_tool_mask(index, tool_id)

    def review_overlays(self, index: int, mask: Mask) -> list[tuple[Mask, str]]:
        overlays = []
        for tool, annotation in frame_tools(self.parent_video, self.parent_frames[index]):
            active = tool["Tool ID"] == self.video["Tool ID"]
            pixels = mask if active else read_mask(self.root, annotation, mask.shape)
            label = f"Tool {tool['Tool ID']} ({tool['Tool Name']})"
            label += (
                f" | {annotation['Review Status']} | "
                f"{annotation.get('Visibility') or 'unresolved'} | "
                f"anchor {'yes' if annotation.get('Anchor Path') else 'no'}"
            )
            if active:
                label += " | ACTIVE"
            overlays.append((pixels, label))
        return overlays

    def preview_context(
        self, image: Image.Image, index: int, mask: Mask,
    ) -> tuple[Image.Image, str, dict[str, object]]:
        overview, overlap = render_tool_overview(
            image, self.review_overlays(index, mask), self.args.preview_size
        )
        records = []
        for tool, annotation in frame_tools(self.parent_video, self.parent_frames[index]):
            path = annotation.get("Mask Path") or ""
            records.append({
                "tool_id": tool["Tool ID"],
                "status": annotation["Review Status"],
                "visibility": annotation.get("Visibility") or "",
                "mask_path": path,
                "mask_sha256": file_hash(resolve_path(self.root, path)) if path else "",
            })
        label = f"Frame {index} | " + " ".join(
            f"{i}:{record['tool_id']}" for i, record in enumerate(records)
        ) + f" | overlap {overlap}px"
        return overview, label, {"tools": records, "overlap_pixels": overlap}

    def combined_path(self, index: int) -> Path:
        return self.args.mask_dir / self.parent_video["Video ID"] / f"{index:06d}.npz"

    def remember(self, index: int, *paths: Path) -> None:
        # Undo restores the combined bundle along with individual track files.
        parent_path = self.parent_frames[index].get("Mask Path")
        combined = resolve_path(self.root, parent_path) if parent_path else self.combined_path(index)
        super().remember(index, *paths, combined)

    def save(
        self, index: int, mask: Mask, decision: str, *,
        visibility: str = "", anchor: bool = False, action: str = "review",
        **details: object,
    ) -> None:
        if decision == "accepted" and mask.any():
            for tool, annotation in frame_tools(self.parent_video, self.parent_frames[index]):
                if tool["Tool ID"] == self.video["Tool ID"] or annotation["Review Status"] != "accepted":
                    continue
                if np.any(mask & read_mask(self.root, annotation, mask.shape)):
                    raise ValueError(
                        f"Frame {index}: mask overlaps accepted Tool {tool['Tool ID']}. "
                        "Correct visible-pixel ownership before accepting."
                    )
        super().save(
            index, mask, decision, visibility=visibility, anchor=anchor, action=action,
            **details,
        )

    def flush(self) -> None:
        tool_id = self.video["Tool ID"]
        tool_count = len(video_tools(self.parent_video))
        default_state = {**dict.fromkeys(TRACK_FIELDS, ""), "Review Status": "pending"}
        obsolete: list[Path] = []
        changed: dict[int, dict[str, str]] = {}
        for index, (parent, track) in enumerate(zip(self.parent_frames, self.frames, strict=True)):
            state = {field: track.get(field, "") for field in TRACK_FIELDS}
            if self.saved_states[index] == state:
                continue
            annotations = tool_annotations(parent)
            changed[index] = state
            if state == default_state:
                annotations.pop(tool_id, None)
            else:
                annotations[tool_id] = state
            status = frame_review_status(annotations, tool_count)
            accepted = status == "accepted"
            updated = {
                **parent,
                "Tool Annotations": json.dumps(annotations, sort_keys=True) if annotations else "",
                "Review Status": status,
                "Reviewed": str(accepted).upper() if annotations else "",
                "Annotation Complete": str(accepted).upper() if annotations else "",
            }
            if accepted:
                masks, identities = frame_mask_bundle(self.root, self.parent_video, updated)
                path = self.combined_path(index)
                # Preserve an existing identical bundle, including after undo or anchor-only edits.
                same_bundle = False
                if path.is_file():
                    try:
                        bundle = load_mask_bundle(path)
                        same_bundle = (
                            tuple(identities) == bundle.identities
                            and np.array_equal(masks, bundle.masks)
                            and bundle.ignore is None
                        )
                    except (ValueError, OSError):
                        pass
                if not same_bundle:
                    save_mask_bundle(path, masks, identities)
                updated["Mask Path"] = path.resolve().relative_to(self.root).as_posix()
            elif parent.get("Mask Path"):
                obsolete.append(resolve_path(self.root, parent["Mask Path"]))
                updated["Mask Path"] = ""
            parent.update(updated)
        write_csv(self.args.frame_manifest, self.parent_all_frames, FRAME_FIELDS)
        for index, state in changed.items():
            self.saved_states[index] = state
        for path in obsolete:
            path.unlink(missing_ok=True)


def review_multi_video(
    args: argparse.Namespace,
    video: dict[str, str],
    frames: list[dict[str, str]],
    backend: Sam3VideoBackend,
    number: int,
) -> bool:
    if args.auto_accept:
        raise ValueError("Multi-tool video review requires explicit per-tool acceptance.")
    root = args.manifest.parent.resolve()
    selected = [row for row in frames if row["Video ID"] == video["Video ID"]]
    validate_video_frames(root, video, selected, check_files=False, check_masks=False)
    tools = video_tools(video)
    by_id = {tool["Tool ID"]: tool for tool in tools}
    log = VideoLog(args.review_log)
    unfinished = {
        tool["Tool ID"]
        for row in selected
        for tool, annotation in frame_tools(video, row)
        if annotation["Review Status"] != "rejected"
        and not (
            annotation["Review Status"] == "accepted"
            and log.acceptance_matches(root, video, annotation)
        )
    }
    if not unfinished and not (args.stay_on_video or args.video is not None or args.video_id):
        print(f"Finished video {number}. Moving to the next video.")
        return True
    tool_id = args.tool_id or next(
        (key for key in by_id if key in unfinished), next(iter(by_id))
    )
    if tool_id not in by_id:
        raise ValueError(f"Unknown tool {tool_id}; choose from {', '.join(by_id)}.")
    print("Declared tools: " + ", ".join(f"{key} ({tool['Tool Name']})" for key, tool in by_id.items()))
    print(
        "Review each tool using p, g, prop, preview, accept, or absent/occluded. "
        "Use tool ID to switch tracks."
    )
    initial_frame = None
    while True:
        reviewer = MultiToolVideoReviewer(
            args, video, frames, backend, number, by_id[tool_id], initial_frame=initial_frame
        )
        if not reviewer.run():
            return False
        if reviewer.switch_tool is None:
            return True
        tool_id, initial_frame = reviewer.switch_tool, reviewer.switch_frame
