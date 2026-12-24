"""Video intake, timestamp-preserving extraction, and frame storage."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
from typing import TypeAlias, cast
from uuid import uuid4
from urllib.parse import quote

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from annotations import (
    atomic_write_text,
    CAPTURE_SESSION_FIELD,
    VIDEO_MANIFEST_FIELDS as VIDEO_FIELDS,
    VIDEO_FRAME_FIELDS as FRAME_FIELDS,
    parse_bool,
    read_csv,
    stable_media_id,
    tool_metadata,
    write_csv,
)
from masks import load_mask_bundle, mask2xywh, mask_overlap, save_mask_bundle

Mask: TypeAlias = NDArray[np.bool_]
AcceptedVersion: TypeAlias = tuple[str, str, str, str, str]


def video_numbers(manifest: Path, videos: list[dict[str, str]]) -> dict[str, int]:
    """Persist display numbers, retaining retired IDs so numbers are never reused."""
    path = manifest.with_suffix(".numbers.json")
    numbers: dict[str, int] = {}
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            raise ValueError(f"Invalid video-number registry: {path}")
        for video_id, number in saved.items():
            if not isinstance(video_id, str) or type(number) is not int or number < 1:
                raise ValueError(f"Invalid video-number entry in {path}")
            numbers[video_id] = number
        if len(set(numbers.values())) != len(numbers):
            raise ValueError(f"Duplicate video numbers in {path}")
    ids = [video["Video ID"] for video in videos]
    if len(set(ids)) != len(ids):
        raise ValueError("Video IDs must be unique.")
    changed = False
    next_number = max(numbers.values(), default=0) + 1
    for video_id in ids:
        if video_id not in numbers:
            numbers[video_id] = next_number
            next_number += 1
            changed = True
    if changed:
        atomic_write_text(path, json.dumps(numbers, indent=2) + "\n")
    return numbers


def select_videos(
    args: argparse.Namespace, videos: list[dict[str, str]]
) -> list[tuple[int, dict[str, str]]]:
    numbers = video_numbers(args.manifest, videos)
    selected = sorted(
        (numbers[video["Video ID"]], video)
        for video in videos
        if (args.video is None or numbers[video["Video ID"]] == args.video)
        and (not args.video_id or video["Video ID"] == args.video_id)
    )
    if not selected:
        if args.video is not None:
            raise ValueError(
                f"Unknown video number {args.video}. "
                "Run python annotate.py list-videos."
            )
        if videos:
            raise ValueError(
                "No matching video. Run python annotate.py list-videos "
                "and select a number with --video."
            )
        raise ValueError("No prepared videos. Run python annotate.py prepare-videos.")
    return selected


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a relative path inside the repository: {value}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Path leaves the repository: {value}")
    return resolved


def write_frame_png(
    image: Image.Image, destination: Path, expected_hash: str | None = None
) -> None:
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        image.save(temporary, format="PNG")
        if expected_hash is not None and file_hash(temporary) != expected_hash:
            raise ValueError(
                f"Recreated frame differs from its original: {destination.name}."
            )
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def restore_frame_cache(root: Path, sources: set[str]) -> None:
    """Rebuild cached frames from the synchronized manifests without editing them."""
    from dataset_merge import is_frame_cache_path

    videos = read_csv(root / "video_manifest.csv")
    frames: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in read_csv(root / "video_frame_manifest.csv"):
        if is_frame_cache_path(row.get("Filepath", "")):
            frames[row["Video ID"]].append(row)
    with ThreadPoolExecutor(max_workers=4) as workers:
        jobs = [
            workers.submit(restore_video_frames, root, video, frames[video["Video ID"]])
            for video in videos
            if video["Filepath"] in sources and video["Video ID"] in frames
        ]
        for job in jobs:
            job.result()


def restore_video_frames(
    root: Path, video: dict[str, str], rows: list[dict[str, str]]
) -> None:
    relative = video["Filepath"]
    pending: dict[int, tuple[dict[str, str], Path]] = {}
    for row in rows:
        target = resolve_path(root, row["Filepath"])
        if not target.is_file() or file_hash(target) != row["Frame SHA256"]:
            pending[int(row["Frame Index"])] = (row, target)
    if not pending:
        return

    import av

    source = resolve_path(root, relative)
    if file_hash(source) != video["Source SHA256"]:
        raise ValueError(f"Source checksum differs from the manifest: {relative}.")
    print(f"Restoring {len(pending)} cached frames from {relative}.", flush=True)
    try:
        with av.open(str(source)) as container:
            for index, decoded in enumerate(container.decode(video=0)):
                entry = pending.pop(index, None)
                if entry is None:
                    continue
                row, target = entry
                if decoded.is_corrupt or decoded.time != float(row["Timestamp Seconds"]):
                    raise ValueError(
                        f"Decoded timestamp or frame differs at index {index}."
                    )
                target.parent.mkdir(parents=True, exist_ok=True)
                write_frame_png(
                    decoded.to_image().convert("RGB"), target, row["Frame SHA256"]
                )
                if not pending:
                    break
    except (ValueError, av.FFmpegError) as error:
        raise ValueError(
            f"Could not restore frames for {relative}: {error} "
            "Use the dataset extraction environment and retry the pull."
        ) from error
    if pending:
        raise ValueError(f"Source {relative} ended before frame {min(pending)}.")


class VideoLog:
    def __init__(self, path: Path):
        self.path = path
        self.decisions: dict[str, str] = {}
        self.accepted_versions: dict[str, AcceptedVersion] = {}
        self._mask_hashes: dict[Path, tuple[tuple[int, int, int, int, int], str]] = {}
        if path.is_file():
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        record = json.loads(line)
                        self._update(str(record["key"]), str(record["decision"]), record)

    def _update(self, key: str, decision: str, details: dict[str, object]) -> None:
        undo = details.get("action") == "undo"
        if undo and details.get("decision_missing"):
            self.decisions.pop(key, None)
            self.accepted_versions.pop(key, None)
            return
        self.decisions[key] = decision
        if decision != "accepted" or (undo and details.get("acceptance_missing")):
            self.accepted_versions.pop(key, None)
        elif details.get("action") not in {"set_anchor", "remove_anchor", "skip"}:
            self.accepted_versions[key] = (
                str(details.get("mask_sha256", "")),
                str(details.get("mask_path", "")),
                str(details.get("visibility", "")),
                str(details.get("extraction_id", "")),
                str(details.get("frame_sha256", "")),
            )

    def acceptance_matches(
        self, root: Path, video: dict[str, str], row: dict[str, str]
    ) -> bool:
        version = self.accepted_versions.get(row["Frame ID"])
        path = row.get("Mask Path")
        if not version or not version[0] or not path:
            return False
        source = resolve_path(root, path)
        if not source.is_file():
            return False
        stat = source.stat()
        signature = (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )
        cached = self._mask_hashes.get(source)
        if cached is None or cached[0] != signature:
            cached = (signature, file_hash(source))
            self._mask_hashes[source] = cached
        return version == (
            cached[1],
            path,
            row.get("Visibility", ""),
            video["Extraction ID"],
            row["Frame SHA256"],
        )

    def validate_acceptance(
        self, root: Path, video: dict[str, str], row: dict[str, str]
    ) -> None:
        version = self.accepted_versions.get(row["Frame ID"])
        if version and version[0] and not self.acceptance_matches(root, video, row):
            raise ValueError(
                f"Accepted frame {row['Frame Index']} changed since acceptance; "
                "preview and reaccept its current mask."
            )

    def append(self, key: str, decision: str, **details: object) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps({"key": key, "decision": decision, **details}) + "\n"
            )
        self._update(key, decision, details)

    def restore_decision(
        self,
        key: str,
        decision: str | None,
        version: AcceptedVersion | None,
        command: str,
    ) -> None:
        details: dict[str, object] = {
            "action": "undo",
            "command": command,
            "decision_missing": decision is None,
            "acceptance_missing": version is None,
        }
        if version is not None:
            details.update(
                zip(
                    (
                        "mask_sha256", "mask_path", "visibility",
                        "extraction_id", "frame_sha256",
                    ),
                    version,
                    strict=True,
                )
            )
        self.append(key, decision or "pending", **details)


# Shared extraction fields are stored once. Each declared tool has its own
# mask, visibility, anchor and review decision on the physical frame.
TRACK_FIELDS = tuple(
    field
    for field in FRAME_FIELDS
    if field not in {
        "Video Number", "Frame Index", "Timestamp Seconds", "Filepath",
        "Video ID", "Frame ID", "Frame SHA256", "Tool Annotations",
    }
)
TOOL_FIELDS = ("Tool ID", "Tool Class", "Tool Name", "Manufacturer", "Confidence")


def video_tools(video: dict[str, str]) -> list[dict[str, str]]:
    if not video.get("Tool Metadata"):
        return [video]
    tools = json.loads(video["Tool Metadata"])
    if (
        not isinstance(tools, list)
        or len(tools) < 2
        or any(
            not isinstance(tool, dict)
            or set(tool) != set(TOOL_FIELDS)
            or any(not isinstance(value, str) for value in tool.values())
            or not tool["Tool ID"].strip()
            for tool in tools
        )
        or len({tool["Tool ID"] for tool in tools}) != len(tools)
    ):
        raise ValueError("Invalid multi-tool video declaration.")
    return cast(list[dict[str, str]], tools)


def track_video(video: dict[str, str], tool: dict[str, str]) -> dict[str, str]:
    return {
        **video,
        **{field: tool[field] for field in TOOL_FIELDS},
        "Video ID": f"{video['Video ID']}/tool-{quote(tool['Tool ID'], safe='')}",
        "Tool Metadata": "",
        "Parent Video ID": video["Video ID"],
    }


def tool_annotations(row: dict[str, str]) -> dict[str, dict[str, str]]:
    annotations = json.loads(row.get("Tool Annotations") or "{}")
    if not isinstance(annotations, dict) or any(
        not isinstance(annotation, dict)
        or set(annotation) - set(TRACK_FIELDS)
        or any(not isinstance(value, str) for value in annotation.values())
        or annotation.get("Review Status") not in {"pending", "accepted", "rejected"}
        for annotation in annotations.values()
    ):
        raise ValueError(f"Invalid tool annotations for frame {row['Frame ID']}.")
    return cast(dict[str, dict[str, str]], annotations)


def frame_review_status(annotations: dict[str, dict[str, str]], tool_count: int) -> str:
    statuses = [annotation["Review Status"] for annotation in annotations.values()]
    if "rejected" in statuses:
        return "rejected"
    if len(statuses) == tool_count and all(status == "accepted" for status in statuses):
        return "accepted"
    return "pending"


def track_frame(row: dict[str, str], track: dict[str, str]) -> dict[str, str]:
    result = {
        **row,
        **dict.fromkeys(TRACK_FIELDS, ""),
        **tool_annotations(row).get(track["Tool ID"], {}),
    }
    result.update(
        {
            "Video ID": track["Video ID"],
            "Frame ID": f"{track['Video ID']}:{row['Frame Index']}",
            "Tool Annotations": "",
            "Review Status": result["Review Status"] or "pending",
        }
    )
    return result


def frame_tools(
    video: dict[str, str], row: dict[str, str]
) -> list[tuple[dict[str, str], dict[str, str]]]:
    """Return metadata and annotation for each physical tool on a frame."""
    if not video.get("Tool Metadata"):
        return [(video, row)]
    return [
        (tool, track_frame(row, track_video(video, tool)))
        for tool in video_tools(video)
    ]


def frame_mask_bundle(
    root: Path, video: dict[str, str], row: dict[str, str]
) -> tuple[Mask, list[str]]:
    shape = (int(video["Height"]), int(video["Width"]))
    masks, identities = [], []
    for tool, annotation in frame_tools(video, row):
        mask = read_mask(root, annotation, shape)
        if mask.any():
            masks.append(mask)
            identities.append(f"tool-{tool['Tool ID']}")
    return (
        np.stack(masks) if masks else np.zeros((0, *shape), dtype=np.bool_),
        identities,
    )


def multi_acceptance_matches(
    root: Path, video: dict[str, str], row: dict[str, str], log: VideoLog
) -> bool:
    return all(
        annotation["Review Status"] == "accepted"
        and log.decisions.get(annotation["Frame ID"]) == "accepted"
        and log.acceptance_matches(root, video, annotation)
        for _, annotation in frame_tools(video, row)
    )


def prepare_videos(args: argparse.Namespace) -> None:
    import av

    declared = getattr(args, "tool_ids", None)
    if declared and (len(declared) < 2 or len(set(declared)) != len(declared)):
        raise ValueError("--tool-ids requires at least two distinct physical Tool IDs.")
    if declared and args.tool_id:
        raise ValueError("Use either --tool-id or --tool-ids.")
    declared_tools = (
        [tool_metadata(args.image_object_manifest, tool_id) for tool_id in declared]
        if declared else None
    )
    root = args.manifest.parent.resolve()
    videos = read_csv(args.manifest) if args.manifest.is_file() else []
    numbers = video_numbers(args.manifest, videos)
    for video in videos:
        video["Video Number"] = str(numbers[video["Video ID"]])
    target_id = args.video_id
    if args.video is not None:
        target_id = select_videos(args, videos)[0][1]["Video ID"]
    frames = read_csv(args.frame_manifest) if args.frame_manifest.is_file() else []
    for row in frames:
        row["Video Number"] = str(numbers[row["Video ID"]])
    log = VideoLog(args.review_log)
    paths = sorted(
        path
        for path in args.video_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".mp4"
    )
    if not paths:
        raise ValueError(f"No MP4 videos found under {args.video_dir}.")
    for source in paths:
        relative = source.resolve().relative_to(root).as_posix()
        existing = next((row for row in videos if row["Filepath"] == relative), None)
        video_id = (
            existing["Video ID"] if existing else stable_media_id("video", relative)
        )
        if target_id and video_id != target_id:
            continue
        parts = source.relative_to(args.video_dir).parts
        if (
            declared and args.video_dir.resolve() == root / "videos"
            and len(parts) > 1 and parts[0] != "multi"
        ):
            continue
        multi_source = (
            Path(relative).parts[:2] == ("videos", "multi") or parts[0] == "multi"
        )
        tools: list[dict[str, str]] | None = None
        if multi_source or declared or (existing and existing.get("Tool Metadata")):
            if args.tool_id:
                raise ValueError("Use --tool-ids for multi-tool videos.")
            if declared_tools:
                tools = declared_tools
            elif existing:
                tools = [
                    tool_metadata(args.image_object_manifest, tool["Tool ID"])
                    for tool in video_tools(existing)
                ]
            else:
                print(f"Skipping undeclared multi-tool video {relative}; supply --tool-ids.")
                continue
            if existing and (
                not existing.get("Tool Metadata")
                or {
                    tool["Tool ID"]: (tool["Tool Class"], tool["Tool Name"])
                    for tool in video_tools(existing)
                } != {
                    tool["Tool ID"]: (tool["Tool Class"], tool["Tool Name"])
                    for tool in tools
                }
            ):
                raise ValueError(f"{relative}: video tool declarations disagree with saved metadata.")
            metadata = dict.fromkeys(TOOL_FIELDS, "")
            metadata["Tool Metadata"] = json.dumps(tools)
        else:
            tool_id = args.tool_id or (parts[0] if len(parts) > 1 else "")
            if not tool_id:
                raise ValueError("Put videos under videos/<Tool ID>/ or supply --tool-id.")
            metadata = tool_metadata(args.image_object_manifest, tool_id)
            if existing and any(
                existing.get(field) != metadata[field]
                for field in ("Tool ID", "Tool Class", "Tool Name")
            ):
                raise ValueError(f"{relative}: video identity disagrees with image metadata.")
        digest = file_hash(source)
        if existing and existing.get("Source SHA256") != digest and not args.reextract:
            raise ValueError(
                f"{relative} changed. Use --reextract to invalidate annotations and extract again."
            )
        video = existing or dict.fromkeys(VIDEO_FIELDS, "")
        if not existing:
            video.update(
                {
                    **metadata,
                    "Video ID": video_id,
                    "Filepath": relative,
                    CAPTURE_SESSION_FIELD: args.capture_session_id
                    or f"video-session-{video_id}",
                    "Condition": args.condition,
                }
            )
            videos.append(video)
            numbers = video_numbers(args.manifest, videos)
            video["Video Number"] = str(numbers[video_id])
        video["Manufacturer"] = metadata["Manufacturer"]
        if tools is not None:
            fresh = {tool["Tool ID"]: tool for tool in tools}
            video["Tool Metadata"] = json.dumps(
                [fresh[tool["Tool ID"]] for tool in video_tools(video)]
            )
        label = f"Video {video['Video Number']} ({relative})"
        old_frames = [row for row in frames if row["Video ID"] == video_id]
        previous_filepaths = {row["Filepath"] for row in old_frames}
        if args.reextract:
            for row in old_frames:
                if video.get("Tool Metadata"):
                    for _, annotation in frame_tools(video, row):
                        log.append(annotation["Frame ID"], "pending", action="reextract")
                        for field in ("Mask Path", "Anchor Path"):
                            if annotation.get(field):
                                resolve_path(root, annotation[field]).unlink(missing_ok=True)
                log.append(row["Frame ID"], "pending", action="reextract")
                for field in ("Mask Path", "Anchor Path"):
                    if row.get(field):
                        resolve_path(root, row[field]).unlink(missing_ok=True)
            frames = [row for row in frames if row["Video ID"] != video_id]
            old_frames = []
        video.update(
            {
                "Source SHA256": digest,
                "Extraction ID": (
                    uuid4().hex
                    if args.reextract
                    else video.get("Extraction ID") or uuid4().hex
                ),
                "Extraction Complete": "FALSE",
            }
        )
        write_csv(args.manifest, videos, VIDEO_FIELDS)
        write_csv(args.frame_manifest, frames, FRAME_FIELDS)
        by_index = {int(row["Frame Index"]): row for row in old_frames}
        frame_dir = args.frame_dir / video_id
        frame_dir.mkdir(parents=True, exist_ok=True)
        count, previous_time = 0, -math.inf
        with av.open(str(source)) as container:
            if len(container.streams.video) != 1:
                raise ValueError(f"Expected exactly one video stream: {relative}")
            stream = container.streams.video[0]
            reported_count = stream.frames
            video["FPS"] = (
                str(float(stream.average_rate)) if stream.average_rate else ""
            )
            for index, decoded in enumerate(container.decode(stream)):
                timestamp = decoded.time
                if (
                    timestamp is None
                    or not math.isfinite(timestamp)
                    or timestamp < previous_time
                    or decoded.is_corrupt
                ):
                    raise ValueError(
                        f"Invalid timestamp or corrupt frame {index} in {relative}."
                    )
                previous_time = timestamp
                image = decoded.to_image().convert("RGB")
                if index == 0:
                    video["Width"], video["Height"] = str(image.width), str(
                        image.height
                    )
                elif image.size != (int(video["Width"]), int(video["Height"])):
                    raise ValueError(
                        "Video frame dimensions changed within the stream."
                    )
                destination = frame_dir / f"{index:06d}.png"
                filepath = destination.resolve().relative_to(root).as_posix()
                row = by_index.get(index)
                if row and (
                    row["Filepath"] != filepath
                    or float(row["Timestamp Seconds"]) != timestamp
                ):
                    raise ValueError("Extraction settings changed; use --reextract.")
                if destination.is_file() and row:
                    if file_hash(destination) != row["Frame SHA256"]:
                        raise ValueError(f"Frame {filepath} changed; use --reextract.")
                else:
                    write_frame_png(
                        image, destination, row["Frame SHA256"] if row else None
                    )
                if row is None:
                    row = dict.fromkeys(FRAME_FIELDS, "")
                    row.update(
                        {
                            "Video Number": video["Video Number"],
                            "Video ID": video_id,
                            "Frame Index": str(index),
                            "Timestamp Seconds": repr(timestamp),
                            "Filepath": filepath,
                            "Frame ID": f"{video_id}:{index}",
                            "Frame SHA256": file_hash(destination),
                            "Review Status": "pending",
                        }
                    )
                    frames.append(row)
                count += 1
                if count % 100 == 0:
                    write_csv(args.frame_manifest, frames, FRAME_FIELDS)
                    print(f"{label}: extracted {count} frames.")
        if reported_count and count != reported_count:
            raise ValueError(
                f"Decoded {count} frames, but the MP4 declares {reported_count}; extraction is incomplete."
            )
        if not count:
            raise ValueError(f"Video contains no decoded frames: {relative}")
        if any(index >= count for index in by_index) or file_hash(source) != digest:
            raise ValueError(
                "Video changed or extraction is incomplete; use --reextract."
            )
        if args.reextract:
            current_filepaths = {
                row["Filepath"] for row in frames if row["Video ID"] == video_id
            }
            for filepath in previous_filepaths - current_filepaths:
                path = resolve_path(root, filepath)
                if path.is_relative_to(frame_dir.resolve()):
                    path.unlink(missing_ok=True)
        video.update({"Frame Count": str(count), "Extraction Complete": "TRUE"})
        write_csv(args.frame_manifest, frames, FRAME_FIELDS)
        write_csv(args.manifest, videos, VIDEO_FIELDS)
        print(f"Prepared {label}: {count} independently loadable PNG frames.")


def read_frame(root: Path, row: dict[str, str]) -> Image.Image:
    path = resolve_path(root, row["Filepath"])
    if file_hash(path) != row["Frame SHA256"]:
        raise ValueError(
            f"Frame {row['Frame Index']} changed; reextract before annotating."
        )
    with Image.open(path) as image:
        return image.convert("RGB")


def read_mask(root: Path, row: dict[str, str], shape: tuple[int, int]) -> Mask:
    if not row.get("Mask Path"):
        return np.zeros(shape, dtype=np.bool_)
    bundle = load_mask_bundle(resolve_path(root, row["Mask Path"]))
    if bundle.masks.shape[1:] != shape or len(bundle.masks) > 1:
        raise ValueError(
            "Single-tool frame bundle has invalid dimensions or mask count."
        )
    return (
        bundle.masks[0].copy() if len(bundle.masks) else np.zeros(shape, dtype=np.bool_)
    )


def save_frame_mask(
    root: Path,
    row: dict[str, str],
    video: dict[str, str],
    mask_dir: Path,
    mask: Mask,
    *,
    decision: str,
    visibility: str = "",
    anchor: bool = False,
) -> None:
    shape = (int(video["Height"]), int(video["Width"]))
    if mask.shape != shape:
        raise ValueError("Mask must match the extracted frame dimensions.")
    if decision == "accepted":
        positive = visibility in {"clear", "partial", "severe"}
        if visibility not in {
            "clear",
            "partial",
            "severe",
            "occluded",
            "absent",
        } or positive != bool(mask.any()):
            raise ValueError(
                "Review a visible mask or explicitly mark the frame absent/occluded."
            )
    path = mask_dir / video["Video ID"] / f"{int(row['Frame Index']):06d}.npz"
    masks = mask[None] if mask.any() else np.zeros((0, *shape), dtype=np.bool_)
    identity = f"tool-{video['Tool ID']}"
    save_mask_bundle(path, masks, [identity] if mask.any() else [])
    box = mask2xywh(mask)
    row.update(
        {
            "Mask Path": path.resolve().relative_to(root).as_posix(),
            "Mask Index": "0" if mask.any() else "-1",
            "Visibility": visibility,
            "Review Status": decision,
            "BBox X": str(box[0]) if box else "",
            "BBox Y": str(box[1]) if box else "",
            "BBox Width": str(box[2]) if box else "",
            "BBox Height": str(box[3]) if box else "",
        }
    )
    reviewed = decision == "accepted"
    class_valid = reviewed and bool(mask.any()) and visibility != "severe"
    row.update(
        {
            "Reviewed": str(reviewed).upper(),
            "Annotation Complete": str(reviewed).upper(),
            "Mask Valid": str(reviewed and bool(mask.any())).upper(),
            "Class Valid": str(class_valid).upper(),
            "Base Valid": str(class_valid).upper(),
            "Visible": str(bool(mask.any())).upper(),
            "Annotation Confidence": "1.0" if reviewed else "",
        }
    )
    if anchor and mask.any():
        path = (
            mask_dir
            / "anchors"
            / video["Video ID"]
            / f"{int(row['Frame Index']):06d}.npz"
        )
        save_mask_bundle(path, mask[None], [identity])
        row["Anchor Path"] = path.resolve().relative_to(root).as_posix()
    elif reviewed and not mask.any():
        row["Anchor Path"] = ""


def validate_video_frames(
    root: Path,
    video: dict[str, str],
    frames: list[dict[str, str]],
    *,
    check_files: bool = True,
    check_masks: bool = True,
) -> None:
    if video.get("Tool Metadata"):
        tools = video_tools(video)
        ids = {tool["Tool ID"] for tool in tools}
        for row in frames:
            if (
                row["Video ID"] != video["Video ID"]
                or row["Frame ID"] != f"{video['Video ID']}:{row['Frame Index']}"
            ):
                raise ValueError("Frame identity disagrees with its video.")
            annotations = tool_annotations(row)
            if set(annotations) - ids:
                raise ValueError("Frame has annotations for an undeclared tool.")
            if row.get("Review Status") != frame_review_status(annotations, len(tools)):
                raise ValueError("Frame review status disagrees with its tool annotations.")
        for index, tool in enumerate(tools):
            track = track_video(video, tool)
            validate_video_frames(
                root, track, [track_frame(row, track) for row in frames],
                check_files=check_files and index == 0, check_masks=check_masks,
            )
        if check_masks:
            for row in frames:
                if row.get("Review Status") != "accepted":
                    continue
                if not row.get("Mask Path") or not all(
                    parse_bool(row.get(field)) for field in ("Reviewed", "Annotation Complete")
                ):
                    raise ValueError("Accepted multi-tool frame has incomplete annotation metadata.")
                masks, identities = frame_mask_bundle(root, video, row)
                bundle = load_mask_bundle(resolve_path(root, row["Mask Path"]))
                if (
                    bundle.identities != tuple(identities)
                    or not np.array_equal(bundle.masks, masks)
                    or mask_overlap(bundle.masks).any()
                    or (bundle.ignore is not None and bundle.ignore.any())
                ):
                    raise ValueError("Combined frame bundle disagrees with tool annotations.")
        return
    for field in (
        "Video ID",
        "Tool ID",
        "Tool Class",
        "Tool Name",
        "Confidence",
        CAPTURE_SESSION_FIELD,
        "Source SHA256",
        "Extraction ID",
    ):
        if not video.get(field, "").strip():
            raise ValueError(f"Video metadata requires {field}.")
    if not 0 <= float(video["Confidence"]) <= 1:
        raise ValueError("Video identification confidence must be from 0 to 1.")
    if not parse_bool(video.get("Extraction Complete")):
        raise ValueError("Video extraction is incomplete; run prepare-videos first.")
    count = int(video["Frame Count"])
    if count <= 0 or int(video["Width"]) <= 0 or int(video["Height"]) <= 0:
        raise ValueError(
            "Prepared video must have positive frame count and dimensions."
        )
    timestamps = [
        float(row["Timestamp Seconds"])
        for row in sorted(frames, key=lambda row: int(row["Frame Index"]))
    ]
    if any(not math.isfinite(value) for value in timestamps) or timestamps != sorted(
        timestamps
    ):
        raise ValueError("Frame timestamps must be finite and in presentation order.")
    if len(frames) != count or sorted(
        int(row["Frame Index"]) for row in frames
    ) != list(range(count)):
        raise ValueError("Frame manifest must contain each decoded frame exactly once.")
    for row in frames:
        if row["Video ID"] != video["Video ID"]:
            raise ValueError("Frame refers to a different video.")
        if row["Frame ID"] != f"{video['Video ID']}:{int(row['Frame Index'])}":
            raise ValueError("Frame ID disagrees with video and frame index.")
        for field in ("Mask Path", "Anchor Path"):
            value = row.get(field)
            if value and Path(value).suffix.lower() != ".npz":
                raise ValueError(
                    f"Frame {row['Frame Index']} has invalid {field} {value!r}; "
                    "expected a relative .npz path. Check the frame manifest "
                    "for shifted or corrupted columns."
                )
        if check_files:
            image = read_frame(root, row)
            if image.size != (int(video["Width"]), int(video["Height"])):
                raise ValueError(
                    "Extracted frame dimensions disagree with the video manifest."
                )
        if check_masks and row.get("Review Status") == "accepted":
            mask = read_mask(root, row, (int(video["Height"]), int(video["Width"])))
            positive = row.get("Visibility") in {"clear", "partial", "severe"}
            if not parse_bool(row.get("Reviewed")) or not parse_bool(
                row.get("Annotation Complete")
            ):
                raise ValueError("Accepted frame has incomplete annotation flags.")
            if positive != bool(mask.any()) or not row.get("Mask Path"):
                raise ValueError("Accepted frame visibility disagrees with its mask.")
            bundle = load_mask_bundle(resolve_path(root, row["Mask Path"]))
            if not mask.any() and row["Mask Index"] != "-1":
                raise ValueError(
                    "Nonvisible frame must not reference a positive mask index."
                )
            if row["Visibility"] not in {
                "clear",
                "partial",
                "severe",
                "occluded",
                "absent",
            }:
                raise ValueError("Accepted frame has invalid visibility.")
            class_valid = positive and row["Visibility"] != "severe"
            if (
                parse_bool(row.get("Visible")) != positive
                or parse_bool(row.get("Mask Valid")) != positive
                or parse_bool(row.get("Class Valid")) != class_valid
                or parse_bool(row.get("Base Valid")) != class_valid
            ):
                raise ValueError(
                    "Accepted frame annotation flags disagree with visibility."
                )
            recorded_box = (
                [
                    int(row[field])
                    for field in ("BBox X", "BBox Y", "BBox Width", "BBox Height")
                ]
                if positive
                else None
            )
            if mask2xywh(mask) != recorded_box:
                raise ValueError("Frame bounding box disagrees with the mask.")
            if mask.any() and (
                bundle.identities != (f"tool-{video['Tool ID']}",)
                or row["Mask Index"] != "0"
            ):
                raise ValueError(
                    "Accepted frame has an incorrect tool identity or mask index."
                )


def accepted_frame_runs(
    root: Path,
    video: dict[str, str],
    frames: list[dict[str, str]],
    log: VideoLog,
    *,
    min_frames: int = 1,
) -> list[list[dict[str, str]]]:
    """Return separate contiguous accepted runs, validating only retained assets."""
    if min_frames < 1:
        raise ValueError("Minimum video frames must be at least one.")
    ordered = sorted(frames, key=lambda row: int(row["Frame Index"]))
    runs: list[list[dict[str, str]]] = []
    current: list[dict[str, str]] = []
    for row in ordered:
        if (
            row.get("Review Status") != "accepted"
            or any(
                log.decisions.get(annotation["Frame ID"]) != "accepted"
                for _, annotation in frame_tools(video, row)
            )
        ):
            current = []
            continue
        if not current or int(row["Frame Index"]) != int(current[-1]["Frame Index"]) + 1:
            current = []
            runs.append(current)
        current.append(row)
    runs = [run for run in runs if len(run) >= min_frames]
    selected = [row for run in runs for row in run]
    if not selected:
        return []
    selected_ids = {row["Frame ID"] for row in selected}
    # Check the complete extraction structure, but only retained annotations.
    checked = [
        (
            row
            if row["Frame ID"] in selected_ids
            else dict(row, **{"Review Status": "pending"})
        )
        for row in ordered
    ]
    if video.get("Tool Metadata"):
        for row in checked:
            if row["Frame ID"] not in selected_ids:
                row["Tool Annotations"] = ""
    validate_video_frames(root, video, checked, check_files=False)
    for row in selected:
        if video.get("Tool Metadata"):
            if not multi_acceptance_matches(root, video, row, log):
                raise ValueError(
                    f"Accepted multi-tool frame {row['Frame Index']} changed since acceptance."
                )
        else:
            log.validate_acceptance(root, video, row)
        image = read_frame(root, row)
        if image.size != (int(video["Width"]), int(video["Height"])):
            raise ValueError(f"Dimensions disagree for frame {row['Frame Index']}.")
    return runs
