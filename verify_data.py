import argparse
import csv
import hashlib
import html
import json
import math
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import TypeGuard

from annotations import (
    is_background_image,
    normalize_label,
    numeric_sort_key,
    is_multi_tool_image,
    tool_id_summary,
    parse_bool,
    validate_instance_metadata,
)
from masks import load_mask_bundle, mask2xywh, mask_overlap
from verification_log import SampleReview, fingerprint, load_review_log, save_review_log

from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError


ROOT = Path(__file__).resolve().parent / "data"
MANIFEST_PATH = ROOT / "image_manifest.csv"
IMAGES_DIR = ROOT / "images"
REPORT_JSON_PATH = ROOT.parent / "verification_report.json"
REPORT_HTML_PATH = ROOT.parent / "verification_report.html"
REVIEW_LOG_PATH = ROOT / "visual_review_log.json"
IMAGE_EXTENSIONS = {".avif", ".jpeg", ".jpg", ".png", ".webp"}
EXPECTED_ANGLES = {
    4: set(range(0, 360, 90)),
    8: set(range(0, 360, 45)),
}
REQUIRED_COLUMNS = {
    "Tool IDs",
    "Image ID",
    "Sample ID",
    "Filepath",
    "Angle",
    "Time Taken",
}
AGENT_SCHEMA = {
    "type": "object",
    "properties": {
        "sample_reviews": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "sample_id": {"type": "string"},
                    "status": {"type": "string", "enum": ["pass", "review"]},
                    "summary": {"type": "string"},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "issues": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {
                                    "type": "string",
                                    "enum": [
                                        "possible_wrong_sample",
                                        "possible_wrong_angle",
                                        "tool_identity_mismatch",
                                        "image_quality",
                                        "other",
                                    ],
                                },
                                "filepath": {"type": "string"},
                                "reason": {"type": "string"},
                                "confidence": {
                                    "type": "number",
                                    "minimum": 0,
                                    "maximum": 1,
                                },
                            },
                            "required": ["type", "filepath", "reason", "confidence"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["sample_id", "status", "summary", "confidence", "issues"],
                "additionalProperties": False,
            },
        },
        "taxonomy_suggestions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "current_class": {"type": "string"},
                    "current_name": {"type": "string"},
                    "suggested_class": {"type": "string"},
                    "suggested_name": {"type": "string"},
                    "action": {
                        "type": "string",
                        "enum": ["keep", "rename", "merge", "split", "review"],
                    },
                    "reason": {"type": "string"},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                },
                "required": [
                    "current_class",
                    "current_name",
                    "suggested_class",
                    "suggested_name",
                    "action",
                    "reason",
                    "confidence",
                ],
                "additionalProperties": False,
            },
        },
    },
    "required": ["sample_reviews", "taxonomy_suggestions"],
    "additionalProperties": False,
}


def issue(severity: str, code: str, location: str, message: str) -> dict[str, str]:
    return {
        "severity": severity,
        "code": code,
        "location": location,
        "message": message,
    }


def load_manifest(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError("The manifest does not have a header row.")
        rows = [
            {column: row.get(column) or "" for column in reader.fieldnames}
            for row in reader
        ]
        return reader.fieldnames, rows


def resolved_manifest_image(filepath: str) -> Path | None:
    relative = PurePosixPath(filepath)
    if relative.is_absolute() or ".." in relative.parts:
        return None
    path = (ROOT / Path(*relative.parts)).resolve()
    try:
        path.relative_to(IMAGES_DIR.resolve())
    except ValueError:
        return None
    return path


def validate_image_annotations(
    image: dict[str, str],
    instances: list[dict[str, str]],
    tracked_files: set[str] | None = None,
) -> list[dict[str, str]]:
    """Check reviewed instance rows against their shared mask bundle."""
    location = image["Filepath"]
    try:
        complete = [parse_bool(row.get("Annotation Complete")) for row in instances]
        if not any(complete):
            return []
        if not all(complete):
            raise ValueError("Completed image has unresolved instance rows.")
        validate_instance_metadata(instances)
        visible = []
        for row in instances:
            state = row.get("Visibility", "")
            if state not in {"clear", "partial", "severe", "occluded", "absent"}:
                raise ValueError("Completed instance has invalid visibility.")
            positive = state in {"clear", "partial", "severe"}
            if parse_bool(row.get("Reviewed")) != positive:
                raise ValueError(
                    "Visible instances require reviewed masks; nonvisible instances must be metadata-only."
                )
            if (
                parse_bool(row.get("Visible")) != positive
                or parse_bool(row.get("Mask Valid")) != positive
            ):
                raise ValueError("Visibility and mask validity flags disagree.")
            class_valid = positive and state != "severe"
            if (
                parse_bool(row.get("Class Valid")) != class_valid
                or parse_bool(row.get("Base Valid")) != class_valid
            ):
                raise ValueError("Class/base validity flags disagree with visibility.")
            if positive:
                if not row.get("Mask Path"):
                    raise ValueError("Visible instance has no mask path.")
                visible.append(row)
            elif row.get("Mask Path") or row.get("Mask Index", "") not in {"", "-1"}:
                raise ValueError(
                    "Absent or occluded instance references a positive mask."
                )
        paths = {row["Mask Path"] for row in visible}
        if not visible:
            return []
        if len(paths) != 1:
            raise ValueError("Image instances must reference one shared mask bundle.")
        mask_path = next(iter(paths))
        if (
            tracked_files is not None
            and mask_path in tracked_files
            and not (ROOT / mask_path).is_file()
        ):
            return [issue(
                "info", "not_downloaded", location,
                f"Mask is tracked but not downloaded: {mask_path}. Pull it to verify mask pixels.",
            )]
        bundle = load_mask_bundle(ROOT / mask_path)
        if len(bundle.masks) > 1 and mask_overlap(bundle.masks).any():
            raise ValueError(
                "Instance masks overlap. Reopen annotation and resolve their front-to-back order or correct the masks."
            )
        if len(set(bundle.identities)) != len(bundle.identities):
            raise ValueError("Mask bundle contains duplicate instance identities.")
        indices = [int(row["Mask Index"]) for row in visible]
        if set(indices) != set(range(len(bundle.identities))) or len(indices) != len(
            bundle.identities
        ):
            raise ValueError("Mask indices must cover the bundle exactly once.")
        for row, index in zip(visible, indices, strict=True):
            if bundle.identities[index] != row["Instance ID"]:
                raise ValueError("Mask identity disagrees with its instance row.")
            box = mask2xywh(bundle.masks[index])
            recorded = [
                int(row[field])
                for field in ("BBox X", "BBox Y", "BBox Width", "BBox Height")
            ]
            if box != recorded:
                raise ValueError("Bounding box disagrees with the instance mask.")
        path = resolved_manifest_image(location)
        if path is not None and path.is_file():
            with Image.open(path) as source:
                if bundle.masks.shape[1:] != (source.height, source.width):
                    raise ValueError("Mask dimensions disagree with the image.")
    except (ValueError, OSError, KeyError, IndexError, TypeError) as error:
        return [issue("error", "invalid_annotation", location, str(error))]
    return []


def validate_manifest(
    rows: list[dict[str, str]],
    objects: list[dict[str, str]],
    *,
    tracked_files: set[str] | None = None,
) -> tuple[list[dict[str, str]], dict[str, list[dict[str, str]]]]:
    issues: list[dict[str, str]] = []
    samples: dict[str, list[dict[str, str]]] = defaultdict(list)
    filepaths: Counter[str] = Counter()

    by_image: dict[str, list[dict[str, str]]] = defaultdict(list)
    image_ids = [row["Image ID"] for row in rows]
    if len(set(image_ids)) != len(image_ids):
        issues.append(issue("error", "duplicate_image_id", "Images", "Image IDs must be unique."))
    known_ids = set(image_ids)
    image_by_id = {row["Image ID"]: row for row in rows}
    instance_keys = set()
    for obj in objects:
        key = (obj["Image ID"], obj["Instance ID"])
        location = f"Instance {key}"
        if key in instance_keys:
            issues.append(issue("error", "duplicate_instance", location, "Instance key is repeated."))
        instance_keys.add(key)
        if obj["Image ID"] not in known_ids:
            issues.append(issue("error", "unknown_image", location, "Image ID is not in the image manifest."))
        for field in ("Image ID", "Instance ID", "Tool ID", "Tool Class", "Tool Name"):
            if not obj[field].strip():
                issues.append(issue("error", "blank_field", location, f"{field} is blank."))
        try:
            if not 0 <= float(obj["Confidence"]) <= 1:
                raise ValueError
        except ValueError:
            issues.append(issue("error", "invalid_confidence", location, "Confidence must be from 0 to 1."))
        image = image_by_id.get(obj["Image ID"])
        if image is not None:
            for field in ("Sample ID", "Filepath"):
                if obj.get(field, "") != image.get(field, ""):
                    issues.append(issue(
                        "error", "stale_instance_reference", location,
                        f"{field} differs from the image manifest. Run prepare_manifests.py to refresh it.",
                    ))
        by_image[obj["Image ID"]].append(obj)
        mask = obj.get("Mask Path", "").strip()
        if (
            tracked_files is not None and mask and mask not in tracked_files
            and not (ROOT / mask).is_file()
        ):
            issues.append(issue(
                "error", "missing_mask", location,
                f"Mask is absent from both the dataset index and workspace: {mask}.",
            ))
    for row in rows:
        instances = sorted(by_image[row["Image ID"]], key=lambda obj: obj["Instance ID"])
        background = is_background_image(row["Filepath"])
        if background and instances:
            issues.append(issue(
                "error", "background_instances", row["Filepath"],
                "Background images must have zero declared instances.",
            ))
        elif not background and not instances:
            issues.append(issue("error", "missing_instances", row["Filepath"], "Image has no instance metadata."))
        tools = [obj["Tool ID"].strip() for obj in instances]
        if len(tools) != len(set(tools)):
            issues.append(issue(
                "error", "duplicate_tool_instance", row["Filepath"],
                "Each physical Tool ID must occur only once within an image.",
            ))
        if row.get("Tool IDs", "") != tool_id_summary(instances):
            issues.append(issue(
                "error", "stale_tool_summary", row["Filepath"],
                "Tool IDs differs from instance metadata. Run prepare_manifests.py to refresh it.",
            ))
        issues.extend(validate_image_annotations(row, instances, tracked_files))
        # Joined strings are only for the report; CSV storage stays one row per instance.
        for field in ("Tool ID", "Tool Class", "Tool Name"):
            row[field] = "; ".join(obj[field] for obj in instances)

    for line_number, row in enumerate(rows, start=2):
        location = f"CSV row {line_number}"
        filepath = row["Filepath"].strip()
        background = is_background_image(filepath)
        required = (
            {"Image ID", "Filepath", "Sample ID"}
            if background
            else REQUIRED_COLUMNS - {"Sample ID", "Angle"}
        )
        for column in required:
            if not row[column].strip():
                issues.append(issue("error", "blank_field", location, f"{column} is blank."))

        filepaths[filepath] += 1
        image_path = resolved_manifest_image(filepath)
        if image_path is None:
            issues.append(
                issue(
                    "error",
                    "invalid_filepath",
                    location,
                    f"{filepath!r} is not a safe path inside images/.",
                )
            )
        elif not image_path.is_file():
            if tracked_files is not None and filepath in tracked_files:
                issues.append(issue("info", "not_downloaded", filepath, f"Image is tracked but not downloaded. Run python sync_data.py pull data/{filepath}."))
            else:
                issues.append(issue("error", "missing_image", filepath, "The image file does not exist."))

        path_parts = PurePosixPath(filepath).parts
        folder_tool_id = path_parts[1] if len(path_parts) >= 3 and path_parts[0] == "images" else None
        if (folder_tool_id is not None and folder_tool_id.isdigit()
                and len(by_image[row["Image ID"]]) == 1
                and row["Tool ID"].strip() != folder_tool_id):
            issues.append(
                issue(
                    "error",
                    "tool_folder_mismatch",
                    filepath,
                    f"Tool ID is {row['Tool ID']!r}, but the folder is {folder_tool_id!r}.",
                )
            )

        sample_id = row["Sample ID"].strip()
        angle = row["Angle"].strip()
        multi_tool = len({obj["Tool ID"] for obj in by_image[row["Image ID"]]}) > 1
        if background and angle:
            issues.append(issue(
                "error", "background_angle", filepath, "Background Angle must be blank."
            ))
        elif not background and (
            (angle and not sample_id) or (sample_id and not angle and not multi_tool)
        ):
            issues.append(
                issue(
                    "error" if angle and not sample_id else "warning",
                    "partial_sample_assignment",
                    location,
                    "Angle is present without a Sample ID."
                    if angle and not sample_id
                    else "Single-tool image has a Sample ID but no angle; collection is incomplete.",
                )
            )
        if sample_id:
            samples[sample_id].append(row)
        elif not background:
            issues.append(
                issue(
                    "warning",
                    "ungrouped_image",
                    filepath or location,
                    "The image has no Sample ID and cannot be visually checked by sample.",
                )
            )

    for filepath, count in filepaths.items():
        if filepath and count > 1:
            issues.append(
                issue("error", "duplicate_filepath", filepath, f"The filepath appears in {count} CSV rows.")
            )

    documented = {filepath for filepath in filepaths if filepath}
    if IMAGES_DIR.is_dir():
        for image_path in sorted(IMAGES_DIR.rglob("*")):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            filepath = image_path.relative_to(ROOT).as_posix()
            if filepath not in documented:
                issues.append(
                    issue("warning", "undocumented_image", filepath, "The image is not in the manifest.")
                )

    for sample_id, sample_rows in samples.items():
        location = f"Sample {sample_id}"
        if any(is_background_image(row["Filepath"]) for row in sample_rows):
            if len(sample_rows) != 1:
                issues.append(issue(
                    "error", "shared_background_sample", location,
                    "Each background image must have its own Sample ID.",
                ))
            continue
        multi_tool = all(
            len({obj["Tool ID"] for obj in by_image[row["Image ID"]]}) > 1
            for row in sample_rows
        )
        if not multi_tool and len(sample_rows) not in EXPECTED_ANGLES:
            issues.append(
                issue(
                    "warning",
                    "sample_size",
                    location,
                    f"The sample has {len(sample_rows)} images; expected 4 or 8.",
                )
            )
        for column in ("Tool ID", "Tool Class", "Tool Name"):
            values = {
                "; ".join(sorted(obj[column].strip() for obj in by_image[row["Image ID"]]))
                for row in sample_rows
            }
            if len(values) != 1:
                issues.append(
                    issue(
                        "error",
                        "mixed_sample_values",
                        location,
                        f"{column} has multiple values: {', '.join(sorted(values))}.",
                    )
                )
        if multi_tool:
            for row in sample_rows:
                if not row["Angle"].strip():
                    continue
                try:
                    valid = 0 <= float(row["Angle"]) < 360
                except ValueError:
                    valid = False
                if not valid:
                    issues.append(
                        issue(
                            "error",
                            "invalid_angles",
                            row["Filepath"],
                            "Multi-tool Angle must be blank or a known rotation from 0 to less than 360 degrees.",
                        )
                    )
            continue
        angles: list[float] = []
        invalid_angles: list[str] = []
        for row in sample_rows:
            value = row["Angle"].strip()
            if not value:
                continue
            try:
                angle = float(value)
            except ValueError:
                invalid_angles.append(value)
                continue
            if not math.isfinite(angle) or not 0 <= angle < 360:
                invalid_angles.append(value)
            else:
                angles.append(angle)
        if invalid_angles:
            issues.append(issue(
                "error", "invalid_angles", location,
                "Angles must be finite numbers from 0 to less than 360 degrees; "
                f"invalid values: {', '.join(invalid_angles)}.",
            ))
        expected_angles = EXPECTED_ANGLES.get(len(sample_rows))
        if (
            set(angles) != expected_angles
            or len(angles) != len(set(angles))
            or len(angles) != len(sample_rows)
        ):
            shown = ", ".join(row["Angle"] or "blank" for row in sample_rows)
            issues.append(
                issue(
                    "warning",
                    "incomplete_angle_coverage",
                    location,
                    "Expected each of 0, 90, 180, 270 once for four views, "
                    f"or 0, 45, ..., 315 once for eight views; found: {shown}. "
                    "Missing or extra views are collection notes and do not block publication.",
                )
            )

    tool_values: dict[str, set[tuple[str, str]]] = defaultdict(set)
    label_spellings: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    for row in objects:
        tool_id = row["Tool ID"].strip()
        labels = row["Tool Class"], row["Tool Name"]
        tool_values[tool_id].add(labels)
        label_spellings[tuple(map(normalize_label, labels))].add(labels)
    for tool_id, values in tool_values.items():
        if tool_id and len(values) > 1:
            shown = "; ".join(f"{tool_class} / {tool_name}" for tool_class, tool_name in sorted(values))
            issues.append(
                issue(
                    "warning",
                    "inconsistent_tool_label",
                    f"Tool {tool_id}",
                    f"The same tool ID uses multiple labels: {shown}.",
                )
            )
    for (tool_class, tool_name), spellings in label_spellings.items():
        if tool_class and tool_name and spellings != {(tool_class, tool_name)}:
            shown = "; ".join(f"{tool_class} / {tool_name}" for tool_class, tool_name in sorted(spellings))
            issues.append(
                issue(
                    "warning",
                    "label_spelling",
                    "Taxonomy",
                    f"Use lowercase labels with underscores between words: "
                    f"{shown} → {tool_class} / {tool_name}.",
                )
            )

    return issues, dict(samples)


def make_contact_sheet(sample_id: str, rows: list[dict[str, str]], destination: Path) -> None:
    columns = 4
    tile_width, image_height, label_height = 420, 420, 38
    header_height = 52
    row_count = math.ceil(len(rows) / columns)
    sheet = Image.new(
        "RGB",
        (columns * tile_width, header_height + row_count * (image_height + label_height)),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    first = rows[0]
    header = (
        f"Sample {sample_id} | Tool {first['Tool ID']} | "
        f"{first['Tool Class']} / {first['Tool Name']}"
    )
    draw.text((12, 14), header, fill="black", font=font)

    def angle_key(row: dict[str, str]) -> tuple[int, str]:
        try:
            return int(row["Angle"]), row["Filepath"]
        except ValueError:
            return 999, row["Filepath"]

    for index, row in enumerate(sorted(rows, key=angle_key)):
        image_path = resolved_manifest_image(row["Filepath"])
        if image_path is None or not image_path.is_file():
            continue
        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((tile_width - 16, image_height - 16))
            x = (index % columns) * tile_width + (tile_width - image.width) // 2
            y_base = header_height + (index // columns) * (image_height + label_height)
            y = y_base + (image_height - image.height) // 2
            sheet.paste(image, (x, y))
        angle_label = (
            f"{row['Angle']} degrees"
            if row["Angle"].strip()
            else "randomized" if is_multi_tool_image(row) else "unknown angle"
        )
        label = f"{Path(row['Filepath']).name} | {angle_label}"
        draw.text(
            ((index % columns) * tile_width + 8, y_base + image_height + 7),
            label,
            fill="black",
            font=font,
        )

    sheet.save(destination, "JPEG", quality=82, optimize=True)


def taxonomy_summary(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    counts = Counter((row["Tool Class"].strip(), row["Tool Name"].strip()) for row in rows)
    return [
        {"tool_class": tool_class, "tool_name": tool_name, "image_count": count}
        for (tool_class, tool_name), count in sorted(counts.items())
    ]


def agent_prompt(
    batch: list[tuple[str, list[dict[str, str]], Path]],
    taxonomy: list[dict[str, object]] | None,
) -> str:
    sample_details = [
        {
            "sample_id": sample_id,
            "tool_id": sample_rows[0]["Tool ID"],
            "tool_class": sample_rows[0]["Tool Class"],
            "tool_name": sample_rows[0]["Tool Name"],
            "capture_type": (
                "randomized_multi_tool"
                if is_multi_tool_image(sample_rows[0])
                else "single_tool_rotation"
            ),
            "images": [
                {
                    "image_id": row["Image ID"],
                    "filepath": row["Filepath"],
                    "recorded_angle": row["Angle"],
                    "tool_id": row["Tool ID"],
                    "tool_class": row["Tool Class"],
                    "tool_name": row["Tool Name"],
                }
                for row in sample_rows
            ],
        }
        for sample_id, sample_rows, _ in batch
    ]
    taxonomy_instruction = (
        "Review the complete taxonomy below for inconsistent naming, synonyms that should be "
        "merged, or labels that combine meanings and should be split. Return only actionable "
        "suggestions; do not return keep entries. Preserve the exact existing labels in "
        "current_class and current_name. Format suggested_class and suggested_name in "
        "lowercase with a single underscore between words (for example, bone_punch and "
        "straight_mayo_dissecting). Do not concatenate separate words or use spaces or "
        "dashes as word separators. Tool Class is the general tool category; Tool Name "
        "is its subtype or modifier and should not repeat the class. Manufacturer is "
        "optional metadata and must not be included in suggested classes or names; "
        "brand recognition is not an objective. Keep established instrument design names "
        "even when they are proper names. Treat missing word "
        "separators in existing labels as a naming issue and suggest a rename when the "
        "word boundaries are clear.\n"
        f"Taxonomy: {json.dumps(taxonomy, ensure_ascii=False)}"
        if taxonomy is not None
        else "Return an empty taxonomy_suggestions array for this batch."
    )
    return f"""You are reviewing an image dataset of surgical instruments and related tools.
Interpret classes and subtype names in their surgical context, rather than assuming household
or hardware-store variants. In particular, Tool ID 11 with subtype lineman refers to surgical
lineman (linemen) pliers. Do not flag that name solely because it is also used for electrical
pliers; assess whether the visible design is plausible for the surgical instrument.
Manufacturer and brand recognition are not objectives. Underscores separate words in labels.
Each attached contact sheet is one
sample and its tiles are labeled with filepath and recorded angle. For each sample, check that:
1. Every tile shows the same physical tool or set of tools for the sample.
2. For single_tool_rotation samples only, accept either four views at 0, 90, 180, 270
   degrees or eight views at 0, 45, ..., 315 degrees. Check rotation against the recorded
   angles; do not flag a complete four-view sample for lacking eight views.
3. For randomized_multi_tool samples, positions and orientations of the included tools may
   change freely. Blank angles and any image count are expected. Do not flag missing angles,
   rotation order, or rearrangements; flag an apparent change in the physical tool set.
4. The visible tools plausibly agree with the recorded classes and names.
5. Image quality is sufficient to identify and compare the tools.

Recorded single-tool angles are relative within each sample. The zero direction may be
anywhere, and increasing angles may correspond to either clockwise or counterclockwise
rotation. Different samples may use different zero directions and rotation directions.
Compare relative orientations using one shared offset and one shared direction for the whole
sample: observed_orientation = offset + direction * recorded_angle (modulo 360), where
direction is +1 or -1. Do not flag a uniform offset, a consistently reversed direction, use
of the handles instead of the working end, or differences in convention between samples.
Do not choose a separate offset or direction for each image. Flag possible_wrong_angle only
when no single offset and direction explain the relative spacing across the sample, such as
repeated orientations at different labels, an isolated swapped view, or inconsistent steps.
For an opened symmetric tool, such as scissors, compare its axis of symmetry consistently
across views. If its forward end is ambiguous, compare the undirected axis modulo 180 and
report uncertainty rather than guessing; axis ambiguity alone is not an angle or sample error.

Do not treat lighting, shadows, framing, focus, or small camera movement as a different sample.
Angle judgments from appearance are approximate: report uncertainty and use
possible_wrong_angle only when the sequence looks genuinely suspicious. Never suggest edits as
facts. Review every listed sample exactly once and use only filepaths from its metadata when
identifying an image. Refer to filepaths rather than sample numbers in summaries and reasons,
since sample numbers may be reassigned. If no problem is visible, use status pass and an empty issues array.

Sample metadata: {json.dumps(sample_details, ensure_ascii=False)}

{taxonomy_instruction}
"""


def codex_is_ready() -> tuple[bool, str]:
    if shutil.which("codex") is None:
        return False, "Codex CLI was not found. Install it, then run 'codex login'."
    result = subprocess.run(
        ["codex", "login", "status"],
        capture_output=True,
        text=True,
        check=False,
    )
    message = (result.stdout or result.stderr).strip()
    if result.returncode != 0:
        return False, message or "Codex is not signed in. Run 'codex login'."
    return True, message


def valid_confidence(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0 <= value <= 1
    )


def valid_sample_review(value: object) -> TypeGuard[SampleReview]:
    if not isinstance(value, dict):
        return False
    confidence = value.get("confidence")
    issues = value.get("issues")
    return (
        isinstance(value.get("sample_id"), str)
        and value.get("status") in ("pass", "review")
        and isinstance(value.get("summary"), str)
        and valid_confidence(confidence)
        and isinstance(issues, list)
        and all(
            isinstance(item, dict)
            and item.get("type")
            in (
                "possible_wrong_sample",
                "possible_wrong_angle",
                "tool_identity_mismatch",
                "image_quality",
                "other",
            )
            and isinstance(item.get("filepath"), str)
            and isinstance(item.get("reason"), str)
            and valid_confidence(item.get("confidence"))
            for item in issues
        )
    )


def valid_sample_reviews(value: object) -> TypeGuard[list[SampleReview]]:
    return isinstance(value, list) and all(valid_sample_review(item) for item in value)


def valid_taxonomy_suggestions(value: object) -> TypeGuard[list[dict[str, object]]]:
    return isinstance(value, list) and all(
        isinstance(item, dict)
        and all(
            isinstance(item.get(field), str)
            for field in (
                "current_class", "current_name", "suggested_class", "suggested_name", "reason"
            )
        )
        and item.get("action") in ("keep", "rename", "merge", "split", "review")
        and valid_confidence(item.get("confidence"))
        for item in value
    )


def sample_review_inputs(
    rows: list[dict[str, str]], policy: str, model: str | None
) -> dict[str, object]:
    images: list[dict[str, object]] = []
    for row in sorted(rows, key=lambda row: (row["Image ID"], row["Filepath"])):
        path = resolved_manifest_image(row["Filepath"])
        if path is None:
            raise ValueError(f"Invalid image path: {row['Filepath']}")
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        images.append(
            {
                **{
                    field: row[field]
                    for field in (
                        "Image ID", "Filepath", "Tool ID", "Tool Class", "Tool Name", "Angle"
                    )
                },
                "capture_type": (
                    "randomized_multi_tool"
                    if is_multi_tool_image(row)
                    else "single_tool_rotation"
                ),
                "sha256": digest,
            }
        )
    return {"policy": policy, "model": model, "images": images}


def run_agent_review(
    samples: dict[str, list[dict[str, str]]],
    rows: list[dict[str, str]],
    batch_size: int,
    model: str | None,
    *,
    log_path: Path = REVIEW_LOG_PATH,
    force: bool = False,
    yes: bool = False,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[str]]:
    sample_reviews: list[dict[str, object]] = []
    taxonomy_suggestions: list[dict[str, object]] = []
    errors: list[str] = []

    try:
        log = load_review_log(log_path)
    except (OSError, ValueError) as error:
        return [], [], [f"Could not read {log_path}: {error}"]

    # Hash the actual policy text so changes to the review instructions invalidate reuse.
    policy = fingerprint({"prompt": agent_prompt([], None), "schema": AGENT_SCHEMA})
    pending: dict[str, list[dict[str, str]]] = {}
    inputs_by_sample: dict[str, dict[str, object]] = {}
    remapped = False
    for sample_id, sample_rows in sorted(
        samples.items(), key=lambda item: numeric_sort_key(item[0])
    ):
        ordered = sorted(
            sample_rows, key=lambda row: (row["Image ID"], row["Filepath"])
        )
        try:
            inputs = sample_review_inputs(ordered, policy, model)
        except (OSError, ValueError) as error:
            errors.append(f"Could not fingerprint sample {sample_id}: {error}")
            continue
        inputs_by_sample[sample_id] = inputs
        entry = log["samples"].get(fingerprint(inputs)) if not force else None
        if entry is not None:
            review = entry["result"]
            allowed_paths = {row["Filepath"] for row in ordered}
            if not valid_sample_review(review) or any(
                item["filepath"] and item["filepath"] not in allowed_paths
                for item in review["issues"]
            ):
                errors.append(f"Ignoring invalid cached review for sample {sample_id}.")
            else:
                if review["sample_id"] != sample_id:
                    review["sample_id"] = sample_id
                    remapped = True
                sample_reviews.append(
                    {
                        **review,
                        "sample_id": sample_id,
                        "cached": True,
                        "reviewed_at": entry["reviewed_at"],
                    }
                )
                continue
        pending[sample_id] = ordered

    taxonomy = taxonomy_summary(rows)
    taxonomy_inputs = {
        "prompt": agent_prompt([], taxonomy),
        "schema": AGENT_SCHEMA,
        "model": model,
    }
    taxonomy_key = fingerprint(taxonomy_inputs)
    taxonomy_entry = log["taxonomy"].get(taxonomy_key) if not force else None
    taxonomy_pending = True
    if taxonomy_entry is not None:
        suggestions = taxonomy_entry["result"].get("taxonomy_suggestions")
        if valid_taxonomy_suggestions(suggestions):
            taxonomy_suggestions = suggestions
            taxonomy_pending = False

    print(
        f"Reusing {len(sample_reviews)} visual review(s); {len(pending)} sample(s) need review. "
        f"Taxonomy review: {'needed' if taxonomy_pending else 'reused'}."
    )
    if remapped:
        try:
            save_review_log(log_path, log)
        except OSError as error:
            return sample_reviews, taxonomy_suggestions, [*errors, f"Could not save remapped review log: {error}"]
    if not pending and not taxonomy_pending:
        return sample_reviews, taxonomy_suggestions, errors
    ready, status = codex_is_ready()
    if not ready:
        return sample_reviews, taxonomy_suggestions, [*errors, status]
    if not yes:
        proceed = input("Continue with the visual review? [y/N]: ").strip().lower()
        if proceed not in {"y", "yes"}:
            return sample_reviews, taxonomy_suggestions, [
                *errors, "Visual review was skipped by the user."
            ]

    with tempfile.TemporaryDirectory(prefix="flowsis-review-") as temp_name:
        temp_dir = Path(temp_name)
        schema_path = temp_dir / "agent_schema.json"
        schema_path.write_text(json.dumps(AGENT_SCHEMA), encoding="utf-8")
        prepared: list[tuple[str, list[dict[str, str]], Path]] = []
        for index, (sample_id, sample_rows) in enumerate(pending.items()):
            sheet_path = temp_dir / f"sample-{index:04d}.jpg"
            try:
                make_contact_sheet(sample_id, sample_rows, sheet_path)
            except (OSError, UnidentifiedImageError) as error:
                errors.append(f"Could not create contact sheet for sample {sample_id}: {error}")
                continue
            prepared.append((sample_id, sample_rows, sheet_path))

        batches = [
            prepared[start : start + batch_size]
            for start in range(0, len(prepared), batch_size)
        ]
        if not batches and taxonomy_pending:
            batches = [[]]
        for index, batch in enumerate(batches):
            result_path = temp_dir / f"result-{index:04d}.json"
            batch_taxonomy = taxonomy if taxonomy_pending else None
            command = [
                "codex",
                "exec",
                agent_prompt(batch, batch_taxonomy),
                "--ephemeral",
                "--sandbox",
                "read-only",
                "--output-schema",
                str(schema_path),
                "-o",
                str(result_path),
            ]
            if model:
                command.extend(["--model", model])
            for _, _, sheet_path in batch:
                command.extend(["--image", str(sheet_path)])
            sample_names = ", ".join(sample_id for sample_id, _, _ in batch)
            print(f"Reviewing sample(s) {sample_names or '(taxonomy only)'}...")
            result = subprocess.run(command, cwd=ROOT, check=False)
            if result.returncode != 0 or not result_path.is_file():
                errors.append(f"Codex review failed for sample(s) {sample_names}.")
                continue
            try:
                batch_result: object = json.loads(result_path.read_text(encoding="utf-8"))
                if not isinstance(batch_result, dict):
                    raise ValueError("Expected an agent result object.")
                batch_reviews = batch_result.get("sample_reviews")
                if not valid_sample_reviews(batch_reviews):
                    raise ValueError("Invalid sample reviews.")
                expected_ids = Counter(sample_id for sample_id, _, _ in batch)
                returned_ids = Counter(review["sample_id"] for review in batch_reviews)
                if returned_ids != expected_ids:
                    raise ValueError(f"Codex did not return exactly one valid review for each sample: {sample_names}.")
                allowed_paths = {
                    sample_id: {row["Filepath"] for row in sample_rows}
                    for sample_id, sample_rows, _ in batch
                }
                for review in batch_reviews:
                    if any(
                        item["filepath"]
                        and item["filepath"] not in allowed_paths[review["sample_id"]]
                        for item in review["issues"]
                    ):
                        raise ValueError("Review refers to an image outside its sample.")
                suggestions = batch_result["taxonomy_suggestions"]
                if not valid_taxonomy_suggestions(suggestions):
                    raise ValueError("Invalid taxonomy suggestions.")
                reviewed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                for sample_id, sample_rows, _ in batch:
                    if (
                        sample_review_inputs(sample_rows, policy, model)
                        != inputs_by_sample[sample_id]
                    ):
                        raise ValueError(f"Images changed during review for sample {sample_id}; results were not cached.")
                for review in batch_reviews:
                    inputs = inputs_by_sample[review["sample_id"]]
                    # IDs are navigation labels; membership and content determine validity.
                    log["samples"][fingerprint(inputs)] = {
                        "inputs": inputs,
                        "reviewed_at": reviewed_at,
                        "result": dict(review),
                    }
                    sample_reviews.append({**review, "cached": False, "reviewed_at": reviewed_at})
                if batch_taxonomy is not None:
                    log["taxonomy"][taxonomy_key] = {
                        "inputs": taxonomy_inputs,
                        "reviewed_at": reviewed_at,
                        "result": {"taxonomy_suggestions": suggestions},
                    }
                    taxonomy_suggestions = suggestions
                    taxonomy_pending = False
                # Save each completed batch so an interrupted run can resume cheaply.
                try:
                    save_review_log(log_path, log)
                except OSError as error:
                    errors.append(f"Could not save {log_path}; stopping visual review: {error}")
                    break
            except (OSError, ValueError, KeyError, TypeError) as error:
                errors.append(f"Codex returned an invalid result for sample(s) {sample_names}: {error}")

    sample_reviews.sort(key=lambda review: numeric_sort_key(str(review["sample_id"])))
    return sample_reviews, taxonomy_suggestions, errors


def render_report(report: dict[str, object]) -> str:
    static_issues = report["static_issues"]
    sample_reviews = report["sample_reviews"]
    suggestions = report["taxonomy_suggestions"]
    agent_errors = report["agent_errors"]
    assert isinstance(static_issues, list)
    assert isinstance(sample_reviews, list)
    assert isinstance(suggestions, list)
    assert isinstance(agent_errors, list)

    def table(headers: list[str], body: list[list[object]]) -> str:
        if not body:
            return "<p>None.</p>"
        head = "".join(f"<th>{html.escape(header)}</th>" for header in headers)
        rows = "".join(
            "<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row) + "</tr>"
            for row in body
        )
        return f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"

    issue_rows = [
        [item["severity"], item["location"], item["message"]]
        for item in static_issues
        if isinstance(item, dict)
    ]
    review_rows: list[list[object]] = []
    for review in sample_reviews:
        if not isinstance(review, dict):
            continue
        details = "; ".join(
            f"{item.get('filepath') or 'sample'}: {item.get('reason', '')}"
            for item in review.get("issues", [])
            if isinstance(item, dict)
        )
        review_rows.append(
            [review.get("sample_id", ""), review.get("status", ""),
             "reused" if review.get("cached") else "new",
             review.get("reviewed_at", ""), review.get("summary", ""), details]
        )
    suggestion_rows = [
        [
            f"{item.get('current_class', '')} / {item.get('current_name', '')}",
            item.get("action", ""),
            f"{item.get('suggested_class', '')} / {item.get('suggested_name', '')}",
            item.get("reason", ""),
        ]
        for item in suggestions
        if isinstance(item, dict)
    ]
    error_html = "".join(f"<li>{html.escape(str(error))}</li>" for error in agent_errors)
    if not error_html:
        error_html = "<li>None.</li>"
    counts = Counter(item["severity"] for item in static_issues if isinstance(item, dict))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>FlowSIS verification report</title>
<style>
body {{ font: 16px/1.45 system-ui, sans-serif; margin: 2rem auto; max-width: 1200px; padding: 0 1rem; color: #222; }}
table {{ border-collapse: collapse; width: 100%; margin-bottom: 2rem; }}
th, td {{ border: 1px solid #ccc; padding: .55rem; text-align: left; vertical-align: top; }}
th {{ background: #eee; }} h1, h2 {{ line-height: 1.2; }} .summary {{ padding: 1rem; background: #f4f6f8; }}
</style></head><body>
<h1>FlowSIS verification report</h1>
<p>Generated {html.escape(str(report['generated_at']))}. This report contains suggestions only; it did not edit the manifest.</p>
<p class="summary">Checked {report['row_count']} manifest rows and {report['sample_count']} documented samples.
Static results: {counts['error']} error(s), {counts['warning']} warning(s). Agent-reviewed samples: {len(sample_reviews)}.</p>
<h2>CSV and filesystem checks</h2>
{table(['Severity', 'Location', 'Finding'], issue_rows)}
<h2>Visual sample review</h2>
{table(['Sample', 'Status', 'Source', 'Reviewed at', 'Summary', 'Details'], review_rows)}
<h2>Class and name suggestions</h2>
{table(['Current', 'Action', 'Suggested', 'Reason'], suggestion_rows)}
<h2>Agent errors or skipped steps</h2><ul>{error_html}</ul>
</body></html>"""


def write_reports(report: dict[str, object]) -> None:
    REPORT_JSON_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    REPORT_HTML_PATH.write_text(render_report(report), encoding="utf-8")
    print(f"Wrote {REPORT_HTML_PATH.name} and {REPORT_JSON_PATH.name}.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check image_manifest.csv and optionally ask Codex to review sample images."
    )
    parser.add_argument(
        "--static-only",
        action="store_true",
        help="run CSV and filesystem checks without using Codex",
    )
    parser.add_argument("--yes", action="store_true", help="start the Codex review without prompting")
    parser.add_argument("--batch-size", type=int, default=4, help="contact sheets per Codex run (default: 4)")
    parser.add_argument("--model", help="optional Codex model override")
    parser.add_argument("--review-log", type=Path, default=REVIEW_LOG_PATH, help="persistent visual review log (default: visual_review_log.json)")
    parser.add_argument("--force-review", action="store_true", help="review all samples and taxonomy again, ignoring saved reviews")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1.")
    if not MANIFEST_PATH.is_file():
        raise SystemExit(f"Could not find {MANIFEST_PATH.name}.")

    try:
        fieldnames, rows = load_manifest(MANIFEST_PATH)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Could not read {MANIFEST_PATH.name}: {error}") from error
    missing_columns = REQUIRED_COLUMNS.difference(fieldnames)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise SystemExit(f"{MANIFEST_PATH.name} is missing columns: {missing}")

    object_path = MANIFEST_PATH.with_name("image_object_manifest.csv")
    try:
        object_fields, objects = load_manifest(object_path)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Could not read {object_path.name}: {error}") from error
    missing = {"Image ID", "Instance ID", "Tool ID", "Tool Class", "Tool Name", "Confidence", "Sample ID", "Filepath"} - set(object_fields)
    if missing:
        raise SystemExit(f"{object_path.name} is missing columns: {', '.join(sorted(missing))}")
    tracked_files = None
    if (ROOT.parent / ".data-sync/workspace.json").exists():
        from dataset_storage import open_store
        from dataset_workspace import load_state

        pointer = (ROOT.parent / "data.dvc").read_bytes()
        state = load_state(ROOT.parent, pointer)
        with open_store(ROOT.parent) as store:
            tracked_files = set(store.index(pointer)) - state["deletions"].keys()
    static_issues, samples = validate_manifest(
        rows, objects, tracked_files=tracked_files
    )
    local_samples: dict[str, list[dict[str, str]]] = {}
    for sample_id, sample_rows in samples.items():
        if any(is_background_image(row["Filepath"]) for row in sample_rows):
            continue
        paths = [resolved_manifest_image(row["Filepath"]) for row in sample_rows]
        if all(path is not None and path.is_file() for path in paths):
            local_samples[sample_id] = sample_rows
    sample_reviews: list[dict[str, object]] = []
    taxonomy_suggestions: list[dict[str, object]] = []
    agent_errors: list[str] = []
    error_count = sum(item["severity"] == "error" for item in static_issues)
    warning_count = sum(item["severity"] == "warning" for item in static_issues)
    print(
        f"Static checks found {error_count} error(s) and {warning_count} warning(s) "
        f"in {len(rows)} rows."
    )

    if not args.static_only and local_samples:
        sample_reviews, taxonomy_suggestions, agent_errors = run_agent_review(
            local_samples, objects, args.batch_size, args.model,
            log_path=args.review_log, force=args.force_review, yes=args.yes,
        )
    elif args.static_only:
        agent_errors.append("Visual review was skipped because --static-only was used.")
    else:
        agent_errors.append("No complete local samples were available for visual review. Pull the required images first.")
    if len(local_samples) < len(samples):
        agent_errors.append(f"Visual review deferred for {len(samples) - len(local_samples)} samples with images not downloaded locally.")

    report: dict[str, object] = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "manifest": MANIFEST_PATH.name,
        "row_count": len(rows),
        "sample_count": len(samples),
        "review_log": str(args.review_log),
        "static_issues": static_issues,
        "sample_reviews": sample_reviews,
        "taxonomy_suggestions": taxonomy_suggestions,
        "agent_errors": agent_errors,
    }
    write_reports(report)
    return 1 if error_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
