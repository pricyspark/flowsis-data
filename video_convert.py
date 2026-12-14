"""Review orientation and save consecutive runs of marker-framed video."""

import argparse
import json
import re
from collections.abc import Iterator
from fractions import Fraction
from itertools import chain, groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np

from marker_tracking import MarkerTracker
from square_crop import (
    CROP_SIZE,
    MarkerDetectionError,
    find_markers,
    warp_quad_to_square,
)

ROOT = Path(__file__).resolve().parent / "data"
SOURCE_DIR = ROOT / "raw-videos"
OUTPUT_DIR = ROOT / "videos"
VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mts", ".m2ts", ".webm"}
CLIP_STEM = re.compile(r"(.+)\.frames-[0-9]{6,}-[0-9]{6,}", re.DOTALL)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Review and convert raw videos to marker-stabilized 2160x2160 MP4s."
    )
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--force", action="store_true", help="reprocess and replace existing MP4s"
    )
    return parser.parse_args()


def rotate_frame(image: np.ndarray, turns: int) -> np.ndarray:
    """Rotate clockwise in quarter turns, without interpolation."""
    return np.ascontiguousarray(np.rot90(image, -turns % 4))


def save_failure_frame(
    image: np.ndarray,
    path: Path,
    metadata: dict[str, str | int | float | list[list[float]]],
) -> None:
    """Save the exact oriented detector input, plus context for reproducing failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"could not write {path}")
    path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


def review_orientation(image: np.ndarray, source: Path) -> int | None:
    """Return the accepted clockwise quarter turns, or None to quit the batch."""
    import matplotlib.pyplot as plt
    from matplotlib.backend_bases import KeyEvent

    turns = 0
    accepted = False
    # Disable shortcuts such as 'q' closing unrelated figures or 'l' changing axes.
    with plt.rc_context({key: [] for key in plt.rcParams if key.startswith("keymap.")}):
        figure, axes = plt.subplots(figsize=(10, 8))
        artist = axes.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        (outline,) = axes.plot([], [], color="lime", linewidth=1)
        axes.set_axis_off()

        def redraw() -> None:
            oriented = rotate_frame(image, turns)
            pixels = cv2.cvtColor(oriented, cv2.COLOR_BGR2RGB)
            height, width = pixels.shape[:2]
            artist.set_data(pixels)
            artist.set_extent((-0.5, width - 0.5, height - 0.5, -0.5))
            axes.set_xlim(-0.5, width - 0.5)
            axes.set_ylim(height - 0.5, -0.5)
            try:
                matches = find_markers(oriented)
                points = np.array([match.point for match in matches])[[0, 1, 3, 2, 0]]
                outline.set_data(points[:, 0], points[:, 1])
                status = "Check the green outline follows the marker inner corners."
            except MarkerDetectionError as error:
                outline.set_data([], [])
                status = f"Marker detection failed: {error}"
            axes.set_title(
                f"{source.name} — {turns * 90}° clockwise\n"
                "r / right: rotate clockwise | l / left: counterclockwise\n"
                "a / enter: accept | q / escape / close: quit batch\n"
                f"{status}",
                fontsize=10,
            )
            figure.canvas.draw_idle()

        def on_key(event: KeyEvent) -> None:
            nonlocal turns, accepted
            if event.key in {"r", "right", "l", "left"}:
                turns = (turns + (1 if event.key in {"r", "right"} else -1)) % 4
                redraw()
            elif event.key in {"a", "enter"}:
                accepted = True
                plt.close(figure)
            elif event.key in {"q", "escape"}:
                plt.close(figure)

        figure.canvas.mpl_connect("key_press_event", on_key)
        redraw()
        try:
            plt.show(block=True)
        finally:
            plt.close(figure)
    return turns if accepted else None


def existing_outputs(destination: Path) -> list[Path]:
    """Find the complete video or numbered clips belonging to this source stem."""
    if not destination.parent.is_dir():
        return []
    outputs = []
    for path in destination.parent.iterdir():
        if path.suffix != ".mp4":
            continue
        clip = CLIP_STEM.fullmatch(path.stem)
        if path.is_file() and (
            path == destination or (clip and clip[1] == destination.stem)
        ):
            outputs.append(path)
    return sorted(outputs)


def crop_frames(
    frames: Iterator[av.VideoFrame],
    source: Path,
    destination: Path,
    turns: int,
    start_time: Fraction,
    time_base: Fraction,
    expected_count: int,
) -> Iterator[tuple[int, av.VideoFrame | None]]:
    """Yield source frame numbers and crops, with None marking framing failures."""
    previous_time: Fraction | None = None
    tracker = MarkerTracker()
    count = 0
    for count, decoded in enumerate(frames, start=1):
        if decoded.is_corrupt or decoded.pts is None or decoded.time_base is None:
            raise ValueError(f"frame {count} is corrupt or has no timestamp")
        timestamp = decoded.pts * decoded.time_base
        if previous_time is not None and timestamp <= previous_time:
            raise ValueError(f"frame {count} has a non-increasing timestamp")
        previous_time = timestamp
        elapsed = timestamp - start_time
        pixels = rotate_frame(decoded.to_ndarray(format="bgr24"), turns)
        if count % 100 == 0:
            print(f"  {source.name}: {count} frames processed", flush=True)
        try:
            corners = tracker.find_corners(pixels, float(elapsed))
            cropped = warp_quad_to_square(pixels, corners, size=CROP_SIZE)
        except (MarkerDetectionError, cv2.error) as error:
            failure_path = (
                destination.parent
                / "conversion-failures"
                / destination.stem
                / f"frame-{count:06d}.png"
            )
            try:
                save_failure_frame(
                    pixels,
                    failure_path,
                    {
                        "source": str(source.resolve()),
                        "frame_number": count,
                        "frame_index": count - 1,
                        "timestamp_seconds": float(elapsed),
                        "source_pts": decoded.pts,
                        "source_time_base": str(decoded.time_base),
                        "rotation_degrees_clockwise": turns * 90,
                        "error": str(error),
                        "search_bounds": (
                            tracker.search_bounds.tolist()
                            if tracker.search_bounds is not None
                            else []
                        ),
                    },
                )
                diagnostic = f"failed frame saved to {failure_path}"
            except (OSError, cv2.error) as save_error:
                diagnostic = f"could not save failed frame: {save_error}"
            print(
                f"Warning: {source}: frame {count} at {float(elapsed):.3f}s: "
                f"{error}; {diagnostic}",
                flush=True,
            )
            tracker = MarkerTracker()
            yield count, None
            continue

        frame = av.VideoFrame.from_ndarray(cropped, format="bgr24")
        frame.time_base = time_base
        frame.pts = round(elapsed / time_base)
        frame.duration = round(decoded.duration * decoded.time_base / time_base)
        yield count, frame

    if expected_count and count != expected_count:
        raise ValueError(
            f"decoded {count} frames, but the source reports {expected_count}"
        )


def encode_clip(
    frames: Iterator[tuple[int, av.VideoFrame | None]],
    path: Path,
    rate: Fraction,
    time_base: Fraction,
) -> tuple[int, int]:
    first_number, first_frame = next(frames)
    assert first_frame is not None and first_frame.pts is not None
    start_pts = first_frame.pts
    with av.open(
        str(path), mode="w", format="mp4", options={"movflags": "+faststart"}
    ) as output:
        encoded = output.add_stream("libx264", rate=rate)
        encoded.width = encoded.height = CROP_SIZE
        encoded.pix_fmt = "yuv420p"
        encoded.time_base = encoded.codec_context.time_base = time_base
        encoded.codec_context.gop_size = max(1, round(rate))
        encoded.options = {"crf": "18", "preset": "medium"}
        for number, frame in chain(((first_number, first_frame),), frames):
            assert frame is not None and frame.pts is not None
            frame.pts -= start_pts
            for packet in encoded.encode(frame):
                output.mux(packet)
        for packet in encoded.encode():
            output.mux(packet)
    return first_number, number


def save_cropped_video(source: Path, destination: Path) -> int | None:
    """Save all successful runs and return their total frame count, or None on quit."""
    with av.open(str(source)) as container:
        if len(container.streams.video) != 1:
            raise ValueError("expected exactly one video stream")
        stream = container.streams.video[0]
        frames = container.decode(stream)
        first = next(frames, None)
        if first is None:
            raise ValueError("video contains no decoded frames")
        if first.is_corrupt or first.pts is None or first.time_base is None:
            raise ValueError("frame 1 is corrupt or has no presentation timestamp")
        turns = review_orientation(first.to_ndarray(format="bgr24"), source)
        if turns is None:
            return None

        time_base = Fraction(first.time_base)
        rate = Fraction(stream.average_rate or stream.guessed_rate or 30)
        crops = crop_frames(
            chain((first,), frames),
            source,
            destination,
            turns,
            first.pts * time_base,
            time_base,
            stream.frames,
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(
            prefix=".video-convert-", dir=destination.parent
        ) as tmp:
            clips: list[tuple[Path, int, int]] = []
            had_gap = False
            for success, run in groupby(crops, key=lambda item: item[1] is not None):
                if success:
                    temporary = Path(tmp) / str(len(clips))
                    start, end = encode_clip(run, temporary, rate, time_base)
                    clips.append((temporary, start, end))
                else:
                    had_gap = True

            if not clips:
                raise MarkerDetectionError("no frames could be framed and cropped")

            old_outputs = set(existing_outputs(destination))
            published: set[Path] = set()
            try:
                for temporary, start, end in clips:
                    output = (
                        destination.with_name(
                            f"{destination.stem}.frames-{start:06d}-{end:06d}.mp4"
                        )
                        if had_gap
                        else destination
                    )
                    temporary.replace(output)
                    published.add(output)
                for stale in old_outputs - published:
                    stale.unlink()
            except BaseException:
                for output in published:
                    output.unlink(missing_ok=True)
                raise
    return sum(end - start + 1 for _, start, end in clips)


def main(
    force: bool = False,
    source_dir: Path = SOURCE_DIR,
    output_dir: Path = OUTPUT_DIR,
) -> int:
    source_dir, output_dir = source_dir.resolve(), output_dir.resolve()
    if (
        source_dir == output_dir
        or source_dir in output_dir.parents
        or output_dir in source_dir.parents
    ):
        raise ValueError(
            "source and output directories must be separate, non-nested directories"
        )
    sources = sorted(
        path
        for path in source_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not sources:
        print(f"No raw videos found under {source_dir}.")
        return 1
    destinations = [
        (output_dir / source.relative_to(source_dir)).with_suffix(".mp4")
        for source in sources
    ]
    if len(set(destinations)) != len(destinations):
        raise ValueError(
            "raw videos share an output path; rename files with the same stem"
        )

    if any(CLIP_STEM.fullmatch(destination.stem) for destination in destinations):
        raise ValueError(
            "raw video stems ending in .frames-START-END are reserved for clips"
        )

    failures: list[tuple[Path, str]] = []
    for source, destination in zip(sources, destinations, strict=True):
        previous_outputs = existing_outputs(destination)
        if previous_outputs and not force:
            print(f"Skipping {source}: {len(previous_outputs)} existing MP4(s)")
            continue
        try:
            count = save_cropped_video(source, destination)
        except (av.error.FFmpegError, OSError, ValueError) as error:
            removal = ""
            if force and previous_outputs:
                for output in previous_outputs:
                    output.unlink(missing_ok=True)
                removal = f" ({len(previous_outputs)} existing MP4(s) removed)"
            reason = f"{error}{removal}"
            failures.append((source.relative_to(source_dir), reason))
            print(f"Warning: skipping entire video {source}: {reason}", flush=True)
            continue
        if count is None:
            print("Conversion stopped by user.")
            break
        outputs = existing_outputs(destination)
        print(f"{source}: saved {count} frames across {len(outputs)} MP4(s)")
        for output in outputs:
            print(f"  {output}")

    if failures:
        print(f"\nWarning: {len(failures)} video(s) could not be converted:")
        for source, reason in failures:
            print(f"- {source}: {reason}")
    return int(bool(failures))


if __name__ == "__main__":
    args = parse_args()
    try:
        raise SystemExit(main(args.force, args.source_dir, args.output_dir))
    except KeyboardInterrupt:
        print("\nConversion interrupted; unfinished output discarded.")
        raise SystemExit(130)
