"""Generate a first pass of pending masks for videos 18–21 and 23–25."""

import sys

from annotate import parse_args
from batch_propagate_videos import run_batch

if __name__ == "__main__":
    args = parse_args(["videos", "--device", "cuda", *sys.argv[1:]])
    results = run_batch(
        args,
        numbers=(18, 19, 20, 21, 23, 24, 25),
        full_video=True,
        write_report=False,
    )
    sys.exit(
        any(
            result["status"] in {"error", "stopped"}
            or result["unmasked_pending_frames"] != "none"
            for result in results
        )
    )
