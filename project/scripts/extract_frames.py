#!/usr/bin/env python3
"""
extract_frames.py
-----------------
Extract a numbered image sequence from a smartphone video using FFmpeg.
Supports .mp4 (H.264, Android) and .mov (HEVC/H.265, iPhone) without
any manual pre-conversion step.

Usage (direct):
    python scripts/extract_frames.py --config configs/config.yaml

Usage (via shell wrapper):
    bash scripts/extract_frames.sh
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import yaml


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def check_ffmpeg() -> None:
    """Abort early if FFmpeg is not on PATH."""
    if shutil.which("ffmpeg") is None:
        sys.exit(
            "ERROR: ffmpeg not found on PATH.\n"
            "Install it with:  sudo apt install ffmpeg  (Ubuntu/WSL)\n"
            "or download from: https://ffmpeg.org/download.html"
        )


def resolve_project_root(config_path: str) -> Path:
    """Return the directory that contains configs/."""
    return Path(config_path).resolve().parent.parent


def extract_frames(
    video_path: Path,
    output_dir: Path,
    fps: float,
) -> int:
    """
    Run FFmpeg to extract frames.

    Codec detection is automatic — FFmpeg handles H.264 (.mp4) and
    HEVC/H.265 (.mov) transparently.  No -vcodec flag needed.

    Returns the number of extracted frames.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Remove old frames so the count is accurate.
    for old in output_dir.glob("frame_*.png"):
        old.unlink()

    fps_filter = f"fps={fps}" if fps > 0 else "fps=source_fps"

    cmd = [
        "ffmpeg",
        "-i", str(video_path),
        "-vf", fps_filter,
        "-q:v", "2",          # high-quality JPEG-equivalent; use .png for lossless
        "-start_number", "0",
        str(output_dir / "frame_%06d.png"),
        "-y",                 # overwrite without prompt
        "-hide_banner",
        "-loglevel", "warning",
    ]

    print(f"[extract_frames] Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=False)

    if result.returncode != 0:
        sys.exit(f"ERROR: FFmpeg exited with code {result.returncode}.")

    frames = sorted(output_dir.glob("frame_*.png"))
    count = len(frames)
    print(f"[extract_frames] Extracted {count} frames → {output_dir}")

    if count == 0:
        sys.exit("ERROR: No frames extracted. Check the video path and codec.")

    if count < 50:
        print(
            f"WARNING: Only {count} frames extracted. "
            "Recommend 100–150 frames for good reconstruction. "
            "Consider lowering extraction_fps or using a longer video."
        )

    return count


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frames from smartphone video.")
    parser.add_argument(
        "--config", default="configs/config.yaml", help="Path to config.yaml"
    )
    args = parser.parse_args()

    check_ffmpeg()

    cfg = load_config(args.config)
    root = resolve_project_root(args.config)

    video_path = root / cfg["video_path"]
    frames_dir = root / cfg["frames_dir"]
    fps = float(cfg.get("extraction_fps", 2))

    if not video_path.exists():
        sys.exit(
            f"ERROR: Video not found at {video_path}\n"
            f"Place your video at that path (supports .mp4 and .mov)."
        )

    suffix = video_path.suffix.lower()
    if suffix not in {".mp4", ".mov"}:
        print(f"WARNING: Unrecognised suffix '{suffix}'. FFmpeg will attempt to process anyway.")

    n = extract_frames(video_path, frames_dir, fps)
    print(f"[extract_frames] Done. {n} frames saved to {frames_dir}")


if __name__ == "__main__":
    main()

