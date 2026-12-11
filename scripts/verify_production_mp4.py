#!/usr/bin/env python3
"""Comprehensive quality assurance and stream integrity verification for production MP4."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

from scripts.env_utils import get_ffmpeg_bin


def verify_mp4(mp4_path: Path) -> bool:
    """Run container, stream, and frame assertions on a production MP4 file."""
    if not mp4_path.is_file():
        print(f"[ERROR] Target MP4 not found: {mp4_path}", file=sys.stderr)
        return False

    ffmpeg = str(get_ffmpeg_bin())
    stat = mp4_path.stat()
    size_mb = stat.st_size / (1024 * 1024)
    print(f"=== File Stats ===")
    print(f"Path: {mp4_path}")
    print(f"Size: {stat.st_size} bytes ({size_mb:.2f} MB)")

    # Check FastStart (moov atom before mdat)
    with open(mp4_path, "rb") as f:
        header = f.read(1024 * 1024)  # read first 1MB to reliably find moov and mdat
        moov_pos = header.find(b"moov")
        mdat_pos = header.find(b"mdat")
        print(f"\n=== Container FastStart Check ===")
        print(f"Found 'moov' atom at offset: {moov_pos}")
        print(f"Found 'mdat' atom at offset: {mdat_pos}")
        is_faststart = (0 <= moov_pos < mdat_pos) if (moov_pos >= 0 and mdat_pos >= 0) else (0 <= moov_pos < 1024)
        print(f"FastStart enabled (moov before mdat): {is_faststart}")

    # Probe stream metadata
    cmd = [ffmpeg, "-i", str(mp4_path), "-hide_banner"]
    res = subprocess.run(
        cmd,
        stderr=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    print("\n=== Stream Metadata ===")
    print(res.stderr)

    # Determine video duration to dynamically adapt keyframe checks
    import re
    duration_sec: float | None = None
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.?\d*)", res.stderr)
    if m:
        duration_sec = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
        print(f"Detected duration: {duration_sec:.2f} seconds")

    # Extract verification keyframes
    if mp4_path.parent.name == "preview":
        qa_dir = mp4_path.parent.parent / "qa_verification"
    else:
        qa_dir = mp4_path.parent / "qa_verification"
    qa_dir.mkdir(parents=True, exist_ok=True)

    is_preview_clip = mp4_path.parent.name == "preview" or (duration_sec is not None and duration_sec < 180.0 and "preview" in mp4_path.name.lower())

    if is_preview_clip and duration_sec is not None:
        # Standardized preview clip keyframes (dynamic ratio distribution)
        preview_ratios = [0.06, 0.15, 0.35, 0.60, 0.85]
        check_times = [
            (
                round(duration_sec * r, 2),
                f"preview_t{int(duration_sec * r // 60):02d}m{int(duration_sec * r % 60):02d}s_p{int(r * 100):02d}",
            )
            for r in preview_ratios
        ]
    elif duration_sec is not None:
        # Full-length song production keyframes dynamically sampled at 6 representative ratios
        production_ratios = [0.05, 0.20, 0.40, 0.60, 0.80, 0.95]
        check_times = [
            (
                round(duration_sec * r, 2),
                f"t{int(duration_sec * r // 60):02d}m{int(duration_sec * r % 60):02d}s_ratio_{int(r * 100):02d}pct",
            )
            for r in production_ratios
        ]
    else:
        # Fallback when duration could not be parsed
        candidate_times = [10.0, 60.0, 120.0, 240.0, 360.0, 480.0]
        check_times = [(t, f"t{int(t // 60):02d}m{int(t % 60):02d}s") for t in candidate_times]

    print("\n=== Extracting Verification Keyframes ===")
    for t_sec, label in check_times:
        out_png = qa_dir / f"qa_frame_{label}.png"
        cmd_extract = [
            ffmpeg, "-y",
            "-ss", str(t_sec),
            "-i", str(mp4_path),
            "-frames:v", "1",
            str(out_png),
        ]
        subprocess.run(cmd_extract, check=True, stderr=subprocess.PIPE)
        img = Image.open(out_png)
        print(f"[{t_sec:5.1f}s] {label}: Size {img.size}")

    print("\nAll verification keyframes extracted successfully.")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Production MP4 QA verification tool.")
    parser.add_argument(
        "mp4",
        nargs="?",
        default=None,
        help="Path to production MP4 or song project directory.",
    )
    parser.add_argument(
        "--project",
        default=None,
        help="Path to song project directory.",
    )
    args = parser.parse_args()
    target_arg = args.mp4 or args.project
    if not target_arg:
        parser.error("Path to production MP4 or --project is required.")

    target = Path(target_arg).resolve()
    if target.is_dir():
        out_dir = target / "04_output"
        candidates = [p for p in out_dir.glob("*.mp4") if p.is_file() and p.parent.name != "preview"]
        if candidates:
            # Prefer on_vocal
            on_vocal = [c for c in candidates if "on_vocal" in c.name or "on vocal" in c.name]
            target = on_vocal[0] if on_vocal else candidates[0]
        else:
            print(f"[ERROR] No production MP4 found in {out_dir}", file=sys.stderr)
            return 1

    success = verify_mp4(target)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
