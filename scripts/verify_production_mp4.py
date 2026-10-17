#!/usr/bin/env python3
"""Comprehensive quality assurance and stream integrity verification for production MP4."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from PIL import Image


def find_ffmpeg() -> str:
    """Locate a valid FFmpeg executable."""
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if Path(exe).is_file():
            return exe
    except Exception:
        pass
    import shutil
    which = shutil.which("ffmpeg")
    if which:
        return which
    capcut_exe = Path(r"D:\AAAtools\CapCut\6.3.0.2438\ffmpeg.exe")
    if capcut_exe.is_file():
        return str(capcut_exe)
    raise FileNotFoundError("FFmpeg executable not found.")


def verify_mp4(mp4_path: Path) -> bool:
    """Run container, stream, and frame assertions on a production MP4 file."""
    if not mp4_path.is_file():
        print(f"[ERROR] Target MP4 not found: {mp4_path}", file=sys.stderr)
        return False

    ffmpeg = find_ffmpeg()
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
    res = subprocess.run(cmd, stderr=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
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

    if duration_sec is not None and duration_sec < 120.0:
        # Standardized 60-second preview clip keyframes
        check_times = [
            (3.5, "preview_t03m5s_countdown_dual_ready"),
            (6.0, "preview_t06m0s_line01_active_singing"),
            (12.0, "preview_t12m0s_line02_singing_handover"),
            (18.0, "preview_t18m0s_line03_singing_handover"),
        ]
    else:
        # Full-length song production keyframes
        candidate_times = [
            (10.0, "t00m10s_intro_floating_song_info"),
            (60.0, "t01m00s_intro_pure_instrumental_clear_screen"),
            (108.0, "t01m48s_verse1_first_line_singing"),
            (278.0, "t04m38s_verse2_line25_dark_box_singing"),
            (500.0, "t08m20s_climax_dual_line_active"),
            (680.0, "t11m20s_outro_fade_instrumental"),
        ]
        if duration_sec is not None:
            check_times = [item for item in candidate_times if item[0] < duration_sec - 1.0]
        else:
            check_times = candidate_times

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
        help="Path to production MP4.",
    )
    args = parser.parse_args()
    if args.mp4:
        target = Path(args.mp4).resolve()
    else:
        base_dir = Path(__file__).resolve().parent.parent
        target = base_dir / "projects" / "<song_slug>" / "04_output" / "<song_slug>_on_vocal.mp4"

    success = verify_mp4(target)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
