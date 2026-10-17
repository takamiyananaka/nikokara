#!/usr/bin/env python3
"""Generate a 1080P full-height ambient background from an album cover image."""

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


def generate_ambient_background(cover_path: Path, output_path: Path) -> Path:
    """Render a full-height centered cover with blurred ambient wings.

    Specifications:
    - Target canvas: 1920x1080 (16:9).
    - Center cover: exactly 1080x1080, centered horizontally at X in [420, 1500].
    - Left/Right wings: deeply blurred extended version of cover (boxblur=30:5).
    - Aspect ratio: setsar=1.

    Args:
        cover_path: Path to source cover image.
        output_path: Destination PNG image path.

    Returns:
        Path to the rendered ambient background image.
    """
    ffmpeg = find_ffmpeg()
    filter_complex = (
        "[0:v]scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,boxblur=30:5[bg];"
        "[0:v]scale=1080:1080[fg];"
        "[bg][fg]overlay=(W-w)/2:0,setsar=1[vout]"
    )

    cmd = [
        ffmpeg, "-y",
        "-i", str(cover_path),
        "-filter_complex", filter_complex,
        "-map", "[vout]",
        str(output_path),
    ]

    subprocess.run(cmd, check=True, capture_output=True)
    img = Image.open(output_path)
    print(f"Generated 1080P Full-Height Ambient Background: {output_path} (Size: {img.size})")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate 1080P ambient background.")
    parser.add_argument(
        "--project",
        default="projects/<song_slug>",
        help="Path to project directory.",
    )
    args = parser.parse_args()
    project_dir = Path(args.project).resolve()
    bg_dir = project_dir / "03_video_bg"
    cover_candidates = [
        bg_dir / "cover.jpg",
        bg_dir / "cover.png",
        bg_dir / "cover.jpeg",
    ]
    cover_path = next((f for f in cover_candidates if f.is_file()), None)
    if not cover_path:
        print(f"[ERROR] No cover image found in {bg_dir}", file=sys.stderr)
        return 1

    out_path = bg_dir / "ambient_bg_1080p.png"
    generate_ambient_background(cover_path, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
