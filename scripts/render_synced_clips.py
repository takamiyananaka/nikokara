#!/usr/bin/env python3
"""Standardized 60-second preview generator and lifecycle pruning engine.

This script implements Phase 4 of the NicoKara/纯K production pipeline:
1. Automatically purges unconfirmed/stale preview assets and temp frames while protecting locked benchmarks.
2. Renders a strictly standardized 60.0-second preview clip.
3. Extracts high-resolution keyframe assertions for visual and timing verification.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def prune_stale_previews(
    preview_dir: Path,
    locked_file: Path,
    current_target_filename: str | None = None,
) -> list[str]:
    """Purge unconfirmed preview videos and temp images while preserving locked benchmarks.

    Args:
        preview_dir: Path to the preview output folder.
        locked_file: Path to the locked_versions.json registry.
        current_target_filename: Optional filename of current target video to prevent premature deletion.

    Returns:
        List of filenames that were pruned.
    """
    locked_filenames: set[str] = set()
    if locked_file.exists():
        try:
            with locked_file.open("r", encoding="utf-8") as f:
                data = json.load(f)
                for item in data.get("locked_benchmarks", []):
                    if isinstance(item, dict) and "filename" in item:
                        locked_filenames.add(item["filename"])
                    elif isinstance(item, str):
                        locked_filenames.add(item)
        except Exception as err:
            print(f"[Warning] Failed to parse {locked_file}: {err}")

    pruned: list[str] = []
    for p in preview_dir.iterdir():
        # Handle temporary subdirectories
        if p.is_dir():
            if p.name in ("qa_verification", "temp", "debug"):
                try:
                    shutil.rmtree(p)
                    pruned.append(f"{p.name}/")
                except OSError as e:
                    print(f"[Warning] Could not remove directory {p.name}: {e}")
            continue

        # Never prune the registry itself
        if p.name == "locked_versions.json":
            continue
        # Never prune current target output
        if current_target_filename and p.name == current_target_filename:
            continue
        # Preserve locked benchmarks
        if "_LOCKED_BENCHMARK_" in p.name or p.name in locked_filenames:
            continue

        # Target old preview videos and temp images
        if p.suffix.lower() == ".mp4" or p.name.startswith(("test_", "temp_", "preview_frame_", "preview_crop_")):
            try:
                p.unlink()
                pruned.append(p.name)
            except OSError as e:
                print(f"[Warning] Could not remove {p.name}: {e}")

    return pruned


def main() -> None:
    """Execute the standardized 60s preview rendering and assertion pipeline."""
    parser = argparse.ArgumentParser(description="Render standardized 60-second preview video.")
    parser.add_argument(
        "--project",
        type=str,
        default="projects/<song_slug>",
        help="Path to the song project directory.",
    )
    parser.add_argument(
        "--start",
        type=str,
        default="00:01:42.00",
        help="Start timecode for the 60-second preview clip (default: 00:01:42.00).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=60.0,
        help="Strict duration in seconds (must be 60.0).",
    )
    args = parser.parse_args()

    if abs(args.duration - 60.0) > 1e-3:
        print("[Error] Standard duration violation: preview video duration must be strictly 60.0 seconds per AGENTS.md.")
        sys.exit(1)

    project_dir = Path(args.project).resolve()
    audio_file = project_dir / "01_audio" / "original.mp3"
    ass_file = project_dir / "02_lyrics" / "timing.ass"
    bg_img = project_dir / "03_video_bg" / "ambient_bg_1080p.png"
    preview_dir = project_dir / "04_output" / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    locked_file = preview_dir / "locked_versions.json"

    ffmpeg = Path(r"D:\AAAstudy\python\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe")
    if not ffmpeg.exists():
        ffmpeg = Path("ffmpeg")

    # Step 1: Automated Lifecycle Pruning
    pruned = prune_stale_previews(preview_dir, locked_file)
    if pruned:
        print(f"[Prune] Cleared {len(pruned)} stale preview assets: {', '.join(pruned[:5])}{'...' if len(pruned) > 5 else ''}")
    else:
        print("[Prune] No stale assets found in preview folder.")

    # Step 2: Render 60-second preview MP4
    time_tag = "01m42s_to_02m42s"
    song_slug = project_dir.name
    output_mp4 = preview_dir / f"preview_{song_slug}_60s_{time_tag}.mp4"

    escaped_ass = ass_file.resolve().as_posix().replace(":", r"\:")
    vf_str = f"setsar=1,subtitles='{escaped_ass}'"

    print(f"\n[Render] Synthesizing 60.0s standardized preview: {output_mp4.name}...")
    cmd = [
        str(ffmpeg), "-y",
        "-loop", "1", "-i", str(bg_img),
        "-i", str(audio_file),
        "-vf", vf_str,
        "-ss", args.start,
        "-t", f"{args.duration:.2f}",
        "-r", "30",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "320k", "-ar", "48000",
        "-movflags", "+faststart",
        str(output_mp4),
    ]

    subprocess.run(cmd, check=True)
    file_size_kb = output_mp4.stat().st_size // 1024
    print(f"[Success] Rendered: {output_mp4.name} ({file_size_kb} KB)")

    # Step 3: Extract Representative QA Keyframes
    # Sample points relative to preview start (01:42.00):
    # t=2.0s -> 01:44.00 (Intro title fading, dots about to appear at 104.11)
    # t=3.5s -> 01:45.50 (Countdown dots active ● ●, both lines ready)
    # t=6.0s -> 01:48.00 (Line 1 active singing '反復の虚無' wiping cyan)
    # t=12.0s -> 01:54.00 (Line 2 active singing '漂い続ける' wiping cyan)
    # t=18.0s -> 02:00.00 (Line 3 active singing '神に守られ' wiping cyan)
    keyframes = [
        ("preview_frame_01m44s_countdown_both_lines.png", "00:00:03.50"),
        ("preview_frame_01m48s_line01_singing_cyan_wipe.png", "00:00:06.00"),
        ("preview_frame_01m54s_line02_singing_handover.png", "00:00:12.00"),
        ("preview_frame_02m00s_line03_singing_handover.png", "00:00:18.00"),
    ]

    print("\n[QA] Extracting representative verification keyframes...")
    for frame_name, offset in keyframes:
        frame_path = preview_dir / frame_name
        kf_cmd = [
            str(ffmpeg), "-y",
            "-ss", offset,
            "-i", str(output_mp4),
            "-vframes", "1",
            "-q:v", "2",
            str(frame_path),
        ]
        subprocess.run(kf_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        print(f"  Captured: {frame_name} at offset {offset}")

    print("\n[Done] 60-Second Standardized Preview & Keyframes generated successfully!")


if __name__ == "__main__":
    main()
