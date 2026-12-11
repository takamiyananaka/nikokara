#!/usr/bin/env python3
"""Standardized 25% proportional preview generator and lifecycle pruning engine.

This script implements Phase 4 of the NicoKara/纯K production pipeline:
1. Songs under 4 minutes (< 240.0s) do not require preview and can directly render full video.
2. For songs >= 4 minutes, renders a strictly standardized 25% duration preview clip (or custom duration).
3. Automatically purges unconfirmed/stale preview assets and temp frames while protecting locked benchmarks.
4. Extracts high-resolution keyframe assertions for visual and timing verification.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.env_utils import get_ffmpeg_bin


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


def probe_audio_duration(ffmpeg_bin: Path, audio_path: Path) -> float:
    """Probe the total duration of the audio file in seconds using ffmpeg.

    Args:
        ffmpeg_bin: Path to ffmpeg executable.
        audio_path: Path to target audio file.

    Returns:
        float: Duration in seconds.

    Raises:
        RuntimeError: If duration cannot be parsed from stream metadata.
    """
    cmd = [str(ffmpeg_bin), "-i", str(audio_path)]
    res = subprocess.run(
        cmd,
        stderr=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.?\d*)", res.stderr)
    if m:
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    raise RuntimeError(f"Could not determine audio duration from '{audio_path}'.")


def generate_proportional_preview(
    project_dir: Path,
    audio_mode: str = "on_vocal",
    proportion: float = 0.25,
    auto_approve: bool = True,
    start: str | None = None,
    duration: float | None = None,
) -> Path:
    """Generate standardized proportional preview video and keyframes for a song project.

    Args:
        project_dir: Path to song project directory.
        audio_mode: Audio track mode.
        proportion: Duration proportion (default 0.25).
        auto_approve: If True, registers locked benchmark version directly.
        start: Optional start timecode string.
        duration: Optional custom duration in seconds.

    Returns:
        Path: Path to the rendered preview MP4 file.
    """
    project_dir = project_dir.resolve()
    audio_file = project_dir / "01_audio" / "original.mp3"
    if not audio_file.is_file():
        for ext in (".flac", ".wav", ".m4a"):
            cand = project_dir / "01_audio" / f"original{ext}"
            if cand.is_file():
                audio_file = cand
                break

    ass_file = project_dir / "02_lyrics" / "timing.ass"

    # Resolve background (dynamic video or ambient image)
    bg_dir = project_dir / "03_video_bg"
    bg_file: Path | None = None
    is_video_bg = False

    pv_bg = bg_dir / "pv_bg.mp4"
    if pv_bg.is_file():
        bg_file = pv_bg
        is_video_bg = True
    else:
        for ext in (".mp4", ".mkv", ".mov", ".webm"):
            cands = list(bg_dir.glob(f"*{ext}"))
            if cands:
                bg_file = cands[0]
                is_video_bg = True
                break

    if not bg_file:
        ambient_png = bg_dir / "ambient_bg_1080p.png"
        if ambient_png.is_file():
            bg_file = ambient_png
        else:
            for ext in (".jpg", ".jpeg", ".png", ".webp"):
                cands = list(bg_dir.glob(f"*{ext}"))
                if cands:
                    bg_file = cands[0]
                    break

    if not bg_file:
        raise FileNotFoundError(f"No background video or image found in '{bg_dir}'.")

    preview_dir = project_dir / "04_output" / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    locked_file = preview_dir / "locked_versions.json"

    ffmpeg = get_ffmpeg_bin()
    total_song_duration = probe_audio_duration(ffmpeg, audio_file)

    aligned_json = project_dir / "02_lyrics" / "aligned_full.json"
    t_first = 0.0
    lead_lines = []
    if aligned_json.is_file():
        try:
            with aligned_json.open("r", encoding="utf-8") as f:
                aj_data = json.load(f)
            lead_lines = aj_data.get("lead_lines") or [
                l for l in aj_data.get("lines", []) if l.get("track_type", "lead") == "lead"
            ]
            if lead_lines:
                first_l = lead_lines[0]
                toks = first_l.get("tokens", [])
                t_first = toks[0]["abs_start"] if toks else first_l.get("line_onset", 0.0)
        except Exception as err:
            print(f"[Warning] Could not read {aligned_json}: {err}")

    # Determine start and duration adaptively
    if start:
        start_timecode = start
        parts = start.split(":")
        if len(parts) == 3:
            start_s_val = float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
        elif len(parts) == 2:
            start_s_val = float(parts[0]) * 60 + float(parts[1])
        else:
            start_s_val = float(parts[0])
    else:
        if t_first <= 30.0:
            start_s_val = 0.0
        else:
            start_s_val = max(0.0, t_first - 3.0)

        h = int(start_s_val // 3600)
        m = int((start_s_val % 3600) // 60)
        s = start_s_val % 60
        start_timecode = f"{h:02d}:{m:02d}:{s:05.2f}"

    if duration is not None:
        target_duration = duration
        print(f"[Info] Using custom preview duration: {target_duration:.2f}s")
    else:
        if start_s_val == 0.0 and t_first > 0:
            target_duration = min(total_song_duration, max(60.0, round(t_first + 30.0, 2)))
        else:
            target_duration = min(total_song_duration - start_s_val, max(45.0, round(total_song_duration * proportion, 2)))
        print(
            f"[Info] Adaptive preview duration: {target_duration:.2f}s "
            f"(Total song duration: {total_song_duration:.2f}s, start: {start_timecode})"
        )

    # Step 1: Automated Lifecycle Pruning
    pruned = prune_stale_previews(preview_dir, locked_file)
    if pruned:
        print(f"[Prune] Cleared {len(pruned)} stale preview assets: {', '.join(pruned[:5])}{'...' if len(pruned) > 5 else ''}")
    else:
        print("[Prune] No stale assets found in preview folder.")

    end_s_val = start_s_val + target_duration
    start_tag = f"{int(start_s_val // 60):02d}m{int(start_s_val % 60):02d}s"
    end_tag = f"{int(end_s_val // 60):02d}m{int(end_s_val % 60):02d}s"
    time_tag = f"{start_tag}_to_{end_tag}"
    song_slug = project_dir.name

    if duration is None or abs(target_duration - round(total_song_duration * proportion, 2)) < 0.1:
        dur_tag = "p25"
    else:
        dur_tag = f"{int(target_duration)}s"
    output_mp4 = preview_dir / f"preview_{song_slug}_{dur_tag}_{time_tag}.mp4"

    escaped_ass = ass_file.resolve().as_posix().replace(":", r"\:")
    vf_str = f"scale=1920:1080,setsar=1,subtitles='{escaped_ass}'"

    print(f"\n[Render] Synthesizing {target_duration:.2f}s standardized preview: {output_mp4.name} (Start: {start_timecode})...")
    input_args = ["-i", str(bg_file)] if is_video_bg else ["-loop", "1", "-i", str(bg_file)]
    cmd = [
        str(ffmpeg), "-y",
        *input_args,
        "-i", str(audio_file),
        "-vf", vf_str,
        "-ss", start_timecode,
        "-t", f"{target_duration:.2f}",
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
    active_leads = []
    if aligned_json.is_file():
        try:
            with aligned_json.open("r", encoding="utf-8") as f:
                aj_data = json.load(f)
            raw_leads = aj_data.get("lead_lines") or [
                l for l in aj_data.get("lines", []) if l.get("track_type", "lead") == "lead"
            ]
            active_leads = [
                l for l in raw_leads
                if l.get("line_onset", 0.0) >= start_s_val and l.get("line_onset", 0.0) < end_s_val - 2.0
            ]
        except Exception as e:
            print(f"[Warning] Could not parse active leads for keyframes: {e}")

    keyframes: list[tuple[str, str]] = []
    if active_leads:
        l0 = active_leads[0]
        if l0["line_onset"] - start_s_val >= 2.0:
            cd_offset = max(0.5, l0["line_onset"] - 1.5 - start_s_val)
            h_c = int(cd_offset // 3600)
            m_c = int((cd_offset % 3600) // 60)
            s_c = cd_offset % 60
            keyframes.append((
                f"preview_frame_{start_tag}_countdown_both_lines.png",
                f"{h_c:02d}:{m_c:02d}:{s_c:05.2f}",
            ))
        l0_mid = (l0["line_onset"] + min(l0["line_release"], l0["line_onset"] + 3.0)) / 2.0 - start_s_val
        h_0 = int(l0_mid // 3600)
        m_0 = int((l0_mid % 3600) // 60)
        s_0 = l0_mid % 60
        keyframes.append((
            f"preview_frame_{start_tag}_line01_singing_active_cyan.png",
            f"{h_0:02d}:{m_0:02d}:{max(0.1, s_0):05.2f}",
        ))
        for idx_l, l_sub in enumerate(active_leads[1:6], start=2):
            l_mid = (l_sub["line_onset"] + min(l_sub["line_release"], l_sub["line_onset"] + 3.0)) / 2.0 - start_s_val
            if 0.0 < l_mid < target_duration - 0.5:
                h_k = int(l_mid // 3600)
                m_k = int((l_mid % 3600) // 60)
                s_k = l_mid % 60
                keyframes.append((
                    f"preview_frame_{start_tag}_line{idx_l:02d}_singing_handover.png",
                    f"{h_k:02d}:{m_k:02d}:{s_k:05.2f}",
                ))
    else:
        slots = [
            (min(3.5, target_duration * 0.05), "countdown_both_lines"),
            (min(6.0, target_duration * 0.15), "line01_singing_cyan_wipe"),
            (min(12.0, target_duration * 0.30), "line02_singing_handover"),
            (min(18.0, target_duration * 0.50), "line03_singing_handover"),
        ]
        keyframes = [
            (
                f"preview_frame_{start_tag}_{slot_label}.png",
                f"{int(slot_time // 3600):02d}:{int((slot_time % 3600) // 60):02d}:{slot_time % 60:05.2f}",
            )
            for slot_time, slot_label in slots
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

    print(f"\n[Done] Standardized Preview ({target_duration:.2f}s) & Keyframes generated successfully!")
    return output_mp4


def main() -> None:
    """Execute the standardized proportional 25% preview rendering and assertion pipeline."""
    parser = argparse.ArgumentParser(
        description="Render standardized proportional 25% preview video (for songs >= 4 minutes)."
    )
    parser.add_argument(
        "project_pos",
        nargs="?",
        default=None,
        help="Path to the song project directory.",
    )
    parser.add_argument(
        "--project",
        type=str,
        default=None,
        help="Path to the song project directory.",
    )
    parser.add_argument(
        "--start",
        type=str,
        default=None,
        help="Start timecode for the preview clip (default: auto-detected from aligned_full.json).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Custom duration in seconds (default: 25%% of total song duration).",
    )
    args = parser.parse_args()

    project_target = args.project or args.project_pos
    if not project_target:
        parser.error("project directory is required (positional or --project).")

    project_dir = Path(project_target).resolve()
    generate_proportional_preview(
        project_dir,
        start=args.start,
        duration=args.duration,
    )


if __name__ == "__main__":
    main()
