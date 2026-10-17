"""CLI tool for synthesizing NicoKara / KTV videos using FFmpeg.

Supports four audio track modes:
- `on_vocal`: Background video + original/guide vocals + hardcoded ASS subtitles (stereo).
- `off_vocal`: Background video + pure accompaniment + hardcoded ASS subtitles (stereo).
- `lr_channel`: Left channel instrumental, right channel vocals (mono each).
- `dual_stream`: Dual stereo streams (Track 0: Instrumental, Track 1: Guide Vocal).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


DEFAULT_CAPCUT_FFMPEG = Path(r"D:\AAAtools\CapCut\6.3.0.2438\ffmpeg.exe")


@dataclass(frozen=True)
class BuildContext:
    """Resolved file paths and configuration for video rendering.

    Attributes:
        ffmpeg_bin: Executable path for FFmpeg.
        project_dir: Root directory of the target song project.
        video_bg: Path to the background video.
        inst_audio: Optional path to the instrumental audio track.
        vocal_audio: Optional path to vocal or original track.
        subtitle_ass: Optional path to ASS subtitle file.
        output_mp4: Destination path for the rendered MP4 file.
        audio_mode: Audio mode ('on_vocal', 'off_vocal', 'lr_channel', 'dual_stream').
        crf: Constant Rate Factor (default: 19).
        preset: x264 preset (default: 'medium').
        dry_run: Whether to only display command without running.
        bg_style: Background scaling style ('fill' or 'ambient').
        start: Optional start seek position or timecode.
        duration: Optional duration to encode.
        movflags: FFmpeg movflags (default: '+faststart').
    """

    ffmpeg_bin: Path
    project_dir: Path
    video_bg: Path
    inst_audio: Path | None
    vocal_audio: Path | None
    subtitle_ass: Path | None
    output_mp4: Path
    audio_mode: str
    crf: int
    preset: str
    dry_run: bool
    bg_style: str = "ambient"
    start: str | None = None
    duration: str | float | None = None
    movflags: str = "+faststart"


def find_ffmpeg(explicit_path: str | None = None) -> Path:
    """Locate a valid FFmpeg executable.

    Search hierarchy:
    1. CLI argument `--ffmpeg-path`
    2. Environment variable `FFMPEG_PATH`
    3. `imageio_ffmpeg` installed binary (full libass support)
    4. System PATH lookup (`shutil.which('ffmpeg')`)
    5. Bundled fallback: `D:\\AAAtools\\CapCut\\6.3.0.2438\\ffmpeg.exe`

    Args:
        explicit_path: Custom path provided via command-line arguments.

    Returns:
        Resolved Path pointing to ffmpeg.exe.

    Raises:
        FileNotFoundError: If no ffmpeg binary can be found.
    """
    if explicit_path:
        candidate = Path(explicit_path).resolve()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Specified FFmpeg binary not found at '{candidate}'.")

    env_path = os.environ.get("FFMPEG_PATH")
    if env_path:
        candidate = Path(env_path).resolve()
        if candidate.is_file():
            return candidate

    try:
        import imageio_ffmpeg
        candidate = Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve()
        if candidate.is_file():
            return candidate
    except Exception:
        pass

    which_path = shutil.which("ffmpeg")
    if which_path:
        return Path(which_path).resolve()

    if DEFAULT_CAPCUT_FFMPEG.is_file():
        return DEFAULT_CAPCUT_FFMPEG.resolve()

    raise FileNotFoundError(
        "FFmpeg executable not found. Install FFmpeg to system PATH or specify "
        "with --ffmpeg-path or set FFMPEG_PATH environment variable."
    )


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a filesystem path for FFmpeg filtergraph strings.

    In FFmpeg filtergraph options:
    - Backslashes must be converted to forward slashes.
    - Colons (e.g., in Windows drive letters 'D:') must be escaped as '\\:'.
    - Single quotes must be escaped.

    Args:
        path: Path object to format.

    Returns:
        Properly escaped string safe for use inside `subtitles='...'`.
    """
    posix_str = path.resolve().as_posix()
    escaped = posix_str.replace("\\", "/").replace(":", r"\:").replace("'", r"\'")
    return escaped


def find_candidate_file(search_dir: Path, extensions: list[str]) -> Path | None:
    """Find the first matching file with given extensions in a directory.

    Args:
        search_dir: Directory to scan.
        extensions: Ordered list of filename patterns or extensions to check.

    Returns:
        First matching Path found, or None if none exist.
    """
    if not search_dir.is_dir():
        return None

    for ext in extensions:
        matches = sorted(search_dir.glob(ext))
        if matches:
            return matches[0]

    return None


def resolve_project_inputs(
    project_dir: Path,
    *,
    audio_mode: str = "on_vocal",
    custom_video: str | None = None,
    custom_inst: str | None = None,
    custom_vocal: str | None = None,
    custom_ass: str | None = None,
    no_subtitle: bool = False,
) -> tuple[Path, Path | None, Path | None, Path | None]:
    """Resolve and validate inputs for a song project.

    Args:
        project_dir: Path to song project root.
        audio_mode: Target audio mode.
        custom_video: User-specified background video path.
        custom_inst: User-specified accompaniment audio path.
        custom_vocal: User-specified vocal audio path.
        custom_ass: User-specified ASS subtitle path.
        no_subtitle: If True, skip subtitle burning.

    Returns:
        Tuple of (video_bg, inst_audio, vocal_audio, subtitle_ass).

    Raises:
        FileNotFoundError: If required video or required audio tracks are missing.
    """
    # 1. Background video
    if custom_video:
        video_bg = Path(custom_video).resolve()
    else:
        bg_dir = project_dir / "03_video_bg"
        video_candidate = find_candidate_file(
            bg_dir,
            [
                "*.mp4", "*.mkv", "*.mov", "*.webm",
                "ambient_bg_1080p.png",
                "cover.png", "cover.jpg", "cover.jpeg",
                "*.png", "*.jpg", "*.jpeg", "*.webp", "*.*",
            ],
        )
        if not video_candidate or not video_candidate.is_file():
            raise FileNotFoundError(
                f"No video or cover image found in '{bg_dir}'. "
                "Place a background video (pv_bg.mp4) or album cover image (cover.jpg/png)."
            )
        video_bg = video_candidate

    # 2. Vocal / Original audio
    vocal_audio: Path | None = None
    if custom_vocal:
        vocal_audio = Path(custom_vocal).resolve()
    else:
        audio_dir = project_dir / "01_audio"
        vocal_candidate = find_candidate_file(
            audio_dir,
            [
                "original.flac", "original.mp3", "original.wav", "original.m4a",
                "vocal.wav", "vocal.flac", "vocal.mp3",
                "*original*.*", "*vocal*.*",
            ],
        )
        if vocal_candidate and vocal_candidate.is_file():
            vocal_audio = vocal_candidate

    # 3. Instrumental audio
    inst_audio: Path | None = None
    if custom_inst:
        inst_audio = Path(custom_inst).resolve()
    else:
        audio_dir = project_dir / "01_audio"
        inst_candidate = find_candidate_file(
            audio_dir,
            [
                "instrumental.wav", "instrumental.flac", "instrumental.mp3",
                "inst.*", "*inst*.wav", "*inst*.flac", "*伴奏*.*",
            ],
        )
        if inst_candidate and inst_candidate.is_file():
            inst_audio = inst_candidate

    # Validate based on audio_mode
    if audio_mode == "on_vocal":
        if not vocal_audio:
            # Check if video_bg has audio stream we can use as fallback
            vocal_audio = video_bg
    elif audio_mode in ("off_vocal", "lr_channel", "dual_stream"):
        if not inst_audio:
            raise FileNotFoundError(
                f"No instrumental audio found in '{project_dir / '01_audio'}'. "
                "Place 'instrumental.wav' or specify with --inst."
            )

    # 4. Subtitle ASS
    subtitle_ass: Path | None = None
    if not no_subtitle:
        if custom_ass:
            subtitle_ass = Path(custom_ass).resolve()
        else:
            lyrics_dir = project_dir / "02_lyrics"
            ass_candidate = find_candidate_file(
                lyrics_dir,
                ["timing.ass", "*.ass"],
            )
            if ass_candidate and ass_candidate.is_file():
                subtitle_ass = ass_candidate

    return video_bg, inst_audio, vocal_audio, subtitle_ass


def build_ffmpeg_command(ctx: BuildContext) -> list[str]:
    """Generate the FFmpeg command line arguments based on build context.

    Args:
        ctx: Resolved build context.

    Returns:
        List of command-line argument strings ready for subprocess invocation.

    Raises:
        ValueError: If required audio tracks are missing.
    """
    cmd: list[str] = [str(ctx.ffmpeg_bin), "-y", "-hide_banner"]

    # Check if background is a static image
    is_image_bg = ctx.video_bg.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp")

    # Base video / image input 0
    if is_image_bg:
        cmd.extend(["-loop", "1", "-framerate", "30", "-i", str(ctx.video_bg)])
    else:
        cmd.extend(["-i", str(ctx.video_bg)])

    # Subtitle filter preparation
    has_sub = ctx.subtitle_ass is not None
    sub_filter_str = (
        f"subtitles='{escape_ffmpeg_filter_path(ctx.subtitle_ass)}'"
        if has_sub and ctx.subtitle_ass is not None
        else ""
    )

    def assemble_video_filter(input_label: str) -> tuple[str | None, str]:
        """Combine background processing and subtitle filter.

        Returns:
            Tuple of (filter_complex_string_or_none, output_map_label).
        """
        if is_image_bg:
            if ctx.video_bg.name.startswith("ambient_bg"):
                parts = [f"[{input_label}]setsar=1[vbase]"]
            elif ctx.bg_style == "fill":
                parts = [f"[{input_label}]scale=1920:1080,setsar=1[vbase]"]
            else:
                # Modern streaming aesthetic: Blurred ambient background + sharp centered album cover (1080p full height)
                parts = [
                    f"[{input_label}]scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,boxblur=30:5[bg]",
                    f"[{input_label}]scale=1080:1080[fg]",
                    "[bg][fg]overlay=(W-w)/2:0,setsar=1[vbase]",
                ]
            if has_sub:
                parts.append(f"[vbase]{sub_filter_str}[vout]")
                return ";".join(parts), "[vout]"
            return ";".join(parts), "[vbase]"

        if has_sub:
            return f"[{input_label}]{sub_filter_str}[vout]", "[vout]"
        return None, input_label

    vfilter_str, vout_label = assemble_video_filter("0:v")

    if ctx.audio_mode == "on_vocal":
        # Input: either separate vocal/original audio or audio inside video_bg
        if ctx.vocal_audio and ctx.vocal_audio != ctx.video_bg:
            cmd.extend(["-i", str(ctx.vocal_audio)])
            audio_map = "1:a:0"
        else:
            audio_map = "0:a:0"

        if vfilter_str:
            cmd.extend(["-filter_complex", vfilter_str, "-map", vout_label])
        else:
            cmd.extend(["-map", "0:v:0"])

        cmd.extend([
            "-map", audio_map,
            "-c:v", "libx264",
            "-preset", ctx.preset,
            "-crf", str(ctx.crf),
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "320k",
            "-ar", "48000",
            "-metadata:s:a:0", "title=原唱 / On-Vocal (Stereo)",
        ])

    elif ctx.audio_mode == "off_vocal":
        if not ctx.inst_audio:
            raise ValueError("Mode 'off_vocal' requires instrumental audio (instrumental.wav).")
        cmd.extend(["-i", str(ctx.inst_audio)])

        if vfilter_str:
            cmd.extend(["-filter_complex", vfilter_str, "-map", vout_label])
        else:
            cmd.extend(["-map", "0:v:0"])

        cmd.extend([
            "-map", "1:a:0",
            "-c:v", "libx264",
            "-preset", ctx.preset,
            "-crf", str(ctx.crf),
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "320k",
            "-ar", "48000",
            "-metadata:s:a:0", "title=伴奏 / Instrumental (Off-Vocal)",
        ])

    elif ctx.audio_mode == "lr_channel":
        if not ctx.inst_audio:
            raise ValueError("Mode 'lr_channel' requires instrumental audio (instrumental.wav).")
        if not ctx.vocal_audio:
            raise ValueError(
                "Mode 'lr_channel' requires a vocal track. None found in 01_audio/ (vocal.wav or original.flac)."
            )
        cmd.extend(["-i", str(ctx.inst_audio)])
        cmd.extend(["-i", str(ctx.vocal_audio)])

        # Construct filter complex:
        filter_parts: list[str] = []
        if is_image_bg:
            filter_parts.extend([
                "[0:v]scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,boxblur=20:5[bg]",
                "[0:v]scale=-1:680:force_original_aspect_ratio=decrease[fg]",
                "[bg][fg]overlay=(W-w)/2:(H-h)/2-70[vbase]",
            ])
            if has_sub:
                filter_parts.append(f"[vbase]{sub_filter_str}[vout]")
                lr_vout = "[vout]"
            else:
                lr_vout = "[vbase]"
        elif has_sub:
            filter_parts.append(f"[0:v]{sub_filter_str}[vout]")
            lr_vout = "[vout]"
        else:
            lr_vout = "0:v:0"

        filter_parts.append(
            "[1:a]pan=mono|c0=0.5*c0+0.5*c1[inst_mono];"
            "[2:a]pan=mono|c0=0.5*c0+0.5*c1[voc_mono];"
            "[inst_mono][voc_mono]join=inputs=2:channel_layout=stereo[aout]"
        )
        full_filter = ";".join(filter_parts)
        cmd.extend(["-filter_complex", full_filter, "-map", lr_vout, "-map", "[aout]"])

        cmd.extend([
            "-c:v", "libx264",
            "-preset", ctx.preset,
            "-crf", str(ctx.crf),
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "320k",
            "-ar", "48000",
            "-metadata:s:a:0", "title=左伴右唱 / L:Inst R:Vocal",
        ])

    elif ctx.audio_mode == "dual_stream":
        if not ctx.inst_audio:
            raise ValueError("Mode 'dual_stream' requires instrumental audio (instrumental.wav).")
        if not ctx.vocal_audio:
            raise ValueError(
                "Mode 'dual_stream' requires a vocal track. None found in 01_audio/ (vocal.wav or original.flac)."
            )
        cmd.extend(["-i", str(ctx.inst_audio)])
        cmd.extend(["-i", str(ctx.vocal_audio)])

        if vfilter_str:
            cmd.extend(["-filter_complex", vfilter_str, "-map", vout_label])
        else:
            cmd.extend(["-map", "0:v:0"])

        cmd.extend([
            "-map", "1:a:0",
            "-map", "2:a:0",
            "-c:v", "libx264",
            "-preset", ctx.preset,
            "-crf", str(ctx.crf),
            "-pix_fmt", "yuv420p",
            "-c:a:0", "aac",
            "-b:a:0", "320k",
            "-ar:a:0", "48000",
            "-metadata:s:a:0", "title=伴奏 / Instrumental",
            "-c:a:1", "aac",
            "-b:a:1", "320k",
            "-ar:a:1", "48000",
            "-metadata:s:a:1", "title=原唱 / Guide Vocal",
        ])

    else:
        raise ValueError(f"Unsupported audio mode: '{ctx.audio_mode}'")

    # Seeking and trimming options
    if ctx.start:
        cmd.extend(["-ss", str(ctx.start)])
    if ctx.duration:
        cmd.extend(["-t", str(ctx.duration)])

    # Safe KTV container flags
    cmd.extend([
        "-shortest",
        "-movflags", ctx.movflags,
        str(ctx.output_mp4),
    ])

    return cmd


def load_project_meta(project_dir: Path) -> dict[str, object]:
    """Read metadata from song_meta.json if present.

    Args:
        project_dir: Target project directory.

    Returns:
        Parsed JSON dictionary, or empty dict if file is absent or invalid.
    """
    meta_path = project_dir / "song_meta.json"
    if not meta_path.is_file():
        return {}

    try:
        with meta_path.open("r", encoding="utf-8") as file_handle:
            data = json.load(file_handle)
            if isinstance(data, dict):
                return data
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def prune_stale_previews(
    output_dir: Path,
    locked_file: Path | None = None,
    current_target_filename: str | None = None,
) -> list[str]:
    """Purge unconfirmed preview videos and temp screenshots while preserving locked benchmarks.

    Args:
        output_dir: Directory containing preview assets.
        locked_file: Optional path to locked_versions.json registry.
        current_target_filename: Filename of current target video to prevent premature deletion.

    Returns:
        List of filenames that were pruned.
    """
    if not output_dir.is_dir():
        return []

    if locked_file is None:
        locked_file = output_dir / "locked_versions.json"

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
        except (OSError, json.JSONDecodeError) as err:
            print(f"[Warning] Failed to parse {locked_file}: {err}")

    pruned: list[str] = []
    for p in output_dir.iterdir():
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

        # Never prune the target output file itself if it already exists or is being overwritten
        if current_target_filename and p.name == current_target_filename:
            continue

        # Preserve locked benchmarks
        if "_LOCKED_BENCHMARK_" in p.name or p.name in locked_filenames:
            continue

        # Target old preview videos and temporary screenshots
        if p.suffix.lower() == ".mp4" or p.name.startswith(("test_", "temp_", "preview_frame_", "preview_crop_")):
            try:
                p.unlink()
                pruned.append(p.name)
            except OSError as e:
                print(f"[Warning] Could not remove {p.name}: {e}")

    return pruned


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for the KTV video builder.

    Returns:
        Configured ArgumentParser.
    """
    parser = argparse.ArgumentParser(
        prog="build_ktv_video.py",
        description="Synthesize NicoKara / 纯K KTV videos using FFmpeg with hardcoded ASS subtitles.",
    )
    parser.add_argument(
        "project",
        help="Path or name of the song project folder (e.g. 'projects/melt_ryo' or 'melt_ryo').",
    )
    parser.add_argument(
        "--mode",
        "-mode",
        "-m",
        choices=["on_vocal", "off_vocal", "lr_channel", "dual_stream"],
        default=None,
        help="Audio mode. Defaults to audio_mode in song_meta.json, or 'on_vocal'.",
    )
    parser.add_argument(
        "--ffmpeg-path",
        default=None,
        help="Custom path to ffmpeg executable.",
    )
    parser.add_argument(
        "--video",
        default=None,
        help="Custom background video path (overrides 03_video_bg/).",
    )
    parser.add_argument(
        "--inst",
        default=None,
        help="Custom accompaniment audio path (overrides 01_audio/).",
    )
    parser.add_argument(
        "--vocal",
        default=None,
        help="Custom vocal audio path (overrides 01_audio/).",
    )
    parser.add_argument(
        "--ass",
        default=None,
        help="Custom ASS subtitle path (overrides 02_lyrics/).",
    )
    parser.add_argument(
        "--no-subtitle",
        action="store_true",
        help="Render video without burning in ASS subtitles.",
    )
    parser.add_argument(
        "--output",
        "-output",
        "-o",
        default=None,
        help="Custom output MP4 path. Defaults to projects/<name>/04_output/<name>_<mode>.mp4.",
    )
    parser.add_argument(
        "--start",
        "-start",
        "-ss",
        default=None,
        help="Optional start seek position or timecode (e.g. '00:00:00' or '00:01:42').",
    )
    parser.add_argument(
        "--duration",
        "-duration",
        "-t",
        default=None,
        help="Optional duration in seconds or timecode (e.g. '180.0' or '00:03:00').",
    )
    parser.add_argument(
        "--crf",
        "-crf",
        type=int,
        default=19,
        help="x264 Constant Rate Factor (default: 19).",
    )
    parser.add_argument(
        "--preset",
        "-preset",
        default="medium",
        choices=["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower"],
        help="x264 encoding preset (default: medium).",
    )
    parser.add_argument(
        "--movflags",
        "-movflags",
        default="+faststart",
        help="FFmpeg movflags (default: +faststart).",
    )
    parser.add_argument(
        "--bg-style",
        choices=["fill", "ambient"],
        default="ambient",
        help="Background image scaling style: 'ambient' (blurred ambient + centered cover) or 'fill' (direct 1080p full frame). Default: ambient.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved assets and generated FFmpeg command without executing.",
    )
    return parser


def main() -> int:
    """Main execution flow for building KTV videos.

    Returns:
        Process exit code.
    """
    parser = build_parser()
    args = parser.parse_args()

    # Resolve project directory
    workspace_root = Path(__file__).resolve().parent.parent
    raw_project = Path(args.project)
    if raw_project.is_dir():
        project_dir = raw_project.resolve()
    elif (workspace_root / "projects" / args.project).is_dir():
        project_dir = (workspace_root / "projects" / args.project).resolve()
    elif (workspace_root / args.project).is_dir():
        project_dir = (workspace_root / args.project).resolve()
    else:
        print(f"[ERROR] Project directory '{args.project}' not found.", file=sys.stderr)
        return 1

    try:
        ffmpeg_bin = find_ffmpeg(args.ffmpeg_path)
    except FileNotFoundError as err:
        print(f"[ERROR] {err}", file=sys.stderr)
        return 1

    meta = load_project_meta(project_dir)
    audio_mode = args.mode or str(meta.get("audio_mode", "on_vocal"))

    try:
        video_bg, inst_audio, vocal_audio, subtitle_ass = resolve_project_inputs(
            project_dir,
            audio_mode=audio_mode,
            custom_video=args.video,
            custom_inst=args.inst,
            custom_vocal=args.vocal,
            custom_ass=args.ass,
            no_subtitle=args.no_subtitle,
        )
    except FileNotFoundError as err:
        print(f"[ERROR] {err}", file=sys.stderr)
        return 1

    output_dir = project_dir / "04_output"
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.output:
        output_mp4 = Path(args.output).resolve()
    else:
        output_mp4 = output_dir / f"{project_dir.name}_{audio_mode}.mp4"
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    # Automated preview pruning if target directory is named preview or contains preview
    target_parent = output_mp4.parent
    is_preview_dir = (
        target_parent.name.lower() == "preview"
        or "preview" in [part.lower() for part in target_parent.parts]
    )
    if is_preview_dir and not args.dry_run:
        locked_file = target_parent / "locked_versions.json"
        if not locked_file.exists():
            fallback_locked = project_dir / "04_output" / "preview" / "locked_versions.json"
            if fallback_locked.exists():
                locked_file = fallback_locked
        pruned = prune_stale_previews(
            output_dir=target_parent,
            locked_file=locked_file,
            current_target_filename=output_mp4.name,
        )
        if pruned:
            print(
                f"[Prune] Cleared {len(pruned)} stale preview assets in '{target_parent.name}': "
                f"{', '.join(pruned[:5])}{'...' if len(pruned) > 5 else ''}"
            )

    ctx = BuildContext(
        ffmpeg_bin=ffmpeg_bin,
        project_dir=project_dir,
        video_bg=video_bg,
        inst_audio=inst_audio,
        vocal_audio=vocal_audio,
        subtitle_ass=subtitle_ass,
        output_mp4=output_mp4,
        audio_mode=audio_mode,
        crf=args.crf,
        preset=args.preset,
        dry_run=args.dry_run,
        bg_style=args.bg_style,
        start=args.start,
        duration=args.duration,
        movflags=args.movflags,
    )

    try:
        cmd = build_ffmpeg_command(ctx)
    except ValueError as err:
        print(f"[ERROR] Command generation failed: {err}", file=sys.stderr)
        return 1

    print("==================================================")
    print(" NicoKara / 纯K KTV Video Synthesizer")
    print("==================================================")
    print(f"Project:      {project_dir.name}")
    print(f"FFmpeg:       {ffmpeg_bin}")
    print(f"Mode:         {audio_mode}")
    print(f"Background:   {video_bg.name}")
    print(f"Instrumental: {inst_audio.name if inst_audio else '[None/Skipped]'}")
    print(f"Vocal:        {vocal_audio.name if vocal_audio else '[None]'}")
    print(f"Subtitle:     {subtitle_ass.name if subtitle_ass else '[None/Skipped]'}")
    if ctx.start:
        print(f"Start:        {ctx.start}")
    if ctx.duration:
        print(f"Duration:     {ctx.duration}")
    print(f"Output:       {output_mp4}")
    print("==================================================")

    if ctx.dry_run:
        print("[DRY-RUN] Generated FFmpeg command arguments:\n")
        cmd_str = subprocess.list2cmdline(cmd)
        print(cmd_str)
        print("\n[DRY-RUN] Execution skipped successfully.")
        return 0

    print("[INFO] Executing FFmpeg rendering pipeline...")
    try:
        process = subprocess.run(cmd, check=False)
        if process.returncode != 0:
            print(
                f"[ERROR] FFmpeg failed with exit code {process.returncode}.",
                file=sys.stderr,
            )
            return process.returncode
        print(f"\n[SUCCESS] Render finished successfully! Output saved to:\n{output_mp4}")
        return 0
    except OSError as err:
        print(f"[ERROR] Failed to execute FFmpeg: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
