"""CLI tool for synthesizing NicoKara / KTV videos using FFmpeg.

Supports four audio track modes:
- `on_vocal`: Background video + original/guide vocals + hardcoded ASS subtitles (stereo).
- `off_vocal`: Background video + pure accompaniment + hardcoded ASS subtitles (stereo).
- `lr_channel`: Left channel instrumental, right channel vocals (mono each).
- `dual_stream`: Dual stereo streams (Track 0: Instrumental, Track 1: Guide Vocal).
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.env_utils import get_ffmpeg_bin
from scripts.make_ambient_bg_full import generate_ambient_background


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
    encoder: str = "libx264"


def find_ffmpeg(explicit_path: str | None = None) -> Path:
    """Locate a valid FFmpeg executable.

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

    return get_ffmpeg_bin()


def detect_best_h264_encoder(ffmpeg_bin: Path) -> str:
    """Detect available hardware H.264 encoders and test with a 1-frame probe.

    Probe priority: h264_nvenc (NVIDIA) -> h264_qsv (Intel) -> h264_amf (AMD) -> libx264 (CPU fallback).

    Args:
        ffmpeg_bin: Path to the FFmpeg executable.

    Returns:
        Best working encoder string name ('h264_nvenc', 'h264_qsv', 'h264_amf', or 'libx264').
    """
    try:
        res = subprocess.run(
            [str(ffmpeg_bin), "-encoders"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        available_text = res.stdout
    except Exception:
        return "libx264"

    candidates = ["h264_nvenc", "h264_qsv", "h264_amf"]
    for enc in candidates:
        if enc in available_text:
            probe_cmd = [
                str(ffmpeg_bin), "-y", "-hide_banner",
                "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.04",
                "-frames:v", "1",
                "-c:v", enc,
                "-pix_fmt", "yuv420p",
                "-f", "null", "-",
            ]
            try:
                probe = subprocess.run(
                    probe_cmd,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=5,
                )
                if probe.returncode == 0:
                    return enc
            except Exception:
                pass

    return "libx264"


def get_video_encoder_args(
    encoder: str,
    crf: int = 19,
    preset: str = "medium",
) -> list[str]:
    """Generate video encoding arguments for the selected encoder.

    Args:
        encoder: Target encoder name ('h264_nvenc', 'h264_qsv', 'h264_amf', or 'libx264').
        crf: Quality factor or CRF value.
        preset: Encoding preset.

    Returns:
        List of FFmpeg arguments configuring the video codec.
    """
    if encoder == "h264_nvenc":
        return [
            "-c:v", "h264_nvenc",
            "-cq", str(crf),
            "-preset", "p4",
            "-pix_fmt", "yuv420p",
        ]
    if encoder == "h264_qsv":
        return [
            "-c:v", "h264_qsv",
            "-global_quality", "21",
            "-preset", "medium",
            "-pix_fmt", "yuv420p",
        ]
    if encoder == "h264_amf":
        return [
            "-c:v", "h264_amf",
            "-rc", "cqp",
            "-qp_i", str(crf),
            "-qp_p", str(crf),
            "-quality", "balanced",
            "-pix_fmt", "yuv420p",
        ]
    # Default fallback to libx264
    return [
        "-c:v", "libx264",
        "-preset", preset,
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
    ]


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

    # Mandatory static ambient background pre-rendering and caching
    image_exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    if video_bg.suffix.lower() in image_exts and video_bg.name != "ambient_bg_1080p.png":
        ambient_path = project_dir / "03_video_bg" / "ambient_bg_1080p.png"
        if not ambient_path.is_file():
            print(f"[Cache] Pre-rendering static ambient background: {ambient_path.name} from {video_bg.name}...")
            generate_ambient_background(video_bg, ambient_path)
        video_bg = ambient_path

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
            if ctx.bg_style == "fill" and not ctx.video_bg.name.startswith("ambient_bg"):
                parts = [f"[{input_label}]scale=1920:1080,setsar=1[vbase]"]
            else:
                parts = [f"[{input_label}]setsar=1[vbase]"]
            if has_sub:
                parts.append(f"[vbase]{sub_filter_str}[vout]")
                return ";".join(parts), "[vout]"
            return ";".join(parts), "[vbase]"

        # Video background: ensure 1920x1080 scaling and square SAR for native 1080p subtitles
        parts = [f"[{input_label}]scale=1920:1080,setsar=1[vbase]"]
        if has_sub:
            parts.append(f"[vbase]{sub_filter_str}[vout]")
            return ";".join(parts), "[vout]"
        return ";".join(parts), "[vbase]"

    vfilter_str, vout_label = assemble_video_filter("0:v")
    enc_args = get_video_encoder_args(ctx.encoder, crf=ctx.crf, preset=ctx.preset)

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
            *enc_args,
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
            *enc_args,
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
            filter_parts.append("[0:v]setsar=1[vbase]")
            if has_sub:
                filter_parts.append(f"[vbase]{sub_filter_str}[vout]")
                lr_vout = "[vout]"
            else:
                lr_vout = "[vbase]"
        else:
            filter_parts.append("[0:v]scale=1920:1080,setsar=1[vbase]")
            if has_sub:
                filter_parts.append(f"[vbase]{sub_filter_str}[vout]")
                lr_vout = "[vout]"
            else:
                lr_vout = "[vbase]"

        filter_parts.append(
            "[1:a]pan=mono|c0=0.5*c0+0.5*c1[inst_mono];"
            "[2:a]pan=mono|c0=0.5*c0+0.5*c1[voc_mono];"
            "[inst_mono][voc_mono]join=inputs=2:channel_layout=stereo[aout]"
        )
        full_filter = ";".join(filter_parts)
        cmd.extend(["-filter_complex", full_filter, "-map", lr_vout, "-map", "[aout]"])

        cmd.extend([
            *enc_args,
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
            *enc_args,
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


def sanitize_filename(name: str) -> str:
    """Sanitize filename to be cross-platform and Windows filesystem safe.

    Converts illegal filename characters to safe full-width or compatible equivalents:
    - '/' -> '／'
    - '\\' -> '＼'
    - ':' -> '：'
    - '*' -> '＊'
    - '?' -> '？'
    - '"' -> '”'
    - '<' -> '＜'
    - '>' -> '＞'
    - '|' -> '｜'

    Args:
        name: Desired raw filename.

    Returns:
        Sanitized, filesystem-safe filename string.
    """
    replacements = {
        "/": "／",
        "\\": "＼",
        ":": "：",
        "*": "＊",
        "?": "？",
        '"': "”",
        "<": "＜",
        ">": "＞",
        "|": "｜",
    }
    p = Path(name)
    stem = p.stem
    ext = p.suffix
    for bad_char, good_char in replacements.items():
        stem = stem.replace(bad_char, good_char)
    stem = stem.strip(". ")
    return f"{stem}{ext}"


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

        # Target old preview videos, sample frames, and temporary ASS assets
        if p.suffix.lower() in {".mp4", ".png", ".jpg", ".ass"} or p.name.startswith(("test_", "temp_", "sample_", "preview_frame_", "preview_crop_")):
            try:
                p.unlink()
                pruned.append(p.name)
            except OSError as e:
                print(f"[Warning] Could not remove {p.name}: {e}")

    return pruned


def generate_approval_token(project_dir: Path, note: str = "Authorized by human") -> Path:
    """Generate a physical human approval token for long video rendering.

    Axiom: This must ONLY be invoked after explicit human confirmation in the interaction turn.
    """
    gk_dir = project_dir / ".gatekeeper"
    gk_dir.mkdir(parents=True, exist_ok=True)
    token_file = gk_dir / "HUMAN_APPROVAL_TOKEN.json"
    payload = {
        "project": project_dir.name,
        "timestamp": time.time(),
        "created_at": datetime.now().isoformat(),
        "note": note,
    }
    with token_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[Gatekeeper] Generated human approval token at: {token_file}")
    return token_file


def verify_human_approval_token(
    project_dir: Path,
    audio_path: Path | None,
    ffmpeg_bin: Path,
) -> None:
    """Hardware-grade interlock: verify physical approval token for long songs (>= 240.0s).

    Prohibits Agent from autonomously rendering long videos without human approval.
    """
    if audio_path is None or not audio_path.is_file():
        return

    # Probe duration
    cmd = [str(ffmpeg_bin), "-i", str(audio_path)]
    res = subprocess.run(
        cmd,
        stderr=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        text=True,
        errors="replace",
    )
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.?\d*)", res.stderr)
    total_dur = 0.0
    if m:
        total_dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))

    if total_dur < 240.0:
        return  # Exemption for short clips / preview snippets

    token_file = project_dir / ".gatekeeper" / "HUMAN_APPROVAL_TOKEN.json"
    if not token_file.is_file():
        raise PermissionError(
            f"\n[INTERLOCK BLOCKED] Long video rendering ({total_dur:.1f}s >= 240.0s) requires physical human authorization token!\n"
            f"Missing approval token at: {token_file}\n"
            f"Agent is physically prohibited from autonomous long rendering. "
            f"You MUST stop immediately, present preview clips to the user, and obtain explicit confirmation before generating an approval token!"
        )

    try:
        data = json.loads(token_file.read_text(encoding="utf-8"))
        token_time = float(data.get("timestamp", 0))
        if time.time() - token_time > 1800:
            raise PermissionError("Human approval token has expired (>30 minutes). Re-verification with user required.")
    except Exception as err:
        raise PermissionError(f"Invalid human approval token: {err}")

    # Consume token upon verification (one-time single-use)
    token_file.unlink(missing_ok=True)
    print(f"[Interlock] [OK] Valid Human Approval Token verified and consumed for long video ({total_dur:.1f}s).")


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
        "--encoder",
        choices=["auto", "h264_nvenc", "h264_qsv", "h264_amf", "libx264"],
        default="auto",
        help="H.264 video encoder pipeline ('auto', 'h264_nvenc', 'h264_qsv', 'h264_amf', 'libx264'). Default: auto.",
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
    parser.add_argument(
        "--generate-token",
        action="store_true",
        help="Generate a human approval token for the project (only call after explicit user confirmation).",
    )
    parser.add_argument(
        "--skip-token-check",
        action="store_true",
        help="Bypass token check (only for testing/CI).",
    )
    return parser


def build_video_for_project(
    project_dir: Path,
    audio_mode: str | None = None,
    encoder: str = "auto",
    crf: int = 19,
    preset: str = "medium",
    bg_style: str = "ambient",
    output_mp4: Path | None = None,
    dry_run: bool = False,
    ffmpeg_path: str | None = None,
    start: str | None = None,
    duration: str | float | None = None,
    skip_token_check: bool = False,
) -> Path:
    """Build KTV production MP4 video for a project directory.

    Args:
        project_dir: Path to song project directory.
        audio_mode: Audio mode ('on_vocal', 'off_vocal', 'lr_channel', 'dual_stream').
        encoder: Encoder string or 'auto'.
        crf: CRF factor.
        preset: Preset string.
        bg_style: Background style ('ambient' or 'fill').
        output_mp4: Optional custom output path.
        dry_run: If True, do not run FFmpeg.
        ffmpeg_path: Optional explicit FFmpeg binary path.
        start: Optional start seek position or timecode.
        duration: Optional duration to encode.

    Returns:
        Path: Path to the generated MP4 file.

    Raises:
        RuntimeError: If FFmpeg encoding fails.
    """
    project_dir = project_dir.resolve()
    ffmpeg_bin = find_ffmpeg(ffmpeg_path)

    meta = load_project_meta(project_dir)
    resolved_audio_mode = audio_mode or str(meta.get("audio_mode", "on_vocal"))

    if encoder == "auto":
        resolved_encoder = detect_best_h264_encoder(ffmpeg_bin)
    else:
        resolved_encoder = encoder

    video_bg, inst_audio, vocal_audio, subtitle_ass = resolve_project_inputs(
        project_dir,
        audio_mode=resolved_audio_mode,
        no_subtitle=False,
    )

    output_dir = project_dir / "04_output"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Automated Lifecycle Pruning: clear unconfirmed preview assets and temporary frames
    preview_dir = output_dir / "preview"
    if preview_dir.is_dir() and not dry_run:
        pruned = prune_stale_previews(preview_dir)
        if pruned:
            print(f"[Prune] Cleared {len(pruned)} stale preview assets from {preview_dir.name}: {', '.join(pruned[:5])}{'...' if len(pruned) > 5 else ''}")

    if output_mp4 is None:
        title = str(meta.get("title") or "").strip()
        artist = str(meta.get("artist") or "").strip()
        mode_label = resolved_audio_mode.replace("_", " ")
        if title and artist:
            raw_name = f"【ニコカラ／卡拉OK字幕】{title} - {artist} {mode_label}.mp4"
        elif title:
            raw_name = f"【ニコカラ／卡拉OK字幕】{title} {mode_label}.mp4"
        else:
            raw_name = f"【ニコカラ／卡拉OK字幕】{project_dir.name} {mode_label}.mp4"
        target_output = output_dir / sanitize_filename(raw_name)
    else:
        target_output = output_mp4.resolve()
    target_output.parent.mkdir(parents=True, exist_ok=True)

    ctx = BuildContext(
        ffmpeg_bin=ffmpeg_bin,
        project_dir=project_dir,
        video_bg=video_bg,
        inst_audio=inst_audio,
        vocal_audio=vocal_audio,
        subtitle_ass=subtitle_ass,
        output_mp4=target_output,
        audio_mode=resolved_audio_mode,
        crf=crf,
        preset=preset,
        dry_run=dry_run,
        bg_style=bg_style,
        start=start,
        duration=duration,
        encoder=resolved_encoder,
    )

    if not dry_run and not skip_token_check and start is None and duration is None:
        verify_human_approval_token(project_dir, vocal_audio or inst_audio, ffmpeg_bin)

    cmd = build_ffmpeg_command(ctx)
    if dry_run:
        print("[DRY-RUN] Command:", subprocess.list2cmdline(cmd))
        return target_output

    print(f"[INFO] Rendering video with {resolved_encoder} to: {target_output.name}...")
    t_encode_start = time.perf_counter()
    process = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if process.returncode != 0:
        err_tail = (process.stderr or "")[-2000:]
        raise RuntimeError(f"FFmpeg failed with exit code {process.returncode}:\n{err_tail}")

    dur_sec = round(time.perf_counter() - t_encode_start, 2)
    size_mb = round(target_output.stat().st_size / (1024 * 1024), 2) if target_output.exists() else 0.0
    print(f"[INFO] Rendered successfully in {dur_sec}s ({size_mb} MB) -> {target_output.name}")

    export_video_cover(project_dir, target_output)
    return target_output


def export_video_cover(project_dir: Path, output_mp4: Path) -> Path | None:
    """Export a 1920x1080 delivery cover alongside the production MP4.

    Source priority (per AGENTS.md Video Cover Delivery Standard):
    1. Official MV cover image: `03_video_bg/mv_cover.*` when provided.
    2. Official song artwork: `03_video_bg/cover.jpg|png` composited centered
       on the song's own pre-rendered ambient background.
    Output name mirrors the production MP4 basename with a `.png` extension.

    Args:
        project_dir: Song project directory.
        output_mp4: Path of the rendered production MP4.

    Returns:
        Path of the exported cover PNG, or None when no source art exists.
    """
    try:
        from PIL import Image
    except ImportError:
        print("[Cover] PIL unavailable - skip cover export")
        return None

    bg_dir = project_dir / "03_video_bg"
    out_path = output_mp4.with_suffix(".png")

    source = None
    for name in ("mv_cover.png", "mv_cover.jpg"):
        candidate = bg_dir / name
        if candidate.is_file():
            source = candidate
            break

    if source is not None:
        img = Image.open(source).convert("RGB")
        img = img.resize((1920, 1080), Image.LANCZOS)
        img.save(out_path, "PNG", optimize=True)
        print(f"[Cover] Exported official MV cover -> {out_path.name}")
        return out_path

    art = None
    for name in ("cover.png", "cover.jpg"):
        candidate = bg_dir / name
        if candidate.is_file():
            art = candidate
            break
    ambient = bg_dir / "ambient_bg_1080p.png"
    if art is None or not ambient.is_file():
        print("[Cover] No cover source available - skip cover export")
        return None

    bg = Image.open(ambient).convert("RGB")
    art_img = Image.open(art).convert("RGB")
    art_img = art_img.resize((1080, 1080), Image.LANCZOS)
    x0 = (1920 - 1080) // 2
    canvas = bg.copy()
    canvas.paste(art_img, (x0, 0))
    canvas.save(out_path, "PNG", optimize=True)
    print(f"[Cover] Exported artwork cover -> {out_path.name}")
    return out_path


def main() -> int:
    """Main execution flow for building KTV videos.

    Returns:
        Process exit code.
    """
    parser = build_parser()
    args = parser.parse_args()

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

    if args.generate_token:
        generate_approval_token(project_dir)
        return 0

    try:
        custom_out = Path(args.output).resolve() if args.output else None
        build_video_for_project(
            project_dir,
            audio_mode=args.mode,
            encoder=args.encoder,
            crf=args.crf,
            preset=args.preset,
            bg_style=args.bg_style,
            output_mp4=custom_out,
            dry_run=args.dry_run,
            ffmpeg_path=args.ffmpeg_path,
            start=args.start,
            duration=args.duration,
            skip_token_check=args.skip_token_check,
        )
        return 0
    except Exception as err:
        print(f"[ERROR] Build failed: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
