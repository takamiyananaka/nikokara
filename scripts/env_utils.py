#!/usr/bin/env python3
"""Centralized environment, toolchain, and model resolver for Nikokara pipeline.

Provides dynamic resolution for FFmpeg binaries, font files, and HuggingFace
acoustic forced alignment models without machine-specific hardcoded paths.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil


def get_ffmpeg_bin() -> Path:
    """Locate a valid FFmpeg executable across environment and system fallbacks.

    Resolution order:
    1. Environment variable `FFMPEG_PATH`.
    2. `imageio_ffmpeg.get_ffmpeg_exe()`.
    3. System PATH lookup (`shutil.which('ffmpeg')`).
    4. Known platform fallbacks (CapCut bundled ffmpeg, standard installation paths).

    Returns:
        Path: Resolved Path pointing to the FFmpeg executable.

    Raises:
        FileNotFoundError: If no valid FFmpeg executable is found.
    """
    # 1. Environment variable
    env_ffmpeg = os.environ.get("FFMPEG_PATH")
    if env_ffmpeg:
        p = Path(env_ffmpeg).resolve()
        if p.is_file():
            return p

    # 2. imageio_ffmpeg
    try:
        import imageio_ffmpeg

        exe = Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve()
        if exe.is_file():
            return exe
    except Exception:
        pass

    # 3. System PATH
    which_path = shutil.which("ffmpeg")
    if which_path:
        return Path(which_path).resolve()

    # 4. Known platform standard fallbacks
    known_fallbacks = [
        Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
        Path(r"C:\Program Files\ffmpeg\bin\ffmpeg.exe"),
        Path(r"/usr/bin/ffmpeg"),
        Path(r"/usr/local/bin/ffmpeg"),
    ]

    for candidate in known_fallbacks:
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        "FFmpeg executable not found. Please set the FFMPEG_PATH environment variable, "
        "install FFmpeg to PATH, or install the `imageio-ffmpeg` package."
    )


def get_font_path() -> str:
    """Locate the primary KTV Japanese bold font or a compatible fallback.

    Resolution order:
    1. Environment variable `KTV_FONT_PATH`.
    2. Standard Windows BIZ-UDGothic Bold font (`C:/Windows/Fonts/BIZ-UDGothicB.ttc`).
    3. System Japanese / CJK fallback fonts (Windows / Linux / macOS).

    Returns:
        str: Absolute path to the physical font file.

    Raises:
        FileNotFoundError: If no valid physical font file is found on the system.
    """
    env_font = os.environ.get("KTV_FONT_PATH")
    if env_font:
        p = Path(env_font).resolve()
        if p.is_file():
            return str(p)

    candidates = [
        # Windows standard fonts
        Path(r"C:\Windows\Fonts\BIZ-UDGothicB.ttc"),
        Path(r"C:\Windows\Fonts\BIZ-UDGothicR.ttc"),
        Path(r"C:\Windows\Fonts\msgothic.ttc"),
        Path(r"C:\Windows\Fonts\meiryo.ttc"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        # Linux standard fonts
        Path(r"/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
        Path(r"/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc"),
        Path(r"/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc"),
        Path(r"/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
        # macOS standard fonts
        Path(r"/System/Library/Fonts/PingFang.ttc"),
        Path(r"/System/Library/Fonts/Hiragino Sans GB.ttc"),
        Path(r"/Library/Fonts/Arial Unicode.ttf"),
    ]

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate.resolve())

    msg = (
        "No usable CJK / Japanese TrueType/OpenType font file (.ttc / .ttf) was found on this system.\n"
        "Pillow's FreeType renderer requires an existing physical font file on disk.\n"
        "Please install 'BIZ-UDGothicB.ttc' or 'NotoSansCJK-Bold.ttc', or set the 'KTV_FONT_PATH' "
        "environment variable to point directly to a valid font file."
    )
    raise FileNotFoundError(msg)


def get_aligner_model_path() -> str:
    """Resolve the NextFire MMS Karaoke forced aligner model identifier or local snapshot.

    Resolution order:
    1. Environment variable `KARAOKE_ALIGNER_MODEL`.
    2. HuggingFace hub cache snapshots (`~/.cache/huggingface/hub/models--NextFire--mms-300m-ForcedAligner-karaoke-ja-Latn/snapshots/*`),
       picking the newest snapshot folder if present.
    3. Official HuggingFace repo identifier: `"NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn"`.

    Returns:
        str: Local path to snapshot directory, or HuggingFace repo identifier.
    """
    env_model = os.environ.get("KARAOKE_ALIGNER_MODEL")
    if env_model:
        return env_model.strip()

    cache_snapshots_dir = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--NextFire--mms-300m-ForcedAligner-karaoke-ja-Latn"
        / "snapshots"
    )

    if cache_snapshots_dir.is_dir():
        snapshot_dirs = [d for d in cache_snapshots_dir.iterdir() if d.is_dir()]
        if snapshot_dirs:
            # Sort by last modification time descending to select newest
            snapshot_dirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
            return str(snapshot_dirs[0].resolve())

    return "NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn"
