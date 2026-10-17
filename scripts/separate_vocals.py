#!/usr/bin/env python3
"""Stem separation script using Demucs v4 to extract vocal.wav and instrumental.wav.

Complies with python-specification.md (PEP 585/604, pathlib.Path, explicit utf-8).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def separate_stems(project_dir: Path, jobs: int = 4) -> tuple[Path, Path]:
    """Separate original audio into vocal.wav and instrumental.wav using Demucs.

    Args:
        project_dir: Root directory of song project.
        jobs: Number of parallel CPU jobs for Demucs.

    Returns:
        tuple[Path, Path]: (vocal_wav_path, instrumental_wav_path)
    """
    audio_dir = project_dir / "01_audio"
    original_mp3 = audio_dir / "original.mp3"
    original_flac = audio_dir / "original.flac"

    if original_mp3.exists():
        input_audio = original_mp3
    elif original_flac.exists():
        input_audio = original_flac
    else:
        msg = f"No original.(mp3|flac) found in {audio_dir}"
        raise FileNotFoundError(msg)

    out_temp = audio_dir / "_demucs_temp"
    out_temp.mkdir(parents=True, exist_ok=True)

    # Set HF_ENDPOINT for reliable download in regions requiring mirrors
    env = os.environ.copy()
    env["HF_ENDPOINT"] = "https://hf-mirror.com"

    cmd = [
        sys.executable, "-m", "demucs",
        "--two-stems", "vocals",
        "-d", "cpu",
        "-j", str(jobs),
        "-o", str(out_temp),
        str(input_audio),
    ]

    print(f"Running Demucs separation on {input_audio.name} (jobs={jobs})...")
    subprocess.run(cmd, env=env, check=True)

    track_name = input_audio.stem
    demucs_out_dir = out_temp / "htdemucs" / track_name
    src_vocals = demucs_out_dir / "vocals.wav"
    src_no_vocals = demucs_out_dir / "no_vocals.wav"

    if not src_vocals.exists() or not src_no_vocals.exists():
        msg = f"Demucs output missing expected stems in {demucs_out_dir}"
        raise RuntimeError(msg)

    vocal_dst = audio_dir / "vocal.wav"
    inst_dst = audio_dir / "instrumental.wav"

    shutil.copy2(src_vocals, vocal_dst)
    shutil.copy2(src_no_vocals, inst_dst)
    print(f"Vocal stem saved to: {vocal_dst}")
    print(f"Instrumental stem saved to: {inst_dst}")

    # Clean up temp
    shutil.rmtree(out_temp, ignore_errors=True)
    return vocal_dst, inst_dst


def main() -> None:
    """CLI entry point for audio stem separation."""
    parser = argparse.ArgumentParser(description="Separate original audio using Demucs.")
    parser.add_argument("project_path", type=Path, help="Path to project directory")
    parser.add_argument("--jobs", type=int, default=4, help="Number of CPU worker jobs")
    args = parser.parse_args()

    vocal_p, inst_p = separate_stems(args.project_path, jobs=args.jobs)
    print(f"Separation complete: vocal={vocal_p.exists()}, inst={inst_p.exists()}")


if __name__ == "__main__":
    main()
