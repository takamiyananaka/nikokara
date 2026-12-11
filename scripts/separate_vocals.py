#!/usr/bin/env python3
"""Tiered stem separation script with DSP phase cancellation and Demucs v4 fallback.

Architecture:
- Tier 1: Bit-perfect DSP Phase Cancellation when matching instrumental.* stem exists (zero neural artifacts).
- Tier 2: Demucs v4 HTDemucs AI neural separation when instrumental is absent or non-coherent.

Complies with python-specification.md (PEP 585/604, pathlib.Path, explicit utf-8).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from scipy.io import wavfile
import torch

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.env_utils import get_ffmpeg_bin


def find_audio_file(audio_dir: Path, stem_prefix: str) -> Path | None:
    """Find audio file with standard extensions (.wav, .flac, .mp3, .m4a)."""
    for ext in (".wav", ".flac", ".mp3", ".m4a", ".ogg"):
        p = audio_dir / f"{stem_prefix}{ext}"
        if p.is_file():
            return p
    return None


def convert_to_wav_48k(input_path: Path, output_path: Path) -> Path:
    """Ensure audio file is converted to 48kHz stereo WAV using FFmpeg."""
    if input_path.suffix.lower() == ".wav" and input_path == output_path:
        return output_path
    ffmpeg = get_ffmpeg_bin()
    cmd = [
        str(ffmpeg), "-y",
        "-i", str(input_path),
        "-ar", "48000",
        "-ac", "2",
        str(output_path),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return output_path


def attempt_dsp_phase_cancellation(
    audio_dir: Path,
    orig_path: Path,
    inst_path: Path,
    correlation_threshold: float = 0.80,
) -> bool:
    """Attempt Tier 1 DSP Phase Cancellation.

    Aligns sample lag via cross-correlation and scales gain via least-squares.
    If correlation >= correlation_threshold, writes vocal.wav and returns True.
    """
    temp_orig_wav = audio_dir / "_temp_orig_48k.wav"
    temp_inst_wav = audio_dir / "_temp_inst_48k.wav"
    vocal_dst = audio_dir / "vocal.wav"
    inst_dst = audio_dir / "instrumental.wav"

    try:
        convert_to_wav_48k(orig_path, temp_orig_wav)
        convert_to_wav_48k(inst_path, temp_inst_wav)

        sr_o, a_orig = wavfile.read(str(temp_orig_wav))
        sr_i, a_inst = wavfile.read(str(temp_inst_wav))

        min_len = min(len(a_orig), len(a_inst))
        if min_len < sr_o * 5:
            return False

        orig_f = a_orig[:min_len].astype(np.float64) / 32768.0
        inst_f = a_inst[:min_len].astype(np.float64) / 32768.0

        o_mono = orig_f.mean(axis=1) if orig_f.ndim == 2 else orig_f
        i_mono = inst_f.mean(axis=1) if inst_f.ndim == 2 else inst_f

        # Search optimal sample lag within [-1000, 1000] samples using first 60 seconds
        test_len = min(min_len, 60 * sr_o)
        o_sub = o_mono[:test_len]
        i_sub = i_mono[:test_len]

        norm_o = np.sqrt(np.sum(o_sub**2))
        norm_i = np.sqrt(np.sum(i_sub**2))
        if norm_o < 1e-6 or norm_i < 1e-6:
            return False

        best_lag = 0
        max_corr = -1.0
        for lag in range(-500, 501, 2):
            if lag < 0:
                s_o = o_sub[:lag]
                s_i = i_sub[-lag:]
            elif lag > 0:
                s_o = o_sub[lag:]
                s_i = i_sub[:-lag]
            else:
                s_o = o_sub
                s_i = i_sub
            corr = np.dot(s_o, s_i) / (norm_o * norm_i)
            if corr > max_corr:
                max_corr = corr
                best_lag = lag

        print(f"[Tier 1 DSP] Cross-correlation score: {max_corr:.4f} (lag: {best_lag} samples)")
        if max_corr < correlation_threshold:
            print(f"[Tier 1 DSP] Correlation {max_corr:.4f} < {correlation_threshold}. Non-coherent mix, skipping.")
            return False

        # Apply optimal lag shift
        if best_lag < 0:
            aligned_orig = orig_f[:best_lag]
            aligned_inst = inst_f[-best_lag:]
        elif best_lag > 0:
            aligned_orig = orig_f[best_lag:]
            aligned_inst = inst_f[:-best_lag]
        else:
            aligned_orig = orig_f
            aligned_inst = inst_f

        # Least squares gain scaling
        a_i_flat = aligned_inst.flatten()
        a_o_flat = aligned_orig.flatten()
        denom = np.dot(a_i_flat, a_i_flat)
        gain = (np.dot(a_o_flat, a_i_flat) / denom) if denom > 1e-9 else 1.0

        vocal_signal = aligned_orig - gain * aligned_inst
        vocal_int16 = np.clip(vocal_signal * 32768.0, -32768.0, 32767.0).astype(np.int16)

        wavfile.write(str(vocal_dst), sr_o, vocal_int16)
        if inst_path != inst_dst:
            shutil.copy2(temp_inst_wav, inst_dst)

        print(f"[Tier 1 DSP] ✓ Phase cancellation succeeded! Saved studio vocal to: {vocal_dst}")
        return True

    except Exception as err:
        print(f"[Tier 1 DSP] Phase cancellation encountered error: {err}")
        return False
    finally:
        temp_orig_wav.unlink(missing_ok=True)
        temp_inst_wav.unlink(missing_ok=True)


def separate_stems(
    project_dir: Path,
    jobs: int | None = None,
    device: str = "auto",
) -> tuple[Path, Path]:
    """Separate audio into vocal.wav and instrumental.wav using Tiered separation.

    Tier 1: DSP Phase Cancellation if instrumental candidate exists.
    Tier 2: Demucs v4 HTDemucs AI neural separation as fallback.

    Args:
        project_dir: Root directory of song project.
        jobs: Number of CPU worker jobs for Demucs.
        device: Device to use for Demucs ('cuda', 'cpu', or 'auto').

    Returns:
        tuple[Path, Path]: (vocal_wav_path, instrumental_wav_path)
    """
    audio_dir = project_dir / "01_audio"
    orig_file = find_audio_file(audio_dir, "original")
    if orig_file is None:
        raise FileNotFoundError(f"No original.(wav|flac|mp3) found in {audio_dir}")

    # Check for existing instrumental candidate (e.g. instrumental_official or instrumental)
    inst_candidates = [
        find_audio_file(audio_dir, "instrumental_official"),
        find_audio_file(audio_dir, "instrumental"),
    ]
    inst_file = next((f for f in inst_candidates if f and f.is_file()), None)

    if inst_file is not None and inst_file != (audio_dir / "instrumental.wav"):
        print(f"[Stem Separation] Found instrumental stem: {inst_file.name}. Attempting Tier 1 DSP Phase Cancellation...")
        if attempt_dsp_phase_cancellation(audio_dir, orig_file, inst_file):
            return audio_dir / "vocal.wav", audio_dir / "instrumental.wav"

    # Tier 2: Demucs v4 HTDemucs Neural Separation
    print("[Stem Separation] Running Tier 2 (Demucs v4 HTDemucs neural separation)...")
    if jobs is None:
        jobs = 1 if sys.platform == "win32" else 4

    out_temp = audio_dir / "_demucs_temp"
    out_temp.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["HF_ENDPOINT"] = "https://hf-mirror.com"

    resolved_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device

    cmd = [
        sys.executable, "-m", "demucs",
        "--two-stems", "vocals",
        "-d", resolved_device,
    ]
    if resolved_device == "cpu":
        cmd.extend(["-j", str(jobs)])
    cmd.extend([
        "-o", str(out_temp),
        str(orig_file),
    ])

    subprocess.run(cmd, env=env, check=True)

    track_name = orig_file.stem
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
    parser = argparse.ArgumentParser(description="Separate audio stems using Tier 1 DSP or Tier 2 Demucs.")
    parser.add_argument("project_path", type=Path, help="Path to project directory")
    parser.add_argument(
        "--jobs",
        type=int,
        default=1 if sys.platform == "win32" else 4,
        help="Number of CPU worker jobs (default: 1 on Windows, 4 on others)",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Device to use for Demucs separation ('auto', 'cuda', or 'cpu'). Default: auto.",
    )
    args = parser.parse_args()

    vocal_p, inst_p = separate_stems(args.project_path, jobs=args.jobs, device=args.device)
    print(f"Separation complete: vocal={vocal_p.exists()}, inst={inst_p.exists()}")


if __name__ == "__main__":
    main()
