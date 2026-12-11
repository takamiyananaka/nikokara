#!/usr/bin/env python3
"""End-to-End High-Speed Automated Pipeline Orchestrator for NicoKara production.

Unifies all phases into a single in-process, high-throughput pipeline:
- Phase 1: Parallel audio separation (Demucs) + ambient background caching + NLP tokenization
- Phase 2: In-memory singleton MMS-300m acoustic forced alignment + strict physical gating
- Phase 3: Decoupled W3C JLReq ASS subtitle compilation + layout collision verification
- Phase 4: Core transition preview generation + machine-vision frame assertions
- Phase 5: Hardware-accelerated 1080P MP4 video synthesis + FastStart container QA

Complies with python-specification.md (PEP 585/604, pathlib.Path, explicit utf-8, Google docstrings).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import sys
import time
from pathlib import Path

# Ensure UTF-8 output on Windows console
if sys.platform == "win32":
    os.environ["PYTHONIOENCODING"] = "utf-8"
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Ensure repository root is on sys.path
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.align_with_mms_karaoke import align_all_lines, get_cached_mms_aligner
from scripts.audit_lyrics_nlp import audit_lyrics
from scripts.build_ktv_video import build_video_for_project
from scripts.generate_aligned_ktv_ass import generate_ass_for_project
from scripts.make_ambient_bg_full import generate_ambient_background
from scripts.make_dj_bg import generate_dj_background
from scripts.render_synced_clips import generate_proportional_preview
from scripts.separate_vocals import separate_stems
from scripts.verify_all_gates import run_all_gates
from scripts.verify_production_mp4 import verify_mp4
from scripts.zh_aligner import align_chinese_project
from scripts.zh_ass_generator import generate_zh_ass, verify_zh_ass


def resolve_project_dir(slug_or_path: str) -> Path:
    """Resolve user input string to valid project directory Path.

    Args:
        slug_or_path: Folder name or relative/absolute path to project.

    Returns:
        Path: Resolved project directory.

    Raises:
        FileNotFoundError: If project directory cannot be found.
    """
    candidate = Path(slug_or_path).resolve()
    if candidate.is_dir():
        return candidate
    candidate_sub = WORKSPACE_ROOT / "projects" / slug_or_path
    if candidate_sub.is_dir():
        return candidate_sub
    msg = f"Cannot find project directory for '{slug_or_path}'."
    raise FileNotFoundError(msg)


def run_pipeline(
    project_dir: Path,
    *,
    audio_mode: str = "on_vocal",
    device: str = "auto",
    auto_approve_preview: bool = True,
    skip_separation_if_exists: bool = True,
    skip_preview: bool = False,
) -> dict[str, Any]:
    """Execute end-to-end automated KTV video production pipeline.

    Args:
        project_dir: Root directory of song project.
        audio_mode: Audio mode ('on_vocal', 'off_vocal', 'lr_channel', 'dual_stream').
        device: Torch computing device for Demucs ('cuda', 'cpu', or 'auto').
        auto_approve_preview: If True, automatically proceeds to full render without waiting for human confirmation.
        skip_separation_if_exists: If vocal.wav and instrumental.wav exist, skip Demucs separation.
        skip_preview: If True, skips Phase 4 preview rendering entirely.

    Returns:
        dict[str, Any]: Pipeline execution summary including elapsed times and output paths.

    Raises:
        RuntimeError: If any verification gate fails.
    """
    t_pipeline_start = time.perf_counter()
    summary: dict[str, Any] = {"project": project_dir.name, "stages": {}}

    print("================================================================================")
    print(f"[Pipeline] NicoKara Auto-Pipeline: Starting production for '{project_dir.name}'")
    print("================================================================================")

    audio_dir = project_dir / "01_audio"
    lyrics_dir = project_dir / "02_lyrics"
    bg_dir = project_dir / "03_video_bg"
    out_dir = project_dir / "04_output"

    vocal_wav = audio_dir / "vocal.wav"
    inst_wav = audio_dir / "instrumental.wav"
    cover_img = bg_dir / "cover.jpg"
    ambient_bg = bg_dir / "ambient_bg_1080p.png"
    pv_bg_mp4 = bg_dir / "pv_bg.mp4"
    aligned_json = lyrics_dir / "aligned_full.json"
    timing_ass = lyrics_dir / "timing.ass"

    meta_path = project_dir / "song_meta.json"
    meta: dict[str, object] = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    language = str(meta.get("language", "ja")).lower()
    bg_style = str(meta.get("bg_style", "ambient")).lower()
    summary["language"] = language
    print(f"  [Language Route] Isolated workflow selected: '{language}' (bg_style='{bg_style}')")

    # --------------------------------------------------------------------------
    # Pre-Flight: Fast Furigana Completeness Check (Japanese pipeline only)
    # --------------------------------------------------------------------------
    mono_db_file = lyrics_dir / "mono_lyrics_db.py"
    if language != "zh" and mono_db_file.is_file():
        ok, nlp_errors, _ = audit_lyrics(mono_db_file, show_ambiguous=False)
        if not ok:
            err_msg = f"Pre-flight lyrics validation failed: {len(nlp_errors)} unannotated kanji found:\n  * " + "\n  * ".join(nlp_errors[:5])
            raise RuntimeError(err_msg)
        print("  ✓ Pre-flight NLP furigana integrity verified (zero missing annotations).")

    # --------------------------------------------------------------------------
    # Phase 1: Dual-Lane Async Preparation
    # --------------------------------------------------------------------------
    print("\n[Phase 1/5] Materials & Audio Stem Preparation...")
    t_p1_start = time.perf_counter()

    needs_separation = not (skip_separation_if_exists and vocal_wav.is_file() and inst_wav.is_file())
    needs_bg_render = cover_img.is_file() and not ambient_bg.is_file()

    def task_separate_audio() -> tuple[Path, Path]:
        if needs_separation:
            print("  [Lane A (GPU)] Running Demucs stem separation...")
            return separate_stems(project_dir, device=device)
        print("  [Lane A] Stems already exist, skipping Demucs separation.")
        return vocal_wav, inst_wav

    def task_prepare_visuals() -> Path | None:
        if bg_style == "dj_ring" and not pv_bg_mp4.is_file():
            print("  [Lane B] Rendering DJ beat-reactive spectrum ring background...")
            return generate_dj_background(project_dir)
        if needs_bg_render:
            print("  [Lane B (CPU)] Pre-rendering 1080P full-height ambient background...")
            generate_ambient_background(cover_img, ambient_bg)
            return ambient_bg
        if ambient_bg.is_file() or pv_bg_mp4.is_file():
            print("  [Lane B] Visual background cache already exists.")
            return pv_bg_mp4 if pv_bg_mp4.is_file() else ambient_bg
        print("  [Lane B] Dynamic video background or no static cover present.")
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        fut_audio = executor.submit(task_separate_audio)
        fut_visual = executor.submit(task_prepare_visuals)
        vocal_path, inst_path = fut_audio.result()
        _ = fut_visual.result()

    summary["stages"]["phase1_prep_sec"] = round(time.perf_counter() - t_p1_start, 2)
    print(f"  ✓ Phase 1 complete ({summary['stages']['phase1_prep_sec']}s)")

    # --------------------------------------------------------------------------
    # Phase 2: Acoustic Forced Alignment (Language-Isolated)
    # --------------------------------------------------------------------------
    t_p2_start = time.perf_counter()
    if language == "zh":
        print("\n[Phase 2/5] Chinese Acoustic Forced Alignment with MMS_FA + Dual Gating...")
        _ = align_chinese_project(
            project_dir=project_dir,
            vocal_wav_path=vocal_path,
            output_json_path=aligned_json,
            device=device,
        )
    else:
        print("\n[Phase 2/5] Acoustic Forced Alignment with MMS Karaoke CTC...")
        processor, model = get_cached_mms_aligner()
        _ = align_all_lines(
            vocal_wav_path=vocal_path,
            output_json_path=aligned_json,
            project_dir=project_dir,
            processor=processor,
            model=model,
        )

    summary["stages"]["phase2_align_sec"] = round(time.perf_counter() - t_p2_start, 2)
    print(f"  ✓ Phase 2 complete ({summary['stages']['phase2_align_sec']}s)")

    # --------------------------------------------------------------------------
    # Phase 3: Master ASS Dynamic Subtitle Compilation (Language-Isolated)
    # --------------------------------------------------------------------------
    t_p3_start = time.perf_counter()
    if language == "zh":
        print("\n[Phase 3/5] Compiling Chinese KTV ASS Subtitles...")
        generate_zh_ass(project_dir)
    else:
        print("\n[Phase 3/5] Compiling Master KTV ASS Subtitles with JLReq Typography...")
        generate_ass_for_project(project_dir)

    summary["stages"]["phase3_ass_sec"] = round(time.perf_counter() - t_p3_start, 2)
    print(f"  ✓ Phase 3 complete ({summary['stages']['phase3_ass_sec']}s)")

    # --------------------------------------------------------------------------
    # Phase 4: Core Transition Preview (Adaptive Gatekeeper)
    # --------------------------------------------------------------------------
    if not skip_preview:
        print("\n[Phase 4/5] Core Transition Preview Generation & Quality Inspection...")
        t_p4_start = time.perf_counter()

        preview_mp4 = generate_proportional_preview(
            project_dir,
            audio_mode=audio_mode,
            proportion=0.25,
            auto_approve=auto_approve_preview,
        )

        summary["stages"]["phase4_preview_sec"] = round(time.perf_counter() - t_p4_start, 2)
        print(f"  ✓ Phase 4 preview ready ({summary['stages']['phase4_preview_sec']}s): {preview_mp4.name if preview_mp4 else 'Skipped'}")

    # --------------------------------------------------------------------------
    # Phase 5: Hardware-Accelerated Full Production MP4 Video Build
    # --------------------------------------------------------------------------
    print("\n[Phase 5/5] Synthesizing Full-Length 1080P Production MP4 Video...")
    t_p5_start = time.perf_counter()

    production_mp4 = build_video_for_project(
        project_dir,
        audio_mode=audio_mode,
        encoder="auto",
    )

    summary["stages"]["phase5_build_sec"] = round(time.perf_counter() - t_p5_start, 2)
    print(f"  ✓ Phase 5 video synthesized ({summary['stages']['phase5_build_sec']}s): {production_mp4.name}")

    # --------------------------------------------------------------------------
    # Final Unified CI Gatekeeper Verification
    # --------------------------------------------------------------------------
    print("\n[Quality Assertion] Running Unified CI Gatekeeper Matrix...")
    if language == "zh":
        ass_ok = verify_zh_ass(timing_ass)
        mp4_ok = verify_mp4(production_mp4)
        if not (ass_ok and mp4_ok):
            raise RuntimeError(f"Chinese project '{project_dir.name}' failed QA gates: ass={ass_ok}, mp4={mp4_ok}")
    else:
        gates_passed, gate_results = run_all_gates(project_dir, compact=True)
        if not gates_passed:
            msg = f"Project '{project_dir.name}' failed one or more CI gatekeeper assertions: {gate_results}"
            raise RuntimeError(msg)

    total_time = round(time.perf_counter() - t_pipeline_start, 2)
    summary["total_elapsed_sec"] = total_time
    summary["output_mp4"] = str(production_mp4)

    print("\n================================================================================")
    print(f"[SUCCESS] Finished production for '{project_dir.name}' in {total_time:.1f}s ({total_time / 60:.2f} min)")
    print(f"   Output Video: {production_mp4}")
    print("================================================================================")

    return summary


def main() -> int:
    """CLI entry point for auto_pipeline."""
    parser = argparse.ArgumentParser(description="End-to-End High-Speed Automated Pipeline for NicoKara.")
    parser.add_argument("target", help="Project slug or directory path (e.g. not_your_angel)")
    parser.add_argument("--mode", default="on_vocal", help="Audio mode ('on_vocal', 'off_vocal', etc.)")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Compute device for torch")
    parser.add_argument("--no-auto-approve", action="store_true", help="Pause for human approval on >=4min previews")
    parser.add_argument("--force-separation", action="store_true", help="Force re-running Demucs stem separation")
    parser.add_argument("--skip-preview", action="store_true", help="Skip preview rendering and jump directly to full build")

    args = parser.parse_args()
    try:
        project_dir = resolve_project_dir(args.target)
    except FileNotFoundError as err:
        print(f"[Error] {err}", file=sys.stderr)
        return 1

    try:
        run_pipeline(
            project_dir,
            audio_mode=args.mode,
            device=args.device,
            auto_approve_preview=not args.no_auto_approve,
            skip_separation_if_exists=not args.force_separation,
            skip_preview=args.skip_preview,
        )
        return 0
    except Exception as err:
        print(f"\n[PIPELINE ABORTED] Fatal error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
