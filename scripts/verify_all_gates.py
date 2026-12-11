#!/usr/bin/env python3
"""Unified CI Gatekeeper Audit Matrix for NicoKara production.

Aggregates all 4 strict production quality checks into a single command:
1. Acoustic Alignment Invariants (verify_acoustic_alignment.py): Zero crushed tokens,
   zero bloated tokens, zero intra-word fractures, zero cross-track collisions,
   and monotonic continuity.
2. ASS Subtitle Integrity (verify_ass_integrity.py): Layer collision avoidance,
   W3C JLReq layout validity, countdown dot consistency, intro handover.
3. Timeline Regression Baseline (verify_timeline_regression.py): Zero unintended drift
   against baseline (if aligned_full_baseline.json exists).
4. MP4 Production Standards (verify_production_mp4.py): FastStart container check (moov before mdat),
   H.264 High@L4.1, yuv420p, 48kHz AAC (if production MP4 exists).

Complies with python-specification.md (PEP 585/604, pathlib.Path, explicit utf-8, Google docstrings).
"""

from __future__ import annotations

import argparse
import io
import subprocess
import sys
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from typing import Any

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.verify_acoustic_alignment import verify_alignment
from scripts.verify_ass_integrity import verify_ass
from scripts.verify_timeline_regression import compare_timelines
from scripts.verify_production_mp4 import verify_mp4


def resolve_project_dir(target_path: Path) -> Path:
    """Resolve project directory from path.

    Args:
        target_path: Path to song project directory or child file/folder.

    Returns:
        Path: Resolved root directory of the song project.

    Raises:
        FileNotFoundError: If project directory cannot be determined.
    """
    target = target_path.resolve()
    if target.is_file():
        target = target.parent
    if target.name in ("01_audio", "02_lyrics", "03_video_bg", "04_output"):
        target = target.parent
    if not (target / "song_meta.json").is_file() and not (target / "02_lyrics").is_dir():
        msg = f"Path '{target}' is not a valid song project directory."
        raise FileNotFoundError(msg)
    return target


def check_git_hygiene(workspace_root: Path) -> tuple[bool, str]:
    """Assert public area zero-pollution policy (Git hygiene).

    Ensures root directory and scripts/ do not contain untracked temporary debris
    (e.g. *.wav, *.mp3, *.png, test_*.py, temp_*.py).
    """
    try:
        res = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(workspace_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
    except Exception as err:
        return False, f"Git status check failed: {err}"

    violations: list[str] = []
    scratch_patterns = (".wav", ".mp3", ".flac", ".png", ".jpg", ".jpeg")
    scratch_prefixes = ("test_", "temp_", "tmp_")

    for line in res.stdout.splitlines():
        if not line.strip():
            continue
        status = line[:2]
        rel_path = line[3:].strip().replace('"', '')

        # Check if in root or scripts/
        path_parts = Path(rel_path).parts
        if not path_parts:
            continue

        first_part = path_parts[0]
        if first_part in ("projects", ".git", ".idea", ".vscode"):
            continue

        # In root (.) or scripts/
        fname = Path(rel_path).name.lower()
        if any(fname.endswith(ext) for ext in scratch_patterns) or any(fname.startswith(pfx) for pfx in scratch_prefixes):
            violations.append(rel_path)
        elif len(path_parts) == 1 and status.strip() == "??" and fname not in ("readme.md", "agents.md", ".gitignore"):
            # Untracked arbitrary file in workspace root
            violations.append(rel_path)

    if violations:
        return False, f"FAIL\n[HYGIENE VIOLATION] Public directory contains untracked scratch debris:\n  * " + "\n  * ".join(violations)
    return True, "PASS (Workspace root and scripts/ 100% clean of temporary debris)"


def run_all_gates(
    project_dir: Path,
    *,
    compact: bool = True,
    extract_mp4_keyframes: bool = False,
) -> tuple[bool, dict[str, str]]:
    """Run all available CI gatekeeper checks on target project.

    Args:
        project_dir: Root directory of target song project.
        compact: Whether to suppress verbose sub-audit logs on success.
        extract_mp4_keyframes: Whether to extract verification keyframes when verifying MP4.

    Returns:
        tuple[bool, dict[str, str]]: Overall pass/fail status and mapping of gate -> status message.
    """
    results: dict[str, str] = {}
    all_passed = True

    aligned_json = project_dir / "02_lyrics" / "aligned_full.json"
    baseline_json = project_dir / "02_lyrics" / "aligned_full_baseline.json"
    timing_ass = project_dir / "02_lyrics" / "timing.ass"

    # Find latest production MP4 in 04_output (exclude preview)
    out_dir = project_dir / "04_output"
    production_mp4s: list[Path] = []
    if out_dir.is_dir():
        for f in out_dir.iterdir():
            if f.is_file() and f.suffix.lower() == ".mp4" and "preview" not in f.name.lower():
                production_mp4s.append(f)
    latest_mp4 = sorted(production_mp4s, key=lambda p: p.stat().st_mtime, reverse=True)[0] if production_mp4s else None

    # 1. Acoustic Alignment Check
    if aligned_json.is_file():
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        try:
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                pass_acoustic = verify_alignment(aligned_json, compact=compact)
        except Exception as e:
            pass_acoustic = False
            buf_err.write(str(e))

        if pass_acoustic:
            results["acoustic_invariants"] = "PASS (0 crushed, 0 bloated, 0 fractures, 0 collisions)"
        else:
            all_passed = False
            err_log = buf_out.getvalue() + "\n" + buf_err.getvalue()
            results["acoustic_invariants"] = f"FAIL\n{err_log.strip()}"
    else:
        results["acoustic_invariants"] = "SKIP (aligned_full.json not found)"

    # 2. ASS Integrity Check
    if timing_ass.is_file():
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        try:
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                pass_ass = verify_ass(timing_ass)
        except Exception as e:
            pass_ass = False
            buf_err.write(str(e))

        if pass_ass:
            results["ass_integrity"] = "PASS (W3C JLReq layout, 0 collisions, intro handover OK)"
        else:
            all_passed = False
            err_log = buf_out.getvalue() + "\n" + buf_err.getvalue()
            results["ass_integrity"] = f"FAIL\n{err_log.strip()}"
    else:
        results["ass_integrity"] = "SKIP (timing.ass not found)"

    # 3. Timeline Baseline Regression Check (Conditional)
    if baseline_json.is_file() and aligned_json.is_file():
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        try:
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                pass_regression = compare_timelines(baseline_json, aligned_json)
        except Exception as e:
            pass_regression = False
            buf_err.write(str(e))

        if pass_regression:
            results["timeline_regression"] = "PASS (Zero drift <= 40ms on non-target lines)"
        else:
            all_passed = False
            err_log = buf_out.getvalue() + "\n" + buf_err.getvalue()
            results["timeline_regression"] = f"FAIL\n{err_log.strip()}"
    else:
        results["timeline_regression"] = "SKIP (No baseline snapshot registered)"

    # 4. Production MP4 Container Check (Conditional)
    if latest_mp4 and latest_mp4.is_file():
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        try:
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                pass_mp4 = verify_mp4(latest_mp4)
        except Exception as e:
            pass_mp4 = False
            buf_err.write(str(e))

        if pass_mp4:
            results["mp4_container"] = f"PASS (FastStart enabled, H.264 High@L4.1, yuv420p, 48kHz AAC) [{latest_mp4.name}]"
        else:
            all_passed = False
            err_log = buf_out.getvalue() + "\n" + buf_err.getvalue()
            results["mp4_container"] = f"FAIL\n{err_log.strip()}"
    else:
        results["mp4_container"] = "SKIP (Production MP4 not rendered yet)"

    # 5. Git Hygiene & Public Area Zero-Pollution Gate
    workspace_root = Path(__file__).resolve().parent.parent
    pass_hygiene, msg_hygiene = check_git_hygiene(workspace_root)
    if pass_hygiene:
        results["git_hygiene"] = msg_hygiene
    else:
        all_passed = False
        results["git_hygiene"] = msg_hygiene

    # Print summary
    if compact and all_passed:
        active_gates = [f"{k}: OK" for k, v in results.items() if not v.startswith("SKIP")]
        print(f"[ALL GATES PASSED] Project '{project_dir.name}' | " + " | ".join(active_gates))
    else:
        print("=" * 80)
        print(f"UNIFIED CI GATEKEEPER AUDIT REPORT: {project_dir.name}")
        print("=" * 80)
        for gate, msg in results.items():
            status = "PASS" if msg.startswith("PASS") else ("SKIP" if msg.startswith("SKIP") else "FAIL")
            print(f"[{status:4s}] {gate}:")
            if "\n" in msg:
                for line in msg.splitlines():
                    print(f"       {line}")
            else:
                print(f"       {msg}")
        print("=" * 80)
        final_verdict = "100% CLEAN [PASSED]" if all_passed else "REJECTED [FAILED]"
        print(f"FINAL AUDIT VERDICT: {final_verdict}")
        print("=" * 80)

    return all_passed, results


def main() -> int:
    """CLI entry point for unified gatekeeper verification."""
    parser = argparse.ArgumentParser(description="Unified CI Gatekeeper Audit Matrix for NicoKara projects.")
    parser.add_argument("target", type=Path, help="Path to song project directory or subdirectory")
    parser.add_argument("--verbose", action="store_true", help="Print verbose details even on success")
    parser.add_argument("--extract-keyframes", action="store_true", help="Extract MP4 verification keyframes during check")

    args = parser.parse_args()
    try:
        project_dir = resolve_project_dir(args.target)
    except FileNotFoundError as err:
        print(f"[Error] {err}", file=sys.stderr)
        return 1

    passed, _ = run_all_gates(
        project_dir,
        compact=not args.verbose,
        extract_mp4_keyframes=args.extract_keyframes,
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
