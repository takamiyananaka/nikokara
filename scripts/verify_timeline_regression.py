#!/usr/bin/env python3
"""Automated CI timeline regression and drift assertion gatekeeper for nikokara.

Complies with python-specification.md:
- PEP 585/604, pathlib.Path, explicit utf-8, Google-style docstrings.
- Asserts that when tuning specific lines, non-target lines exhibit zero unintended drift (<= 40ms).
- Fails with exit code 1 if unapproved lines deviate from the established baseline.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load_lines(json_path: Path) -> dict[str, dict]:
    """Load lines keyed by (track_type, line_index) from aligned json.

    Args:
        json_path: Path to aligned_full.json.

    Returns:
        dict[str, dict]: Keyed dictionary of line dictionaries.
    """
    if not json_path.is_file():
        msg = f"Alignment file not found: {json_path}"
        raise FileNotFoundError(msg)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        raw_list = data.get("lead_lines", []) + data.get("backing_lines", [])
        if not raw_list and "lines" in data:
            raw_list = data["lines"]
    else:
        raw_list = data

    result = {}
    for item in raw_list:
        tt = item.get("track_type", "lead")
        idx = item.get("line_index", 0)
        key = f"{tt}_{idx}"
        result[key] = item
    return result


def compare_timelines(
    baseline_path: Path,
    current_path: Path,
    allowed_lines: set[str] | None = None,
    max_drift: float = 0.040,
) -> bool:
    """Compare current alignment against baseline to guarantee zero regression.

    Args:
        baseline_path: Path to verified baseline aligned_full.json.
        current_path: Path to newly generated aligned_full.json.
        allowed_lines: Set of line keys allowed to change (e.g., {'lead_6', 'backing_3'}).
        max_drift: Maximum acceptable onset/release deviation in seconds (default: 40ms).

    Returns:
        bool: True if zero unintended regression detected, False otherwise.
    """
    if allowed_lines is None:
        allowed_lines = set()

    baseline = load_lines(baseline_path)
    current = load_lines(current_path)

    violations: list[str] = []
    checked_count = 0

    for key, b_line in baseline.items():
        if key not in current:
            violations.append(f"Line {key} present in baseline but missing in current!")
            continue

        checked_count += 1
        if key in allowed_lines:
            continue

        c_line = current[key]
        b_onset = b_line.get("line_onset", b_line.get("t_acoustic_onset", 0.0))
        c_onset = c_line.get("line_onset", c_line.get("t_acoustic_onset", 0.0))
        b_rel = b_line.get("line_release", 0.0)
        c_rel = c_line.get("line_release", 0.0)

        onset_drift = abs(c_onset - b_onset)
        rel_drift = abs(c_rel - b_rel)

        if onset_drift > max_drift or rel_drift > max_drift:
            violations.append(
                f"Regression on non-target {key}: "
                f"onset drift={onset_drift * 1000:.1f}ms (base={b_onset:.3f}s, curr={c_onset:.3f}s), "
                f"release drift={rel_drift * 1000:.1f}ms (base={b_rel:.3f}s, curr={c_rel:.3f}s)"
            )

    print(f"Comparing timelines: Baseline ({len(baseline)} lines) vs Current ({len(current)} lines)...")
    print(f"Allowed target lines: {sorted(allowed_lines) if allowed_lines else 'None (Strict 100% Invariance)'}")
    print(f"Audit tolerance threshold: {max_drift * 1000:.1f}ms")

    if violations:
        print("\n[FAIL] Timeline regression detected on non-target lines:")
        for v in violations:
            print(f"  - {v}")
        return False

    print(f"\n[SUCCESS] All {checked_count} lines verified: 0 unintended regressions (all <= {max_drift * 1000:.1f}ms)!")
    return True


def resolve_paths(target: Path, current: Path | None) -> tuple[Path, Path]:
    """Resolve baseline and current paths from CLI arguments.

    Args:
        target: Project directory or baseline json path.
        current: Optional current json path.

    Returns:
        tuple[Path, Path]: (baseline_path, current_path)
    """
    if current is not None:
        return target, current

    if target.is_dir():
        curr_path = target / "02_lyrics" / "aligned_full.json"
        base_path = target / "02_lyrics" / "aligned_full_baseline.json"
        if base_path.is_file():
            return base_path, curr_path

        import subprocess

        try:
            rel_path = curr_path.as_posix()
            res = subprocess.run(
                ["git", "show", f"HEAD:{rel_path}"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            base_path.write_text(res.stdout, encoding="utf-8")
            print(f"Extracted baseline snapshot from git HEAD: {base_path}")
            return base_path, curr_path
        except Exception as e:
            msg = f"Baseline file not found at {base_path} and failed to extract from git HEAD: {e}"
            raise FileNotFoundError(msg) from e

    raise ValueError(f"When providing a single path argument, it must be a project directory: {target}")


def main() -> None:
    """CLI entrypoint for timeline regression audit."""
    parser = argparse.ArgumentParser(description="Zero-regression timeline validator for NicoKara KTV.")
    parser.add_argument("baseline", type=Path, help="Path to established baseline aligned_full.json or project directory")
    parser.add_argument("current", type=Path, nargs="?", default=None, help="Path to current aligned_full.json to verify")
    parser.add_argument(
        "--allow",
        "--allowed",
        dest="allow",
        type=str,
        default="",
        help="Comma-separated list of allowed target keys to change (e.g. 'lead_6,backing_3')",
    )
    parser.add_argument(
        "--max-drift",
        type=float,
        default=0.040,
        help="Maximum allowable drift in seconds for non-target lines (default: 0.040 = 40ms)",
    )

    args = parser.parse_args()
    allowed = {item.strip() for item in args.allow.split(",") if item.strip()}
    base_path, curr_path = resolve_paths(args.baseline, args.current)

    passed = compare_timelines(base_path, curr_path, allowed, args.max_drift)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
