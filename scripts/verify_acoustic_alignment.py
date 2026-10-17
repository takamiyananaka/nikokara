#!/usr/bin/env python3
"""Automated CI acoustic alignment verification gatekeeper for nikokara.

Complies with python-specification.md:
- PEP 585/604, pathlib.Path, explicit utf-8, Google-style docstrings.
- Asserts 100% success on all lines.
- Asserts 0 tokens with crushed (<0.12s) durations.
- Asserts monotonic timestamps and valid inter-line gaps.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def verify_alignment(json_path: Path) -> bool:
    """Verify acoustic alignment json file meets quality invariants.

    Args:
        json_path: Path to aligned_full.json.

    Returns:
        bool: True if all invariants pass.

    Raises:
        AssertionError: If any quality invariant is violated.
    """
    if not json_path.is_file():
        msg = f"Aligned json file not found: {json_path}"
        raise FileNotFoundError(msg)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        lead_lines = data.get("lead_lines", [])
        backing_lines = data.get("backing_lines", [])
        if not lead_lines and "lines" in data:
            lead_lines = [l for l in data["lines"] if l.get("track_type", "lead") == "lead"]
            backing_lines = [l for l in data["lines"] if l.get("track_type") == "backing"]
    else:
        lead_lines = [l for l in data if l.get("track_type", "lead") == "lead"]
        backing_lines = [l for l in data if l.get("track_type") == "backing"]

    print(
        f"Verifying acoustic alignment in {json_path.name}: "
        f"{len(lead_lines)} lead lines, {len(backing_lines)} backing lines..."
    )

    crushed_tokens: list[str] = []
    monotonicity_violations: list[str] = []
    negative_gaps: list[str] = []

    for track_name, track_lines in [("Lead", lead_lines), ("Backing", backing_lines)]:
        for idx, line in enumerate(track_lines):
            l_idx = line["line_index"]
            raw_text = line["raw_text"]
            tokens = line["tokens"]
            line_onset = line["line_onset"]
            line_release = line["line_release"]

            # Check singing tokens
            prev_end = line_onset
            for t in tokens:
                if t["is_punct"]:
                    continue
                dur = t["duration"]
                t_start = t["abs_start"]
                t_end = t["abs_end"]
                tok_text = t["text"]

                if dur < 0.12:
                    crushed_tokens.append(
                        f"[{track_name}] Line {l_idx:02d} '{raw_text}': Token '{tok_text}' has duration {dur:.2f}s < 0.12s"
                    )

                if t_start < prev_end - 0.001 or t_end < t_start:
                    monotonicity_violations.append(
                        f"[{track_name}] Line {l_idx:02d} '{raw_text}': Token '{tok_text}' non-monotonic ({t_start:.2f}->{t_end:.2f}, prev={prev_end:.2f})"
                    )
                prev_end = t_end

            # Check intra-track inter-line gap
            if idx + 1 < len(track_lines):
                next_line = track_lines[idx + 1]
                next_onset = next_line["line_onset"]
                gap = next_onset - line_release
                if gap < -0.05:
                    negative_gaps.append(
                        f"[{track_name}] Line {l_idx:02d} -> {next_line['line_index']:02d}: Negative gap {gap:+.2f}s (release={line_release:.2f}, next_onset={next_onset:.2f})"
                    )

    print("--- Quality Audit Results ---")
    print(f"  Lead lines audited: {len(lead_lines)}")
    print(f"  Backing lines audited: {len(backing_lines)}")
    print(f"  Crushed tokens (<0.12s): {len(crushed_tokens)}")
    print(f"  Monotonicity violations: {len(monotonicity_violations)}")
    print(f"  Negative intra-track gaps: {len(negative_gaps)}")

    if crushed_tokens:
        for err in crushed_tokens[:10]:
            print(f"    [CRUSHED] {err}")
    if monotonicity_violations:
        for err in monotonicity_violations[:10]:
            print(f"    [MONO] {err}")
    if negative_gaps:
        for err in negative_gaps[:10]:
            print(f"    [GAP] {err}")

    assert len(lead_lines) >= 60, f"Expected >= 60 lead lines, got {len(lead_lines)}"
    assert len(backing_lines) >= 6, f"Expected >= 6 backing lines, got {len(backing_lines)}"
    assert not crushed_tokens, f"Found {len(crushed_tokens)} crushed tokens!"
    assert not monotonicity_violations, f"Found {len(monotonicity_violations)} monotonicity violations!"
    assert not negative_gaps, f"Found {len(negative_gaps)} negative gaps!"

    print("\n[SUCCESS] All 100% of acoustic alignment quality invariants PASSED!\n")
    return True


def main() -> None:
    """CLI entry point for alignment verification."""
    parser = argparse.ArgumentParser(description="Verify acoustic alignment quality.")
    parser.add_argument("json_path", type=Path, help="Path to aligned_full.json")
    args = parser.parse_args()

    success = verify_alignment(args.json_path)
    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()
