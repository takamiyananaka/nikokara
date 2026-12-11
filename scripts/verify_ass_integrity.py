#!/usr/bin/env python3
"""Validate ASS subtitle integrity, layout collision, intro handover, and countdown consistency."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys


def parse_ass_time(time_str: str) -> float:
    """Parse ASS timestamp H:MM:SS.cs into seconds."""
    parts = time_str.split(":")
    hours = int(parts[0])
    minutes = int(parts[1])
    seconds = float(parts[2])
    return round(hours * 3600 + minutes * 60 + seconds, 3)


def verify_ass(ass_path: Path) -> bool:
    """Verify all integrity and layout constraints of generated KTV ASS file."""
    if not ass_path.is_file():
        raise FileNotFoundError(f"ASS file not found: {ass_path}")

    # Determine project directory from ass_path
    if ass_path.parent.name == "02_lyrics":
        project_dir = ass_path.parent.parent
    else:
        project_dir = ass_path.parent

    # Dynamically load mono_lyrics_db if present
    db_path = project_dir / "02_lyrics" / "mono_lyrics_db.py"
    mono_lyrics: list = []
    backing_lyrics: list = []
    if db_path.is_file():
        spec = importlib.util.spec_from_file_location("mono_lyrics_db", db_path)
        if spec and spec.loader:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            mono_lyrics = getattr(module, "MONO_LYRICS", [])
            backing_lyrics = getattr(module, "BACKING_LYRICS", [])

    # Dynamically load song_meta.json
    meta_path = project_dir / "song_meta.json"
    source = ""
    disable_countdown = False
    if meta_path.is_file():
        try:
            with meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
                source = str(meta.get("source") or "").strip()
                style_cfg = meta.get("style", {}) if isinstance(meta.get("style"), dict) else {}
                disable_countdown = bool(style_cfg.get("disable_countdown") or meta.get("disable_countdown") or False)
        except Exception as err:
            print(f"[Warning] Failed to read {meta_path}: {err}")
    expected_intro_lines = 3 if source else 2

    with open(ass_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    dialogues: list[dict] = []
    for line in lines:
        if line.startswith("Dialogue:"):
            parts = line.strip().split(",", 9)
            layer = int(parts[0].split()[1])
            start = parse_ass_time(parts[1])
            end = parse_ass_time(parts[2])
            style = parts[3]
            text = parts[9]
            dialogues.append({
                "layer": layer,
                "start": start,
                "end": end,
                "style": style,
                "text": text,
            })

    print(f"Parsed {len(dialogues)} Dialogue lines from {ass_path.name}.")

    # 1. Assert start < end for all lines
    invalid_durations = [d for d in dialogues if d["start"] >= d["end"]]
    assert len(invalid_durations) == 0, f"Found invalid durations: {invalid_durations}"
    print("Check 1: All Dialogue lines have start < end: PASSED.")

    # 2. Check track collisions
    base_lines = [d for d in dialogues if d["layer"] == 0 and d["style"] == "KTV_Main_Base"]
    track1_lines = [d for d in base_lines if re.search(r",\s*760(?:\.0)?\)", d["text"])]
    track2_lines = [d for d in base_lines if re.search(r",\s*1010(?:\.0)?\)", d["text"])]
    print(f"Check 2a: Track 1 Base Tokens: {len(track1_lines)}, Track 2 Base Tokens: {len(track2_lines)}")

    # Check track collision: intervals on the same track must not overlap
    for track_name, track_tokens in [("Track 1", track1_lines), ("Track 2", track2_lines)]:
        unique_intervals = sorted(list({(d["start"], d["end"]) for d in track_tokens}))
        for i in range(len(unique_intervals) - 1):
            cur_s, cur_e = unique_intervals[i]
            next_s, next_e = unique_intervals[i + 1]
            overlap = round(cur_e - next_s, 3)
            assert overlap <= 0.05, (
                f"Spatial collision on {track_name}: [{cur_s}->{cur_e}] vs [{next_s}->{next_e}] (overlap: {overlap:.2f}s)"
            )
    num_lead = len(mono_lyrics) if mono_lyrics else "all"
    print(f"Check 2b: Zero track collisions across {num_lead} lead lines: PASSED.")

    # 2c. Check backing vocal track (Top-Right Y=220)
    backing_base = [d for d in dialogues if d["layer"] == 0 and d["style"] == "KTV_Backing_Base"]
    backing_active = [d for d in dialogues if d["layer"] == 1 and d["style"] == "KTV_Backing_Active"]
    expected_backing = len(backing_lyrics)

    if expected_backing == 0:
        assert len(backing_base) == 0, f"Expected 0 backing base lines, got {len(backing_base)}"
        assert len(backing_active) == 0, f"Expected 0 backing active lines, got {len(backing_active)}"
        print("Check 2c: Backing Vocals: 0 backing lines defined and 0 found: PASSED.")
    else:
        assert len(backing_base) > 0, "No KTV_Backing_Base dialogues found!"
        assert len(backing_active) > 0, "No KTV_Backing_Active dialogues found!"
        assert all("220" in d["text"] for d in backing_base), "Backing base tokens must be at baseline Y=220!"

        unique_backing_intervals = sorted(list({(d["start"], d["end"]) for d in backing_base}))
        for i in range(len(unique_backing_intervals) - 1):
            cur_s, cur_e = unique_backing_intervals[i]
            next_s, next_e = unique_backing_intervals[i + 1]
            overlap = round(cur_e - next_s, 3)
            assert overlap <= 0.05, (
                f"Spatial collision on Backing Track: [{cur_s}->{cur_e}] vs [{next_s}->{next_e}] (overlap: {overlap:.2f}s)"
            )
        assert len(unique_backing_intervals) == expected_backing, (
            f"Expected {expected_backing} backing intervals, found {len(unique_backing_intervals)}"
        )
        print(f"Check 2c: Backing Vocals (Top-Right Y=220): {expected_backing} distinct phrases verified, 0 collisions: PASSED.")

    # 3. Check intro metadata
    intro_lines = [d for d in dialogues if "KTV_Intro" in d["style"]]
    first_lyric_preshow = base_lines[0]["start"] if base_lines else 0.0
    if first_lyric_preshow > 2.0:
        assert len(intro_lines) == expected_intro_lines, (
            f"Expected {expected_intro_lines} intro lines, found {len(intro_lines)}"
        )
        intro_start = intro_lines[0]["start"]
        intro_end = intro_lines[0]["end"]
        assert intro_start == 1.00, f"Intro start must be 1.00s, got {intro_start}"
        assert intro_end == first_lyric_preshow, (
            f"Intro end ({intro_end}s) must match first lyric preshow ({first_lyric_preshow}s) for zero-gap handover"
        )
        print(f"Check 3: Intro Metadata Display Window: [00:01.00 -> {intro_end:.2f}s] ({len(intro_lines)} lines, zero-gap handover): PASSED.")
    else:
        assert len(intro_lines) == 0, f"Expected 0 intro lines when song starts immediately (<2.0s), found {len(intro_lines)}"
        print(f"Check 3: Song starts immediately (first lyric at {first_lyric_preshow:.2f}s), intro metadata safely omitted: PASSED.")

    # 4. Check countdown dots
    dot_lines = [d for d in dialogues if d["style"] == "KTV_Countdown"]
    aligned_json_path = project_dir / "02_lyrics" / "aligned_full.json"
    triggers = 0
    if aligned_json_path.is_file():
        try:
            with aligned_json_path.open("r", encoding="utf-8") as f:
                aligned_data = json.load(f)
            lead_lines = aligned_data.get("lead_lines") or [
                l for l in aligned_data.get("lines", []) if l.get("track_type", "lead") == "lead"
            ]
            total_lead = len(lead_lines)
            for i, l in enumerate(lead_lines):
                tokens = [t for t in l.get("tokens", []) if not t.get("is_punct", False)]
                t_s = round(l.get("line_onset", tokens[0]["abs_start"] if tokens else 0.0), 2)
                t_e = round(l.get("line_release", tokens[-1]["abs_end"] if tokens else 0.0), 2)
                if i == 0:
                    is_after = (t_s >= 3.0)
                else:
                    prev_tokens = [t for t in lead_lines[i - 1].get("tokens", []) if not t.get("is_punct", False)]
                    prev_e = round(lead_lines[i - 1].get("line_release", prev_tokens[-1]["abs_end"] if prev_tokens else 0.0), 2)
                    is_after = (t_s - prev_e >= 10.0)

                if i + 1 < total_lead:
                    next_tokens = [t for t in lead_lines[i + 1].get("tokens", []) if not t.get("is_punct", False)]
                    next_s = round(lead_lines[i + 1].get("line_onset", next_tokens[0]["abs_start"] if next_tokens else 0.0), 2)
                    is_before = (next_s - t_e >= 10.0)
                else:
                    is_before = True

                # Major section start only: after interlude and NOT before interlude (has contiguous following lines)
                if is_after and not is_before:
                    triggers += 1
        except Exception as err:
            print(f"[Warning] Failed to calculate countdown triggers from {aligned_json_path}: {err}")
    elif mono_lyrics:
        total_mono = len(mono_lyrics)
        for i, (t_lrc, _, _) in enumerate(mono_lyrics):
            if i == 0:
                is_after = (t_lrc >= 3.0)
            else:
                prev_lrc = mono_lyrics[i - 1][0]
                is_after = (t_lrc - (prev_lrc + 4.0) >= 10.0)

            if i + 1 < total_mono:
                next_lrc = mono_lyrics[i + 1][0]
                is_before = (next_lrc - (t_lrc + 4.0) >= 10.0)
            else:
                is_before = True

            if is_after and not is_before:
                triggers += 1

    if disable_countdown:
        expected_dot_lines = 0
        assert len(dot_lines) == 0, (
            f"Expected 0 countdown dialogue lines since disable_countdown is True, found {len(dot_lines)}"
        )
        print("Check 4: Countdown dots disabled via config (0 events): PASSED.")
    else:
        expected_dot_lines = triggers * 4
        assert len(dot_lines) == expected_dot_lines, (
            f"Expected {expected_dot_lines} countdown dialogue lines ({triggers} triggers * 4), found {len(dot_lines)}"
        )
        print(f"Check 4: Countdown dots strictly on {triggers} major sections ({expected_dot_lines} events): PASSED.")

    print("\nALL ASS INTEGRITY CHECKS PASSED PERFECTLY!")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate ASS subtitle integrity.")
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Path to song project directory or timing.ass file.",
    )
    parser.add_argument(
        "--ass",
        default=None,
        help="Path to timing.ass file.",
    )
    parser.add_argument(
        "--project",
        default=None,
        help="Path to song project directory.",
    )
    args = parser.parse_args()
    target_arg = args.target or args.ass or args.project
    if not target_arg:
        parser.error("Target project directory or timing.ass file is required.")

    target_path = Path(target_arg).resolve()
    if target_path.is_dir():
        ass_path = target_path / "02_lyrics" / "timing.ass"
    else:
        ass_path = target_path

    verify_ass(ass_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
