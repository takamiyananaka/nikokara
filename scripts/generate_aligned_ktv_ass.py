#!/usr/bin/env python3
"""Generate master NicoKara / 纯K 124px/62px ASS subtitles with decoupled acoustic timing.

Pipeline:
1. Loads acoustic forced alignment data from aligned_full.json.
2. Applies decoupled absolute timing (zero cumulative delay propagation).
3. Applies perceptual lookahead offset (-30ms) for crisp auditory-visual synchronization.
4. Generates dual-line alternating layout (Track 1: Y=760, Track 2: Y=1010) with BIZ UDGothic.
5. Manages pure floating intro typography and lead-in 3-dot countdowns.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import ImageFont

from scripts.env_utils import get_font_path

OPENING_BRACKETS = {"(", "（", "『", "「", "【", "［", "["}
CLOSING_BRACKETS = {")", "）", "』", "」", "】", "］", "]"}
TRAILING_PUNCT = CLOSING_BRACKETS | {",", "、", "，", "。", "！", "？", "!", "?", "♪", "ｗ", "…", "―", "—"}
PUNCT_CHARS = OPENING_BRACKETS | CLOSING_BRACKETS | {",", "、", "，", " ", "\t", "\r", "\n", "\u3000", "。", "！", "？", "!", "?", "…", "―", "—", ";", ":", "-", "~", "～", "♪", "ｗ"}


def load_lyrics_db(project_dir: Path) -> tuple[list, list, dict]:
    """Dynamically load structured lyrics database from song project workspace.

    Args:
        project_dir: Path to the song project workspace directory.

    Returns:
        A tuple of (MONO_LYRICS, BACKING_LYRICS, LINE_PATCHES).

    Raises:
        FileNotFoundError: If mono_lyrics_db.py does not exist in the project.
        ImportError: If the module specification or loader cannot be created.
    """
    db_path = project_dir / "02_lyrics" / "mono_lyrics_db.py"
    if not db_path.is_file():
        raise FileNotFoundError(f"Song lyrics database not found at '{db_path}'.")

    spec = importlib.util.spec_from_file_location("mono_lyrics_db", db_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to create module spec for '{db_path}'.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    mono_lyrics = getattr(module, "MONO_LYRICS", [])
    backing_lyrics = getattr(module, "BACKING_LYRICS", [])
    line_patches = getattr(module, "LINE_PATCHES", {})

    return mono_lyrics, backing_lyrics, line_patches


@dataclass(frozen=True)
class AlignedToken:
    """Represents a single typography token with ruby and wipe timing."""
    text: str
    ruby: str | None
    width: float
    delay_cs: int  # delay in centiseconds from line singing start
    dur_cs: int    # wipe duration in centiseconds (\kf)
    mora_timings: list[dict[str, Any]] | None = None


@dataclass(frozen=True)
class AlignedLine:
    """Represents an aligned subtitle line on Track 1 (top-left) or Track 2 (bottom-right)."""
    index: int
    raw_text: str
    track: int  # 1 for Upper-Left, 2 for Lower-Right
    t_preshow: float
    t_sing_start: float
    t_sing_end: float
    t_retire: float
    tokens: list[AlignedToken]
    has_countdown: bool
    is_after_interlude: bool
    is_before_interlude: bool


@dataclass(frozen=True)
class BackingLine:
    """Represents an aligned backing vocal line at top-right (Y=220, Ruby Y=152)."""
    index: int
    parent_line_index: int
    raw_text: str
    t_preshow: float
    t_sing_start: float
    t_sing_end: float
    t_retire: float
    tokens: list[AlignedToken]


def format_ass_time(seconds: float) -> str:
    """Format seconds into ASS timestamp H:MM:SS.cs."""
    seconds = max(0.0, seconds)
    total_cs = int(round(seconds * 100))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def resolve_style_config(
    project_dir: Path,
    mono_lyrics: list | None = None,
) -> dict[str, Any]:
    """Resolve typography and color style configuration with auto-fit safeguards.

    Reads configuration from song_meta.json ('style' dict or top-level keys).
    If font_size_main is not explicitly set, or if any lead lyric line exceeds
    the screen-safe threshold (1740px), automatically computes an optimal font size
    so that maximum line width <= 1700px.

    Args:
        project_dir: Path to the song project workspace directory.
        mono_lyrics: Optional pre-loaded lead lyrics list.

    Returns:
        Dict with resolved font sizes, colors, outlines, shadows, and coordinates.
    """
    meta: dict[str, Any] = {}
    meta_file = project_dir / "song_meta.json"
    if meta_file.is_file():
        try:
            with meta_file.open("r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception as err:
            print(f"[Warning] Failed to read {meta_file}: {err}")

    style_cfg = meta.get("style", {})
    if not isinstance(style_cfg, dict):
        style_cfg = {}

    font_size_cfg = style_cfg.get("font_size_main") or meta.get("font_size_main")
    active_color = str(style_cfg.get("active_color") or meta.get("active_color") or "&H000099FF&").strip()
    font_name = str(style_cfg.get("font_name") or meta.get("font_name") or "BIZ UDGothic").strip()
    disable_countdown = bool(style_cfg.get("disable_countdown") or meta.get("disable_countdown") or False)

    font_path = get_font_path()

    if font_size_cfg is not None:
        font_size_main = int(font_size_cfg)
        explicit = True
    else:
        font_size_main = 124
        explicit = False

    if mono_lyrics is None:
        try:
            mono_lyrics, _, _ = load_lyrics_db(project_dir)
        except Exception:
            mono_lyrics = []

    # Auto-Fit Safeguard:
    # The base font size always stays at the configured value so that short
    # lines keep their full display size. Lines that exceed the screen-safe
    # width are shrunk individually downstream (resolve_line_font_size), which
    # avoids penalizing the whole song for a handful of long phrases.
    max_line_width = 1740.0
    if mono_lyrics:
        test_font = ImageFont.truetype(font_path, font_size_main)
        max_w = max((test_font.getlength(raw_text) for _, raw_text, _ in mono_lyrics), default=0.0)
        if max_w > max_line_width:
            est_size = max(40, int(font_size_main * max_line_width / max_w) // 2 * 2)
            print(
                f"[Style] font_size_main: {font_size_main}px (max line width: {max_w:.1f}px > "
                f"{max_line_width:.0f}px; per-line auto-fit will shrink the longest line to ~{est_size}px)."
            )
        else:
            print(f"[Style] font_size_main: {font_size_main}px (max line width: {max_w:.1f}px <= {max_line_width:.0f}px safe zone).")

    s_ruby = max(24, int(round(font_size_main * 0.50)))
    outline_main = round(6.8 * (font_size_main / 124.0), 1)
    shadow_main = round(3.2 * (font_size_main / 124.0), 1)
    outline_ruby = round(3.8 * (s_ruby / 62.0), 1)
    shadow_ruby = round(2.0 * (s_ruby / 62.0), 1)

    y_main_l1 = 760
    y_main_l2 = 1010
    if font_size_main == 124:
        y_ruby_l1 = 632
        y_dots_l1 = 490
        y_ruby_l2 = 882
        y_dots_l2 = 740
    else:
        delta_ruby = int(round(font_size_main * 0.95 + 6))
        y_ruby_l1 = y_main_l1 - delta_ruby
        y_dots_l1 = y_ruby_l1 - 130
        y_ruby_l2 = y_main_l2 - delta_ruby
        y_dots_l2 = y_ruby_l2 - 130

    # Intro Tier 2 accent tag: extract hex without &H00 and ending &
    clean_hex = active_color.replace("&H", "").replace("&h", "").strip("&")
    if clean_hex.startswith("00") and len(clean_hex) == 8:
        clean_hex = clean_hex[2:]
    intro_accent_color = f"&H{clean_hex}&"

    return {
        "font_name": font_name,
        "disable_countdown": disable_countdown,
        "font_size_main": font_size_main,
        "s_ruby": s_ruby,
        "active_color": active_color,
        "intro_accent_color": intro_accent_color,
        "outline_main": outline_main,
        "shadow_main": shadow_main,
        "outline_ruby": outline_ruby,
        "shadow_ruby": shadow_ruby,
        "y_main_l1": y_main_l1,
        "y_ruby_l1": y_ruby_l1,
        "y_dots_l1": y_dots_l1,
        "y_main_l2": y_main_l2,
        "y_ruby_l2": y_ruby_l2,
        "y_dots_l2": y_dots_l2,
        "max_line_width": max_line_width,
    }


def load_and_build_aligned_lines(
    project_dir: Path,
    style_cfg: dict[str, Any] | None = None,
) -> tuple[list[AlignedLine], list[BackingLine]]:
    """Load acoustic alignment data and build decoupled aligned line layout for lead and backing vocals."""
    json_path = project_dir / "02_lyrics" / "aligned_full.json"
    if not json_path.is_file():
        raise FileNotFoundError(f"Acoustic alignment data not found: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        wh_raw = json.load(f)

    if isinstance(wh_raw, dict):
        lead_data = wh_raw.get("lead_lines", [])
        backing_data = wh_raw.get("backing_lines", [])
        if not lead_data and "lines" in wh_raw:
            lead_data = [l for l in wh_raw["lines"] if l.get("track_type", "lead") == "lead"]
            backing_data = [l for l in wh_raw["lines"] if l.get("track_type") == "backing"]
    else:
        lead_data = [l for l in wh_raw if l.get("track_type", "lead") == "lead"]
        backing_data = [l for l in wh_raw if l.get("track_type") == "backing"]

    mono_lyrics, backing_lyrics, _ = load_lyrics_db(project_dir)

    if style_cfg is None:
        style_cfg = resolve_style_config(project_dir, mono_lyrics)

    disable_countdown = bool(style_cfg.get("disable_countdown", False))

    font_path = get_font_path()
    font_main = ImageFont.truetype(font_path, style_cfg["font_size_main"])
    font_backing = ImageFont.truetype(font_path, 64)

    # Perceptual lookahead offset: -30ms visual lead so wipe start matches ear onset
    LEAD_OFFSET = 0.00

    raw_lines: list[dict] = []
    total = len(mono_lyrics)

    for idx, (t_lrc, raw_text, db_tokens) in enumerate(mono_lyrics):
        line_data = lead_data[idx] if idx < len(lead_data) else {}
        stored_tokens = line_data.get("tokens", [])

        # Step 1: Resolve token acoustic timestamps
        if stored_tokens:
            token_timings = stored_tokens
        else:
            # Fallback reconstruction from words
            wh_words = line_data.get("words", [])
            wh_chars: list[dict] = []
            for w in wh_words:
                w_text = w["word"]
                w_start = w["abs_start"]
                w_dur = max(0.01, w.get("duration", w["abs_end"] - w_start))
                n_chars = len(w_text)
                for i_c, c in enumerate(w_text):
                    wh_chars.append({
                        "char": c,
                        "start": w_start + (i_c / n_chars) * w_dur,
                        "end": w_start + ((i_c + 1) / n_chars) * w_dur,
                    })

            token_timings = []
            c_cur = 0
            for tok_item in db_tokens:
                tok_text = tok_item[0]
                tok_ruby = tok_item[1]
                is_punct = (
                    tok_text in PUNCT_CHARS
                    or tok_text.strip() == ""
                    or tok_text.strip() in OPENING_BRACKETS
                    or tok_text.strip() in TRAILING_PUNCT
                )
                n_tc = len(tok_text.strip())
                matched = wh_chars[c_cur : c_cur + n_tc]
                c_cur += n_tc
                if matched:
                    t_s, t_e = matched[0]["start"], matched[-1]["end"]
                else:
                    t_s, t_e = t_lrc, t_lrc + 0.3
                token_timings.append({
                    "text": tok_text,
                    "ruby": tok_ruby,
                    "is_punct": is_punct,
                    "abs_start": t_s,
                    "abs_end": t_e,
                })

        # Step 2: Establish line-level acoustic singing bounds with lead offset
        singing_toks = [t for t in token_timings if not t.get("is_punct", False)]
        if singing_toks:
            line_onset = singing_toks[0]["abs_start"]
            line_release = singing_toks[-1]["abs_end"]
        else:
            line_onset = t_lrc
            line_release = t_lrc + 2.0

        t_sing_start = max(0.0, round(line_onset - LEAD_OFFSET, 2))
        t_sing_end = max(t_sing_start + 0.10, round(line_release - LEAD_OFFSET, 2))

        # Step 3: Build decoupled AlignedTokens with punctuation accompanying wipe
        n_toks = len(token_timings)
        temp_tokens: list[dict] = []
        for tok in token_timings:
            tok_text = tok["text"]
            tok_ruby = tok.get("ruby")
            is_punct = (
                tok.get("is_punct", False)
                or tok_text in PUNCT_CHARS
                or tok_text.strip() == ""
                or tok_text.strip() in OPENING_BRACKETS
                or tok_text.strip() in TRAILING_PUNCT
            )
            w = font_main.getlength(tok_text)

            if is_punct:
                temp_tokens.append({
                    "text": tok_text,
                    "ruby": tok_ruby,
                    "width": w,
                    "is_punct": True,
                    "delay_cs": 0,
                    "dur_cs": 0,
                })
            else:
                tok_s = max(0.0, tok["abs_start"] - LEAD_OFFSET)
                tok_e = max(tok_s + 0.05, tok["abs_end"] - LEAD_OFFSET)
                delay_cs = max(0, int(round((tok_s - t_sing_start) * 100)))
                dur_cs = max(5, int(round((tok_e - tok_s) * 100)))
                temp_tokens.append({
                    "text": tok_text,
                    "ruby": tok_ruby,
                    "width": w,
                    "is_punct": False,
                    "delay_cs": delay_cs,
                    "dur_cs": dur_cs,
                    "mora_timings": tok.get("mora_timings"),
                })

        mapped_tokens: list[AlignedToken] = []
        for k in range(n_toks):
            t_item = temp_tokens[k]
            tok_text = t_item["text"]
            tok_ruby = t_item["ruby"]
            w = t_item["width"]

            if not t_item["is_punct"]:
                mapped_tokens.append(AlignedToken(
                    text=tok_text,
                    ruby=tok_ruby,
                    width=w,
                    delay_cs=t_item["delay_cs"],
                    dur_cs=t_item["dur_cs"],
                    mora_timings=t_item.get("mora_timings"),
                ))
            else:
                clean_punct = tok_text.strip()
                if clean_punct in OPENING_BRACKETS:
                    # Inherit following token's delay with 4cs wipe
                    following_delay = 0
                    for fwd in range(k + 1, n_toks):
                        if not temp_tokens[fwd]["is_punct"]:
                            following_delay = temp_tokens[fwd]["delay_cs"]
                            break
                    mapped_tokens.append(AlignedToken(
                        text=tok_text,
                        ruby=tok_ruby,
                        width=w,
                        delay_cs=following_delay,
                        dur_cs=4,
                    ))
                elif clean_punct in TRAILING_PUNCT:
                    # Inherit preceding token's end with 4cs wipe
                    preceding_end = 0
                    for bwd in range(k - 1, -1, -1):
                        if not temp_tokens[bwd]["is_punct"]:
                            preceding_end = temp_tokens[bwd]["delay_cs"] + temp_tokens[bwd]["dur_cs"]
                            break
                    mapped_tokens.append(AlignedToken(
                        text=tok_text,
                        ruby=tok_ruby,
                        width=w,
                        delay_cs=preceding_end,
                        dur_cs=4,
                    ))
                    # Ensure line singing duration covers closing/trailing punctuation wipe
                    t_sing_end = max(t_sing_end, round(t_sing_start + (preceding_end + 4) / 100.0, 2))
                else:
                    # Unvoiced orthographic characters (e.g. numeric "1" in
                    # "1人" sharing "ひとり" with the kanji) and unclassified
                    # punctuation marks must accompany the wipe of the
                    # following singing token with a 4cs transition, exactly
                    # matching the opening-bracket standard (anti-dead-white
                    # and anti-skipped-glyph redlines).
                    following_delay = 0
                    for fwd in range(k + 1, n_toks):
                        if not temp_tokens[fwd]["is_punct"]:
                            following_delay = temp_tokens[fwd]["delay_cs"]
                            break
                    mapped_tokens.append(AlignedToken(
                        text=tok_text,
                        ruby=tok_ruby,
                        width=w,
                        delay_cs=following_delay,
                        dur_cs=4,
                    ))

        raw_lines.append({
            "index": idx + 1,
            "raw_text": raw_text,
            "track": 1 if idx % 2 == 0 else 2,
            "t_sing_start": t_sing_start,
            "t_sing_end": t_sing_end,
            "tokens": mapped_tokens,
        })

    # Step 4: Interlude detection, preshow, and instant retirement
    INTERLUDE_GAP = 10.0
    aligned_lines: list[AlignedLine] = []

    for i in range(total):
        cur = raw_lines[i]
        t_sing_s = cur["t_sing_start"]
        t_sing_e = cur["t_sing_end"]
        track = cur["track"]

        # Interlude before
        if i == 0:
            is_after_interlude = (t_sing_s >= 3.0)
        else:
            prev_sing_e = raw_lines[i - 1]["t_sing_end"]
            gap_before = t_sing_s - prev_sing_e
            is_after_interlude = (gap_before >= INTERLUDE_GAP)

        # Interlude after
        if i + 1 < total:
            next_sing_s = raw_lines[i + 1]["t_sing_start"]
            gap_after = next_sing_s - t_sing_e
            is_before_interlude = (gap_after >= INTERLUDE_GAP)
        else:
            is_before_interlude = True

        # Section-Aware Countdown & Preshow timing:
        # A 3-dot countdown (● ● ●) MUST ONLY trigger at the beginning of a true MAJOR LYRIC SECTION
        # (contiguous lines where gap_before >= 10s and gap_after < 10s, or i == 0 and not is_before_interlude).
        # Isolated / scattered interlude lines (gap_before >= 10s and gap_after >= 10s) gently preshow without countdown.
        is_isolated = is_after_interlude and is_before_interlude
        if is_after_interlude and not is_before_interlude:
            has_countdown = not disable_countdown
            t_preshow = max(0.0, round(t_sing_s - 3.0, 2))
        elif is_isolated:
            has_countdown = False
            t_preshow = max(0.0, round(t_sing_s - 1.5, 2))
        else:
            has_countdown = False
            if i == 0:
                t_preshow = 0.0
            else:
                prev_line = aligned_lines[i - 1]
                if prev_line.has_countdown or (prev_line.is_after_interlude and not prev_line.is_before_interlude):
                    t_preshow = prev_line.t_preshow
                else:
                    t_preshow = raw_lines[i - 1]["t_sing_start"]

        # Retire timing: reflects extended line release to prevent premature retirement
        if is_before_interlude:
            t_retire = round(t_sing_e + 0.6, 2)
        else:
            t_retire = max(round(t_sing_e + 0.05, 2), raw_lines[i + 1]["t_sing_start"])
            if i + 2 < total:
                t_retire = min(t_retire, raw_lines[i + 1]["t_sing_start"])

        aligned_lines.append(AlignedLine(
            index=cur["index"],
            raw_text=cur["raw_text"],
            track=track,
            t_preshow=round(t_preshow, 2),
            t_sing_start=round(t_sing_s, 2),
            t_sing_end=round(t_sing_e, 2),
            t_retire=round(t_retire, 2),
            tokens=cur["tokens"],
            has_countdown=has_countdown,
            is_after_interlude=is_after_interlude,
            is_before_interlude=is_before_interlude,
        ))

    # Step 5: Build backing vocal lines (Top-Right, 64px, independent lifecycle)
    backing_lines: list[BackingLine] = []
    for b_idx, (parent_line_idx, t_lrc, raw_text, db_tokens) in enumerate(backing_lyrics):
        b_data = backing_data[b_idx] if b_idx < len(backing_data) else {}
        stored_tokens = b_data.get("tokens", [])

        if stored_tokens:
            token_timings = stored_tokens
        else:
            token_timings = [
                {
                    "text": tok_item[0],
                    "ruby": tok_item[1],
                    "is_punct": (
                        tok_item[0] in PUNCT_CHARS
                        or tok_item[0].strip() == ""
                        or tok_item[0].strip() in OPENING_BRACKETS
                        or tok_item[0].strip() in TRAILING_PUNCT
                    ),
                    "abs_start": t_lrc,
                    "abs_end": t_lrc + 0.3,
                }
                for tok_item in db_tokens
            ]

        singing_toks = [t for t in token_timings if not t.get("is_punct", False)]
        if singing_toks:
            line_onset = singing_toks[0]["abs_start"]
            line_release = singing_toks[-1]["abs_end"]
        else:
            line_onset = t_lrc
            line_release = t_lrc + 2.0

        t_sing_start = max(0.0, round(line_onset - LEAD_OFFSET, 2))
        t_sing_end = max(t_sing_start + 0.10, round(line_release - LEAD_OFFSET, 2))

        temp_tokens = []
        for tok in token_timings:
            tok_text = tok["text"]
            tok_ruby = tok.get("ruby")
            is_punct = (
                tok.get("is_punct", False)
                or tok_text in PUNCT_CHARS
                or tok_text.strip() == ""
                or tok_text.strip() in OPENING_BRACKETS
                or tok_text.strip() in TRAILING_PUNCT
            )
            w = font_backing.getlength(tok_text)

            if is_punct:
                temp_tokens.append({
                    "text": tok_text,
                    "ruby": tok_ruby,
                    "width": w,
                    "is_punct": True,
                    "delay_cs": 0,
                    "dur_cs": 0,
                })
            else:
                tok_s = max(0.0, tok["abs_start"] - LEAD_OFFSET)
                tok_e = max(tok_s + 0.05, tok["abs_end"] - LEAD_OFFSET)
                delay_cs = max(0, int(round((tok_s - t_sing_start) * 100)))
                dur_cs = max(5, int(round((tok_e - tok_s) * 100)))
                temp_tokens.append({
                    "text": tok_text,
                    "ruby": tok_ruby,
                    "width": w,
                    "is_punct": False,
                    "delay_cs": delay_cs,
                    "dur_cs": dur_cs,
                    "mora_timings": tok.get("mora_timings"),
                })

        n_toks = len(temp_tokens)
        mapped_tokens = []
        for k in range(n_toks):
            t_item = temp_tokens[k]
            tok_text = t_item["text"]
            tok_ruby = t_item["ruby"]
            w = t_item["width"]

            if not t_item["is_punct"]:
                mapped_tokens.append(AlignedToken(
                    text=tok_text,
                    ruby=tok_ruby,
                    width=w,
                    delay_cs=t_item["delay_cs"],
                    dur_cs=t_item["dur_cs"],
                    mora_timings=t_item.get("mora_timings"),
                ))
            else:
                clean_punct = tok_text.strip()
                if clean_punct in OPENING_BRACKETS:
                    following_delay = 0
                    for fwd in range(k + 1, n_toks):
                        if not temp_tokens[fwd]["is_punct"]:
                            following_delay = temp_tokens[fwd]["delay_cs"]
                            break
                    mapped_tokens.append(AlignedToken(
                        text=tok_text,
                        ruby=tok_ruby,
                        width=w,
                        delay_cs=following_delay,
                        dur_cs=4,
                    ))
                elif clean_punct in TRAILING_PUNCT:
                    preceding_end = 0
                    for bwd in range(k - 1, -1, -1):
                        if not temp_tokens[bwd]["is_punct"]:
                            preceding_end = temp_tokens[bwd]["delay_cs"] + temp_tokens[bwd]["dur_cs"]
                            break
                    mapped_tokens.append(AlignedToken(
                        text=tok_text,
                        ruby=tok_ruby,
                        width=w,
                        delay_cs=preceding_end,
                        dur_cs=4,
                    ))
                    t_sing_end = max(t_sing_end, round(t_sing_start + (preceding_end + 4) / 100.0, 2))
                else:
                    mapped_tokens.append(AlignedToken(
                        text=tok_text,
                        ruby=tok_ruby,
                        width=w,
                        delay_cs=0,
                        dur_cs=0,
                    ))

        # Lifecycle: fade-in at t_sing_start - 0.80s, fade-out at t_sing_end + 0.50s
        t_preshow = max(0.0, round(t_sing_start - 0.80, 2))
        t_retire = round(t_sing_end + 0.50, 2)

        backing_lines.append(BackingLine(
            index=b_idx + 1,
            parent_line_index=parent_line_idx,
            raw_text=raw_text,
            t_preshow=t_preshow,
            t_sing_start=t_sing_start,
            t_sing_end=t_sing_end,
            t_retire=t_retire,
            tokens=mapped_tokens,
        ))

    # Anti-collision pass for adjacent backing lines sharing upper-right track
    for i in range(len(backing_lines) - 1):
        cur_b = backing_lines[i]
        next_b = backing_lines[i + 1]
        if cur_b.t_retire > next_b.t_preshow - 0.05:
            avail = next_b.t_sing_start - cur_b.t_sing_end
            if avail >= 0.10:
                mid_t = round((cur_b.t_sing_end + next_b.t_sing_start) / 2.0, 2)
                new_cur_retire = min(cur_b.t_retire, round(mid_t - 0.02, 2))
                new_next_preshow = max(next_b.t_preshow, round(mid_t + 0.02, 2))
            else:
                new_cur_retire = round(cur_b.t_sing_end + 0.02, 2)
                new_next_preshow = round(new_cur_retire + 0.03, 2)
            backing_lines[i] = BackingLine(
                index=cur_b.index,
                parent_line_index=cur_b.parent_line_index,
                raw_text=cur_b.raw_text,
                t_preshow=cur_b.t_preshow,
                t_sing_start=cur_b.t_sing_start,
                t_sing_end=cur_b.t_sing_end,
                t_retire=new_cur_retire,
                tokens=cur_b.tokens,
            )
            backing_lines[i + 1] = BackingLine(
                index=next_b.index,
                parent_line_index=next_b.parent_line_index,
                raw_text=next_b.raw_text,
                t_preshow=new_next_preshow,
                t_sing_start=next_b.t_sing_start,
                t_sing_end=next_b.t_sing_end,
                t_retire=next_b.t_retire,
                tokens=next_b.tokens,
            )

    return aligned_lines, backing_lines


@dataclass(frozen=True)
class JLReqTokenLayout:
    """Resolved layout parameters for a token under JLReq typography rules."""
    token: AlignedToken
    x_pos: float
    effective_width: float
    mid_x: float | None
    scale: int  # 100 if unscaled, 70..99 if condensed


def resolve_line_font_size(raw_width: float, base_size: int, max_width: float) -> int:
    """Pick the largest even font size keeping a lyric line inside the safe width.

    Short lines keep the base size so the whole song is not penalized by a
    handful of unusually long phrases; only lines that actually overflow are
    shrunk, down to a hard floor of 40px.

    Args:
        raw_width: Natural rendered width of the line at ``base_size``.
        base_size: Base (maximum) font size in pixels.
        max_width: Maximum allowed rendered line width in pixels.

    Returns:
        Even font size in pixels, never larger than ``base_size``.
    """
    if raw_width <= 0 or base_size <= 0:
        return base_size
    if raw_width <= max_width:
        return base_size
    fitted = int(base_size * max_width / raw_width)
    fitted = max(40, (fitted // 2) * 2)
    return min(fitted, base_size)


def compute_line_jlreq_layout(
    tokens: list[AlignedToken],
    track: int,
    is_backing: bool = False,
    ruby_size: int = 62,
) -> list[JLReqTokenLayout]:
    """Compute W3C JLReq ruby positioning, overhang, condensation, and parent expansion.

    Args:
        tokens: Tokens composing the lyric line.
        track: 1 for Upper-Left (x=80), 2 for Lower-Right (right-aligned x=1840), 0 for Backing.
        is_backing: Whether the line is a backing vocal track.
        ruby_size: Font size of ruby furigana (default 62 for lead, 32 for backing).

    Returns:
        List of JLReqTokenLayout with resolved positions and scales.
    """
    ruby_char_width = 32.0 if is_backing else float(ruby_size)
    # Overhang quota adheres strictly to AGENTS.md (max 0.5 ruby char width: 31px lead, 16px backing)
    o_max = 16.0 if is_backing else round(ruby_size * 0.5, 1)
    n = len(tokens)

    token_params: list[dict[str, Any]] = []
    for k in range(n):
        tok = tokens[k]
        w_k = tok.width
        tok_ruby = tok.ruby

        if not tok_ruby:
            token_params.append({
                "token": tok,
                "effective_width": w_k,
                "scale": 100,
                "rel_mid_x": None,
            })
            continue

        w_r = len(tok_ruby) * ruby_char_width
        if w_r <= w_k:
            token_params.append({
                "token": tok,
                "effective_width": w_k,
                "scale": 100,
                "rel_mid_x": w_k / 2.0,
            })
            continue

        # Overhang checks on adjacent tokens (allow overhang on adjacent unannotated tokens/kana/punct)
        if k > 0 and not tokens[k - 1].ruby:
            o_left = min(o_max, tokens[k - 1].width * 0.5)
        else:
            o_left = 0.0

        if k < n - 1 and not tokens[k + 1].ruby:
            o_right = min(o_max, tokens[k + 1].width * 0.5)
        else:
            o_right = 0.0

        w_avail = w_k + o_left + o_right

        if w_r <= w_avail:
            scale = 100
            w_eff = w_r
            delta = 0.0
        else:
            scale = max(70, int(math.floor((w_avail / w_r) * 100.0)))
            w_eff = w_r * (scale / 100.0)
            if w_eff > w_avail:
                delta = w_eff - w_avail
            else:
                delta = 0.0

        w_k_eff = w_k + delta
        nom_mid = (w_k_eff + o_right - o_left) / 2.0
        min_mid = -o_left + w_eff / 2.0
        max_mid = w_k_eff + o_right - w_eff / 2.0
        rel_mid_x = max(min_mid, min(max_mid, nom_mid))

        token_params.append({
            "token": tok,
            "effective_width": w_k_eff,
            "scale": scale,
            "rel_mid_x": rel_mid_x,
        })

    # Determine line starting X coordinate
    total_w = sum(tp["effective_width"] for tp in token_params)
    if track == 1:
        x_start = 80.0
    else:
        # Track 2 (bottom-right) or Backing track (top-right)
        x_start = 1840.0 - total_w

    result: list[JLReqTokenLayout] = []
    x_cur = x_start
    for tp in token_params:
        rel_mid = tp["rel_mid_x"]
        mid_x = (x_cur + rel_mid) if rel_mid is not None else None
        result.append(JLReqTokenLayout(
            token=tp["token"],
            x_pos=x_cur,
            effective_width=tp["effective_width"],
            mid_x=mid_x,
            scale=tp["scale"],
        ))
        x_cur += tp["effective_width"]

    return result


def render_backing_line_dialogues(b_line: BackingLine) -> list[str]:
    """Render ASS Dialogue lines for an independent backing vocal phrase using JLReq typography."""
    lines: list[str] = []
    t_pre_b = format_ass_time(b_line.t_preshow)
    t_sing_b = format_ass_time(b_line.t_sing_start)
    t_ret_b = format_ass_time(b_line.t_retire)
    y_main_b = 220
    y_ruby_b = 152

    lines.append(
        f"; --- Backing Vocal {b_line.index:02d} (Parent Line {b_line.parent_line_index:02d}): '{b_line.raw_text}' "
        f"[{t_sing_b} -> {format_ass_time(b_line.t_sing_end)}] (Preshow: {t_pre_b}, Retire: {t_ret_b}) ---"
    )

    layout_tokens = compute_line_jlreq_layout(b_line.tokens, track=0, is_backing=True)
    for lt in layout_tokens:
        tok = lt.token
        x_cur_b = lt.x_pos
        mid_x_b = lt.mid_x
        scale_b = lt.scale
        tok_text = tok.text
        tok_ruby = tok.ruby
        kdur = tok.dur_cs
        kdelay = tok.delay_cs
        fscx_tag = f"\\fscx{scale_b}" if scale_b < 100 else ""

        # Layer 0: Base inactive text with 200ms fade-in and 200ms fade-out
        lines.append(
            f"Dialogue: 0,{t_pre_b},{t_ret_b},KTV_Backing_Base,,0,0,0,,{{\\fad(200,200)\\pos({x_cur_b:.1f},{y_main_b})}}{tok_text}"
        )
        if tok_ruby and mid_x_b is not None:
            lines.append(
                f"Dialogue: 0,{t_pre_b},{t_ret_b},KTV_Backing_Ruby_Base,,0,0,0,,{{\\fad(200,200)\\pos({mid_x_b:.1f},{y_ruby_b}){fscx_tag}}}{tok_ruby}"
            )

        # Layer 1: Active wiping with \kf
        if kdur > 0:
            delay_tag = f"{{\\k{kdelay}}}" if kdelay > 0 else ""
            wipe_tag = f"{{\\kf{kdur}}}"
            lines.append(
                f"Dialogue: 1,{t_sing_b},{t_ret_b},KTV_Backing_Active,,0,0,0,,{{\\fad(0,200)\\pos({x_cur_b:.1f},{y_main_b})}}{delay_tag}{wipe_tag}{tok_text}"
            )
            if tok_ruby and mid_x_b is not None:
                if tok.mora_timings and len(tok.mora_timings) > 1:
                    m_durs = [max(1, int(round(m["dur"] * 100))) for m in tok.mora_timings]
                    diff = kdur - sum(m_durs)
                    m_durs[-1] = max(1, m_durs[-1] + diff)
                    ruby_wipe_str = "".join(
                        f"{{\\kf{dur_cs}}}{m['kana']}" for dur_cs, m in zip(m_durs, tok.mora_timings)
                    )
                    lines.append(
                        f"Dialogue: 1,{t_sing_b},{t_ret_b},KTV_Backing_Ruby_Active,,0,0,0,,{{\\fad(0,200)\\pos({mid_x_b:.1f},{y_ruby_b}){fscx_tag}}}{delay_tag}{ruby_wipe_str}"
                    )
                else:
                    lines.append(
                        f"Dialogue: 1,{t_sing_b},{t_ret_b},KTV_Backing_Ruby_Active,,0,0,0,,{{\\fad(0,200)\\pos({mid_x_b:.1f},{y_ruby_b}){fscx_tag}}}{delay_tag}{wipe_tag}{tok_ruby}"
                    )

    return lines


def generate_full_ass(
    aligned_lines: list[AlignedLine],
    backing_lines: list[BackingLine] | Path | None = None,
    output_path: Path | None = None,
    project_dir: Path | None = None,
    style_cfg: dict[str, Any] | None = None,
) -> None:
    """Generate complete ASS file with dual-line alternating typography and decoupled keyframes."""
    if isinstance(backing_lines, (str, Path)) and output_path is None:
        output_path = Path(backing_lines)
        backing_lines = []
    elif backing_lines is None:
        backing_lines = []

    if output_path is None:
        raise ValueError("output_path must be specified.")

    if project_dir is None:
        project_dir = output_path.parent.parent

    # Load song metadata dynamically
    meta: dict[str, Any] = {}
    if project_dir.is_dir():
        meta_file = project_dir / "song_meta.json"
        if meta_file.is_file():
            try:
                with meta_file.open("r", encoding="utf-8") as f:
                    meta = json.load(f)
            except Exception as err:
                print(f"[Warning] Failed to read {meta_file}: {err}")

    if style_cfg is None:
        style_cfg = resolve_style_config(project_dir)

    title = str(meta.get("title") or project_dir.name or "Master KTV").strip()
    composer = str(meta.get("composer") or "").strip()
    vocal = str(meta.get("vocal") or "").strip()
    artist = str(meta.get("artist") or "").strip()
    source = str(meta.get("source") or "").strip()

    font_name = str(style_cfg.get("font_name") or meta.get("font_name") or "BIZ UDGothic").strip()
    s_main = style_cfg["font_size_main"]
    s_ruby = style_cfg["s_ruby"]
    active_color = style_cfg["active_color"]
    intro_accent_color = style_cfg["intro_accent_color"]
    outline_main = style_cfg["outline_main"]
    shadow_main = style_cfg["shadow_main"]
    outline_ruby = style_cfg["outline_ruby"]
    shadow_ruby = style_cfg["shadow_ruby"]

    # Vertical coordinates:
    y_main_l1 = style_cfg["y_main_l1"]
    y_ruby_l1 = style_cfg["y_ruby_l1"]
    y_dots_l1 = style_cfg["y_dots_l1"]

    y_main_l2 = style_cfg["y_main_l2"]
    y_ruby_l2 = style_cfg["y_ruby_l2"]
    y_dots_l2 = style_cfg["y_dots_l2"]

    ass_lines = [
        "[Script Info]",
        f"; NicoKara & 纯K Dual-Line Alternating Subtitle with {font_name} {s_main}px / {s_ruby}px Mono-Ruby",
        "; Acoustic Forced Alignment Generated with Decoupled Transient Corridor Engine",
        f"Title: {title} - Master KTV",
        "ScriptType: v4.00+",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "YCbCr Matrix: TV.709",
        "PlayResX: 1920",
        "PlayResY: 1080",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: KTV_Main_Base,{font_name},{s_main},&H00FFFFFF,&H00808080,&H00151515,&H80000000,-1,0,0,0,100,100,0,0,1,{outline_main},{shadow_main},1,0,0,0,1",
        f"Style: KTV_Main_Active,{font_name},{s_main},{active_color},&H00FFFFFF,&H00151515,&H80000000,-1,0,0,0,100,100,0,0,1,{outline_main},{shadow_main},1,0,0,0,1",
        f"Style: KTV_Ruby_Base,{font_name},{s_ruby},&H00FFFFFF,&H00808080,&H00151515,&H80000000,-1,0,0,0,100,100,0,0,1,{outline_ruby},{shadow_ruby},2,0,0,0,1",
        f"Style: KTV_Ruby_Active,{font_name},{s_ruby},{active_color},&H00FFFFFF,&H00151515,&H80000000,-1,0,0,0,100,100,0,0,1,{outline_ruby},{shadow_ruby},2,0,0,0,1",
        f"Style: KTV_Backing_Base,{font_name},64,&H00FFFFFF,&H00808080,&H00151515,&H80000000,-1,0,0,0,100,100,0,0,1,3.6,1.8,1,0,0,0,1",
        f"Style: KTV_Backing_Active,{font_name},64,&H00FF96D8,&H00FFFFFF,&H00151515,&H80000000,-1,0,0,0,100,100,0,0,1,3.6,1.8,1,0,0,0,1",
        f"Style: KTV_Backing_Ruby_Base,{font_name},32,&H00FFFFFF,&H00808080,&H00151515,&H80000000,-1,0,0,0,100,100,0,0,1,2.0,1.0,2,0,0,0,1",
        f"Style: KTV_Backing_Ruby_Active,{font_name},32,&H00FF96D8,&H00FFFFFF,&H00151515,&H80000000,-1,0,0,0,100,100,0,0,1,2.0,1.0,2,0,0,0,1",
        f"Style: KTV_Countdown,{font_name},48,&H00FFFFFF,&H00808080,&H00151515,&H80000000,-1,0,0,0,100,100,0,0,1,4.0,2.0,1,0,0,0,1",
        "; Intro Metadata Floating Typography (Containerless / Natural Background Blend)",
        "Style: KTV_Intro_Title,Microsoft YaHei,48,&H00FFFFFF,&H00000000,&H00080D15,&H60000000,-1,0,0,0,100,100,1.5,0,1,2.2,1.6,7,0,0,0,1",
        "Style: KTV_Intro_Credits,Microsoft YaHei,24,&H00F5F5F5,&H00000000,&H00080D15,&H60000000,0,0,0,0,100,100,0.8,0,1,1.8,1.2,7,0,0,0,1",
        "Style: KTV_Intro_Source,Microsoft YaHei,20,&H00D2C6B6,&H00000000,&H00080D15,&H60000000,0,0,0,0,100,100,0.6,0,1,1.6,1.0,7,0,0,0,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    first_preshow = aligned_lines[0].t_preshow if aligned_lines else 0.0
    intro_events: list[str] = []
    if first_preshow > 2.0:
        t_intro_end_str = format_ass_time(first_preshow)
        intro_events.append(
            f"; --- Top-Left Pure Floating Intro Typography (00:01.00 -> {t_intro_end_str}) ---"
        )
        intro_events.append(
            f"Dialogue: 0,0:00:01.00,{t_intro_end_str},KTV_Intro_Title,,0,0,0,,{{\\fad(500,800)\\pos(90,90)}}{title}"
        )

        # Tier 2: Credits / Artist
        if composer and vocal:
            tier2_text = f"Music : {{\\c{intro_accent_color}}}{composer}{{\\c&H00FFFFFF&}} · Vocal : {{\\c{intro_accent_color}}}{vocal}"
        elif artist:
            tier2_text = f"Artist : {{\\c{intro_accent_color}}}{artist}"
        else:
            tier2_text = title

        intro_events.append(
            f"Dialogue: 0,0:00:01.00,{t_intro_end_str},KTV_Intro_Credits,,0,0,0,,{{\\fad(500,800)\\pos(92,154)}}{tier2_text}"
        )

        # Tier 3: Source (if present)
        if source:
            intro_events.append(
                f"Dialogue: 0,0:00:01.00,{t_intro_end_str},KTV_Intro_Source,,0,0,0,,{{\\fad(500,800)\\pos(92,194)}}from 『{source}』"
            )

    intro_events.append("")
    ass_lines.extend(intro_events)

    # Map backing lines by parent_line_index
    backing_by_parent: dict[int, list[BackingLine]] = {}
    if isinstance(backing_lines, list):
        for bl in backing_lines:
            backing_by_parent.setdefault(bl.parent_line_index, []).append(bl)

    rendered_backing: set[int] = set()

    for line in aligned_lines:
        t_pre_str = format_ass_time(line.t_preshow)
        t_sing_str = format_ass_time(line.t_sing_start)
        t_ret_str = format_ass_time(line.t_retire)

        if line.track == 1:
            y_main = y_main_l1
            y_ruby = y_ruby_l1
            y_dots = y_dots_l1
        else:
            y_main = y_main_l2
            y_ruby = y_ruby_l2
            y_dots = y_dots_l2

        # Per-line auto-fit: long phrases shrink to stay inside the safe width,
        # short phrases keep the full base size for maximum readability.
        base_size = int(style_cfg["font_size_main"])
        base_size = max(1, base_size)
        raw_line_width = sum(tok.width for tok in line.tokens)
        line_size = resolve_line_font_size(
            raw_line_width, base_size, float(style_cfg.get("max_line_width", 1740.0))
        )
        ratio = line_size / base_size
        if ratio < 0.999:
            line_tokens = [dataclasses.replace(tok, width=tok.width * ratio) for tok in line.tokens]
            line_ruby_size = max(18, int(round(s_ruby * ratio)))
            y_ruby_line = y_main - int(round(line_size * 0.95 + 6))
            size_tag = f"\\fs{line_size}"
            ruby_fs_tag = f"\\fs{line_ruby_size}"
            bord_tag = f"\\bord{round(outline_main * ratio, 1)}"
            shad_tag = f"\\shad{round(shadow_main * ratio, 1)}"
            if outline_ruby * ratio >= 1.0:
                bord_ruby_tag = f"\\bord{round(outline_ruby * ratio, 1)}"
            else:
                bord_ruby_tag = "\\bord1"
            if shadow_ruby * ratio >= 0.5:
                shad_ruby_tag = f"\\shad{round(shadow_ruby * ratio, 1)}"
            else:
                shad_ruby_tag = ""
        else:
            line_tokens = line.tokens
            line_ruby_size = s_ruby
            y_ruby_line = y_ruby
            size_tag = ""
            ruby_fs_tag = ""
            bord_tag = ""
            shad_tag = ""
            bord_ruby_tag = ""
            shad_ruby_tag = ""

        layout_tokens = compute_line_jlreq_layout(
            line_tokens, track=line.track, is_backing=False, ruby_size=line_ruby_size
        )
        x_start = layout_tokens[0].x_pos if layout_tokens else 80.0

        ass_lines.append(
            f"; --- Line {line.index:02d} (Track {line.track}): '{line.raw_text}' "
            f"[{t_sing_str} -> {format_ass_time(line.t_sing_end)}] (Preshow: {t_pre_str}, Retire: {t_ret_str}) ---"
        )

        # 3-dot countdown for section starts
        if line.has_countdown:
            dot_x = int(x_start)
            dot_y = int(y_dots)
            t_dot_start = line.t_sing_start - 3.0
            t_d1 = line.t_sing_start - 2.0
            t_d2 = line.t_sing_start - 1.0
            t_d3 = line.t_sing_start - 0.2

            ass_lines.append(
                f"Dialogue: 2,{format_ass_time(t_dot_start)},{format_ass_time(t_d1)},KTV_Countdown,,0,0,0,,{{\\fad(150,0)\\an1\\pos({dot_x},{dot_y})\\c&H00505050&}}●  {{\\c&H00505050&}}●  {{\\c&H00505050&}}●"
            )
            ass_lines.append(
                f"Dialogue: 2,{format_ass_time(t_d1)},{format_ass_time(t_d2)},KTV_Countdown,,0,0,0,,{{\\an1\\pos({dot_x},{dot_y})\\c{active_color}}}●  {{\\c&H00505050&}}●  {{\\c&H00505050&}}●"
            )
            ass_lines.append(
                f"Dialogue: 2,{format_ass_time(t_d2)},{format_ass_time(t_d3)},KTV_Countdown,,0,0,0,,{{\\an1\\pos({dot_x},{dot_y})\\c{active_color}}}●  {{\\c{active_color}}}●  {{\\c&H00505050&}}●"
            )
            ass_lines.append(
                f"Dialogue: 2,{format_ass_time(t_d3)},{format_ass_time(line.t_sing_start)},KTV_Countdown,,0,0,0,,{{\\fad(0,100)\\an1\\pos({dot_x},{dot_y})\\c{active_color}}}●  {{\\c{active_color}}}●  {{\\c{active_color}}}●"
            )

        fad_in = 200 if line.is_after_interlude else 0
        fad_out = 150 if line.is_before_interlude else 0

        for lt in layout_tokens:
            tok = lt.token
            x_cur = lt.x_pos
            mid_x = lt.mid_x
            scale = lt.scale
            tok_text = tok.text
            tok_ruby = tok.ruby
            kdur = tok.dur_cs
            kdelay = tok.delay_cs

            fad_tag = f"\\fad({fad_in},{fad_out})" if (fad_in > 0 or fad_out > 0) else ""
            fscx_tag = f"\\fscx{scale}" if scale < 100 else ""

            # Layer 0: Base inactive text
            ass_lines.append(
                f"Dialogue: 0,{t_pre_str},{t_ret_str},KTV_Main_Base,,0,0,0,,{{{fad_tag}\\pos({x_cur:.1f},{y_main}){size_tag}{bord_tag}{shad_tag}}}{tok_text}"
            )
            if tok_ruby and mid_x is not None:
                ass_lines.append(
                    f"Dialogue: 0,{t_pre_str},{t_ret_str},KTV_Ruby_Base,,0,0,0,,{{{fad_tag}\\pos({mid_x:.1f},{y_ruby_line}){ruby_fs_tag}{bord_ruby_tag}{shad_ruby_tag}{fscx_tag}}}{tok_ruby}"
                )

            # Layer 1: Active wiping (only for singing tokens)
            if kdur > 0:
                delay_tag = f"{{\\k{kdelay}}}" if kdelay > 0 else ""
                wipe_tag = f"{{\\kf{kdur}}}"
                act_fad = f"\\fad(0,{fad_out})" if fad_out > 0 else ""
                ass_lines.append(
                    f"Dialogue: 1,{t_sing_str},{t_ret_str},KTV_Main_Active,,0,0,0,,{{{act_fad}\\pos({x_cur:.1f},{y_main}){size_tag}{bord_tag}{shad_tag}}}{delay_tag}{wipe_tag}{tok_text}"
                )
                if tok_ruby and mid_x is not None:
                    if tok.mora_timings and len(tok.mora_timings) > 1:
                        m_durs = [max(1, int(round(m["dur"] * 100))) for m in tok.mora_timings]
                        diff = kdur - sum(m_durs)
                        m_durs[-1] = max(1, m_durs[-1] + diff)
                        ruby_wipe_str = "".join(
                            f"{{\\kf{dur_cs}}}{m['kana']}" for dur_cs, m in zip(m_durs, tok.mora_timings)
                        )
                        ass_lines.append(
                            f"Dialogue: 1,{t_sing_str},{t_ret_str},KTV_Ruby_Active,,0,0,0,,{{{act_fad}\\pos({mid_x:.1f},{y_ruby_line}){ruby_fs_tag}{bord_ruby_tag}{shad_ruby_tag}{fscx_tag}}}{delay_tag}{ruby_wipe_str}"
                        )
                    else:
                        ass_lines.append(
                            f"Dialogue: 1,{t_sing_str},{t_ret_str},KTV_Ruby_Active,,0,0,0,,{{{act_fad}\\pos({mid_x:.1f},{y_ruby_line}){ruby_fs_tag}{bord_ruby_tag}{shad_ruby_tag}{fscx_tag}}}{delay_tag}{wipe_tag}{tok_ruby}"
                        )

        # Accompanying backing vocals (Top-Right, Y=220, Ruby Y=152)
        if line.index in backing_by_parent:
            for b_line in backing_by_parent[line.index]:
                rendered_backing.add(b_line.index)
                ass_lines.extend(render_backing_line_dialogues(b_line))

    # Render any unrendered backing lines if any
    if isinstance(backing_lines, list):
        for b_line in backing_lines:
            if b_line.index not in rendered_backing:
                ass_lines.extend(render_backing_line_dialogues(b_line))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(ass_lines), encoding="utf-8")
    print(f"Master ASS written to: {output_path} ({len(ass_lines)} lines)")


def generate_ass_for_project(project_dir: Path) -> Path:
    """Generate master KTV timing.ass for a song project using decoupled acoustic timing.

    Args:
        project_dir: Path to song project directory.

    Returns:
        Path: Path to the generated timing.ass file.
    """
    project_dir = project_dir.resolve()
    style_cfg = resolve_style_config(project_dir)
    lines, backing_lines = load_and_build_aligned_lines(project_dir, style_cfg=style_cfg)
    out_ass = project_dir / "02_lyrics" / "timing.ass"
    generate_full_ass(lines, backing_lines, out_ass, project_dir=project_dir, style_cfg=style_cfg)
    return out_ass


def main() -> int:
    """CLI entry point for ASS generation."""
    parser = argparse.ArgumentParser(description="Generate master KTV ASS with decoupled acoustic timing.")
    parser.add_argument(
        "project_dir",
        nargs="?",
        default=None,
        help="Path to song project directory.",
    )
    parser.add_argument(
        "--project",
        default=None,
        help="Path to song project directory.",
    )
    args = parser.parse_args()
    proj = args.project_dir or args.project
    if not proj:
        parser.error("project_dir is required.")
    project_dir = Path(proj).resolve()
    generate_ass_for_project(project_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
