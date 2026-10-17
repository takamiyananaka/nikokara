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
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from PIL import ImageFont

sys.path.append(str(Path(__file__).resolve().parent))
from mono_lyrics_db import BACKING_LYRICS, MONO_LYRICS


@dataclass(frozen=True)
class AlignedToken:
    """Represents a single typography token with ruby and wipe timing."""
    text: str
    ruby: str | None
    width: float
    delay_cs: int  # delay in centiseconds from line singing start
    dur_cs: int    # wipe duration in centiseconds (\kf)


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


def load_and_build_aligned_lines(
    project_dir: Path,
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

    font_path = "C:/Windows/Fonts/BIZ-UDGothicB.ttc"
    font_main = ImageFont.truetype(font_path, 124)
    font_backing = ImageFont.truetype(font_path, 64)

    # Perceptual lookahead offset: -30ms visual lead so wipe start matches ear onset
    LEAD_OFFSET = 0.00

    raw_lines: list[dict] = []
    total = len(MONO_LYRICS)

    for idx, (t_lrc, raw_text, db_tokens) in enumerate(MONO_LYRICS):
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
            for tok_text, tok_ruby in db_tokens:
                is_punct = tok_text.strip() in ["(", ")", "( ", " )", " (", ""]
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
            is_punct = tok.get("is_punct", False) or (tok_text.strip() in ["(", ")", "( ", " )", " (", ""])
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
                ))
            else:
                clean_punct = tok_text.strip()
                if clean_punct in ["(", "（"]:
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
                elif clean_punct in [")", "）"]:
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
                    # Ensure line singing duration covers closing bracket wipe
                    t_sing_end = max(t_sing_end, round(t_sing_start + (preceding_end + 4) / 100.0, 2))
                else:
                    mapped_tokens.append(AlignedToken(
                        text=tok_text,
                        ruby=tok_ruby,
                        width=w,
                        delay_cs=0,
                        dur_cs=0,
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
            is_after_interlude = True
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

        # Preshow timing
        if is_after_interlude:
            has_countdown = True
            t_preshow = max(0.0, round(t_sing_s - 3.0, 2))
        else:
            has_countdown = False
            prev_had_countdown = aligned_lines[i - 1].has_countdown if i > 0 else True
            if prev_had_countdown:
                t_preshow = aligned_lines[i - 1].t_preshow
            else:
                t_preshow = raw_lines[i - 1]["t_sing_start"]

        # Retire timing: reflects extended line release to prevent premature retirement
        if is_before_interlude:
            t_retire = round(t_sing_e + 0.6, 2)
        else:
            t_retire = max(round(t_sing_e + 0.05, 2), raw_lines[i + 1]["t_sing_start"])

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
    for b_idx, (parent_line_idx, t_lrc, raw_text, db_tokens) in enumerate(BACKING_LYRICS):
        b_data = backing_data[b_idx] if b_idx < len(backing_data) else {}
        stored_tokens = b_data.get("tokens", [])

        if stored_tokens:
            token_timings = stored_tokens
        else:
            token_timings = [
                {
                    "text": tok_text,
                    "ruby": tok_ruby,
                    "is_punct": tok_text.strip() in ["(", ")", "( ", " )", " (", ""],
                    "abs_start": t_lrc,
                    "abs_end": t_lrc + 0.3,
                }
                for tok_text, tok_ruby in db_tokens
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
            is_punct = tok.get("is_punct", False) or (tok_text.strip() in ["(", ")", "( ", " )", " (", ""])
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
                ))
            else:
                clean_punct = tok_text.strip()
                if clean_punct in ["(", "（"]:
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
                elif clean_punct in [")", "）"]:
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

    return aligned_lines, backing_lines


def generate_full_ass(
    aligned_lines: list[AlignedLine],
    backing_lines: list[BackingLine] | Path | None = None,
    output_path: Path | None = None,
) -> None:
    """Generate complete ASS file with dual-line alternating typography and decoupled keyframes."""
    if isinstance(backing_lines, (str, Path)) and output_path is None:
        output_path = Path(backing_lines)
        backing_lines = []
    elif backing_lines is None:
        backing_lines = []

    if output_path is None:
        raise ValueError("output_path must be specified.")

    font_name = "BIZ UDGothic"
    s_main = 124
    s_ruby = 62

    # Vertical coordinates:
    y_main_l1 = 760
    y_ruby_l1 = 632
    y_dots_l1 = 490

    y_main_l2 = 1010
    y_ruby_l2 = 882
    y_dots_l2 = 740

    ass_lines = [
        "[Script Info]",
        "; NicoKara & 纯K Dual-Line Alternating Subtitle with BIZ UDGothic 124px / 62px Mono-Ruby",
        "; Acoustic Forced Alignment Generated with Decoupled Transient Corridor Engine",
        "Title: Master Song - Master KTV",
        "ScriptType: v4.00+",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "YCbCr Matrix: TV.709",
        "PlayResX: 1920",
        "PlayResY: 1080",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: KTV_Main_Base,{font_name},{s_main},&H00FFFFFF,&H00808080,&H00151515,&H80000000,-1,0,0,0,100,100,0,0,1,6.8,3.2,1,0,0,0,1",
        f"Style: KTV_Main_Active,{font_name},{s_main},&H000099FF,&H00FFFFFF,&H00151515,&H80000000,-1,0,0,0,100,100,0,0,1,6.8,3.2,1,0,0,0,1",
        f"Style: KTV_Ruby_Base,{font_name},{s_ruby},&H00FFFFFF,&H00808080,&H00151515,&H80000000,-1,0,0,0,100,100,0,0,1,3.8,2.0,2,0,0,0,1",
        f"Style: KTV_Ruby_Active,{font_name},{s_ruby},&H000099FF,&H00FFFFFF,&H00151515,&H80000000,-1,0,0,0,100,100,0,0,1,3.8,2.0,2,0,0,0,1",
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

    t_intro_end_str = format_ass_time(aligned_lines[0].t_preshow) if aligned_lines else "0:01:44.25"
    ass_lines.extend([
        f"; --- Top-Left Pure Floating Intro Typography (00:01.00 -> {t_intro_end_str}) ---",
        f"Dialogue: 0,0:00:01.00,{t_intro_end_str},KTV_Intro_Title,,0,0,0,,{{\\fad(500,800)\\pos(90,90)}}Master Song",
        f"Dialogue: 0,0:00:01.00,{t_intro_end_str},KTV_Intro_Credits,,0,0,0,,{{\\fad(500,800)\\pos(92,154)}}{{\\c&H0099FF&}}Music{{\\c&H00A0B0C0&}} : {{\\c&H00FFFFFF&}}Taishi     {{\\c&H00707070&}}·     {{\\c&H0099FF&}}Vocal{{\\c&H00A0B0C0&}} : {{\\c&H00FFFFFF&}}みとせのりこ",
        f"Dialogue: 0,0:00:01.00,{t_intro_end_str},KTV_Intro_Source,,0,0,0,,{{\\fad(500,800)\\pos(92,194)}}from 『Missing-X-Link ～天のゆりかご、伽の花～』",
        "",
    ])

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
            x_start = 80.0
        else:
            y_main = y_main_l2
            y_ruby = y_ruby_l2
            y_dots = y_dots_l2
            total_w = sum(tok.width for tok in line.tokens)
            x_start = 1840.0 - total_w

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
                f"Dialogue: 2,{format_ass_time(t_d1)},{format_ass_time(t_d2)},KTV_Countdown,,0,0,0,,{{\\an1\\pos({dot_x},{dot_y})\\c&H000099FF&}}●  {{\\c&H00505050&}}●  {{\\c&H00505050&}}●"
            )
            ass_lines.append(
                f"Dialogue: 2,{format_ass_time(t_d2)},{format_ass_time(t_d3)},KTV_Countdown,,0,0,0,,{{\\an1\\pos({dot_x},{dot_y})\\c&H000099FF&}}●  {{\\c&H000099FF&}}●  {{\\c&H00505050&}}●"
            )
            ass_lines.append(
                f"Dialogue: 2,{format_ass_time(t_d3)},{format_ass_time(line.t_sing_start)},KTV_Countdown,,0,0,0,,{{\\fad(0,100)\\an1\\pos({dot_x},{dot_y})\\c&H000099FF&}}●  {{\\c&H000099FF&}}●  {{\\c&H000099FF&}}●"
            )

        fad_in = 200 if line.is_after_interlude else 0
        fad_out = 150 if line.is_before_interlude else 0

        x_cur = x_start
        for tok in line.tokens:
            mid_x = x_cur + tok.width / 2.0
            tok_text = tok.text
            tok_ruby = tok.ruby
            kdur = tok.dur_cs
            kdelay = tok.delay_cs

            fad_tag = f"\\fad({fad_in},{fad_out})" if (fad_in > 0 or fad_out > 0) else ""

            # Layer 0: Base inactive text
            ass_lines.append(
                f"Dialogue: 0,{t_pre_str},{t_ret_str},KTV_Main_Base,,0,0,0,,{{{fad_tag}\\pos({x_cur:.1f},{y_main})}}{tok_text}"
            )
            if tok_ruby:
                ass_lines.append(
                    f"Dialogue: 0,{t_pre_str},{t_ret_str},KTV_Ruby_Base,,0,0,0,,{{{fad_tag}\\pos({mid_x:.1f},{y_ruby})}}{tok_ruby}"
                )

            # Layer 1: Active wiping (only for singing tokens)
            if kdur > 0:
                delay_tag = f"{{\\k{kdelay}}}" if kdelay > 0 else ""
                wipe_tag = f"{{\\kf{kdur}}}"
                act_fad = f"\\fad(0,{fad_out})" if fad_out > 0 else ""
                ass_lines.append(
                    f"Dialogue: 1,{t_sing_str},{t_ret_str},KTV_Main_Active,,0,0,0,,{{{act_fad}\\pos({x_cur:.1f},{y_main})}}{delay_tag}{wipe_tag}{tok_text}"
                )
                if tok_ruby:
                    ass_lines.append(
                        f"Dialogue: 1,{t_sing_str},{t_ret_str},KTV_Ruby_Active,,0,0,0,,{{{act_fad}\\pos({mid_x:.1f},{y_ruby})}}{delay_tag}{wipe_tag}{tok_ruby}"
                    )

            x_cur += tok.width

        # Accompanying backing vocals (Top-Right, Y=220, Ruby Y=152)
        if line.index in backing_by_parent:
            for b_line in backing_by_parent[line.index]:
                rendered_backing.add(b_line.index)
                t_pre_b = format_ass_time(b_line.t_preshow)
                t_sing_b = format_ass_time(b_line.t_sing_start)
                t_ret_b = format_ass_time(b_line.t_retire)

                total_w_b = sum(tok.width for tok in b_line.tokens)
                x_start_b = 1840.0 - total_w_b
                y_main_b = 220
                y_ruby_b = 152

                ass_lines.append(
                    f"; --- Backing Vocal {b_line.index:02d} (Parent Line {b_line.parent_line_index:02d}): '{b_line.raw_text}' "
                    f"[{t_sing_b} -> {format_ass_time(b_line.t_sing_end)}] (Preshow: {t_pre_b}, Retire: {t_ret_b}) ---"
                )

                x_cur_b = x_start_b
                for tok in b_line.tokens:
                    mid_x_b = x_cur_b + tok.width / 2.0
                    tok_text = tok.text
                    tok_ruby = tok.ruby
                    kdur = tok.dur_cs
                    kdelay = tok.delay_cs

                    # Layer 0: Base inactive text with 200ms fade-in and 200ms fade-out
                    ass_lines.append(
                        f"Dialogue: 0,{t_pre_b},{t_ret_b},KTV_Backing_Base,,0,0,0,,{{\\fad(200,200)\\pos({x_cur_b:.1f},{y_main_b})}}{tok_text}"
                    )
                    if tok_ruby:
                        ass_lines.append(
                            f"Dialogue: 0,{t_pre_b},{t_ret_b},KTV_Backing_Ruby_Base,,0,0,0,,{{\\fad(200,200)\\pos({mid_x_b:.1f},{y_ruby_b})}}{tok_ruby}"
                        )

                    # Layer 1: Active wiping with \kf
                    if kdur > 0:
                        delay_tag = f"{{\\k{kdelay}}}" if kdelay > 0 else ""
                        wipe_tag = f"{{\\kf{kdur}}}"
                        ass_lines.append(
                            f"Dialogue: 1,{t_sing_b},{t_ret_b},KTV_Backing_Active,,0,0,0,,{{\\fad(0,200)\\pos({x_cur_b:.1f},{y_main_b})}}{delay_tag}{wipe_tag}{tok_text}"
                        )
                        if tok_ruby:
                            ass_lines.append(
                                f"Dialogue: 1,{t_sing_b},{t_ret_b},KTV_Backing_Ruby_Active,,0,0,0,,{{\\fad(0,200)\\pos({mid_x_b:.1f},{y_ruby_b})}}{delay_tag}{wipe_tag}{tok_ruby}"
                            )

                    x_cur_b += tok.width

    # Render any unrendered backing lines if any
    if isinstance(backing_lines, list):
        for b_line in backing_lines:
            if b_line.index not in rendered_backing:
                t_pre_b = format_ass_time(b_line.t_preshow)
                t_sing_b = format_ass_time(b_line.t_sing_start)
                t_ret_b = format_ass_time(b_line.t_retire)

                total_w_b = sum(tok.width for tok in b_line.tokens)
                x_start_b = 1840.0 - total_w_b
                y_main_b = 220
                y_ruby_b = 152

                ass_lines.append(
                    f"; --- Backing Vocal {b_line.index:02d} (Parent Line {b_line.parent_line_index:02d}): '{b_line.raw_text}' "
                    f"[{t_sing_b} -> {format_ass_time(b_line.t_sing_end)}] (Preshow: {t_pre_b}, Retire: {t_ret_b}) ---"
                )

                x_cur_b = x_start_b
                for tok in b_line.tokens:
                    mid_x_b = x_cur_b + tok.width / 2.0
                    tok_text = tok.text
                    tok_ruby = tok.ruby
                    kdur = tok.dur_cs
                    kdelay = tok.delay_cs

                    ass_lines.append(
                        f"Dialogue: 0,{t_pre_b},{t_ret_b},KTV_Backing_Base,,0,0,0,,{{\\fad(200,200)\\pos({x_cur_b:.1f},{y_main_b})}}{tok_text}"
                    )
                    if tok_ruby:
                        ass_lines.append(
                            f"Dialogue: 0,{t_pre_b},{t_ret_b},KTV_Backing_Ruby_Base,,0,0,0,,{{\\fad(200,200)\\pos({mid_x_b:.1f},{y_ruby_b})}}{tok_ruby}"
                        )

                    if kdur > 0:
                        delay_tag = f"{{\\k{kdelay}}}" if kdelay > 0 else ""
                        wipe_tag = f"{{\\kf{kdur}}}"
                        ass_lines.append(
                            f"Dialogue: 1,{t_sing_b},{t_ret_b},KTV_Backing_Active,,0,0,0,,{{\\fad(0,200)\\pos({x_cur_b:.1f},{y_main_b})}}{delay_tag}{wipe_tag}{tok_text}"
                        )
                        if tok_ruby:
                            ass_lines.append(
                                f"Dialogue: 1,{t_sing_b},{t_ret_b},KTV_Backing_Ruby_Active,,0,0,0,,{{\\fad(0,200)\\pos({mid_x_b:.1f},{y_ruby_b})}}{delay_tag}{wipe_tag}{tok_ruby}"
                            )

                    x_cur_b += tok.width

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(ass_lines), encoding="utf-8")
    print(f"Master ASS written to: {output_path} ({len(ass_lines)} lines)")


def main() -> int:
    """CLI entry point for ASS generation."""
    parser = argparse.ArgumentParser(description="Generate master KTV ASS with decoupled acoustic timing.")
    parser.add_argument(
        "--project",
        default="projects/<song_slug>",
        help="Path to song project directory.",
    )
    args = parser.parse_args()
    project_dir = Path(args.project).resolve()
    lines, backing_lines = load_and_build_aligned_lines(project_dir)
    out_ass = project_dir / "02_lyrics" / "timing.ass"
    generate_full_ass(lines, backing_lines, out_ass)
    return 0


if __name__ == "__main__":
    sys.exit(main())
