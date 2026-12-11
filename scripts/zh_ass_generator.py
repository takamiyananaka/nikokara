#!/usr/bin/env python3
"""Universal Chinese KTV ASS subtitle compiler (isolated from Japanese JLReq pipeline).

Features:
- Pure single-tier Chinese typography (no furigana/ruby overhead).
- Dual-line alternating layout (Track 1: upper-left Y=820, Track 2: lower-right Y=990).
- Automatic horizontal micro-scaling (\\fscx >= 75%) for extra-long lines via Pillow metrics.
- Preserves intra-line vocal pauses (\\k<gap>) for non-uniform phrasing and rap/phonk sync.
- Supports both 10-band per-character vertical gradient (\\clip) and solid highlight styles.
- Configurable permanent title or floating intro + section-gap 3-dot countdowns.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from PIL import ImageFont

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OPENING_BRACKETS = {"(", "（", "『", "「", "【", "［", "["}
CLOSING_BRACKETS = {")", "）", "』", "」", "】", "］", "]"}
TRAILING_PUNCT = CLOSING_BRACKETS | {",", "、", "，", "。", "！", "？", "!", "?", "…", "―", "—", "~", "～"}
PUNCT_CHARS = OPENING_BRACKETS | TRAILING_PUNCT | {" ", "\t", "\u3000", ";", ":", "-"}

SECTION_GAP_THRESHOLD = 10.0
COUNTDOWN_LEAD_SEC = 3.0
DEFAULT_FONT_NAME = "Microsoft YaHei"
DEFAULT_FONT_SIZE = 116
MAX_LINE_WIDTH_PX = 1660.0


@dataclass(frozen=True)
class ZhToken:
    """Single Chinese character or word token with acoustic timestamps."""

    text: str
    start: float
    end: float


@dataclass(frozen=True)
class ZhLine:
    """Aligned Chinese lyric line."""

    index: int
    raw_text: str
    tokens: list[ZhToken]


def hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
    """Convert '#RRGGBB' hex color string to (R, G, B) tuple."""
    cleaned = hex_str.strip().lstrip("#")
    if len(cleaned) != 6:
        raise ValueError(f"Invalid hex color: '{hex_str}'")
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))


def rgb_to_ass_bgr(r: int, g: int, b: int) -> str:
    """Convert RGB integers to ASS &H00BBGGRR& format."""
    return f"&H00{b:02X}{g:02X}{r:02X}&"


def lerp_color(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    """Linearly interpolate between two RGB colors."""
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def multi_stop_gradient(stops: list[tuple[int, int, int]], t: float) -> tuple[int, int, int]:
    """Sample a multi-stop RGB gradient at normalized position t in [0, 1]."""
    t = max(0.0, min(1.0, t))
    if len(stops) == 1 or t >= 1.0:
        return stops[-1]
    scaled = t * (len(stops) - 1)
    idx = int(scaled)
    return lerp_color(stops[idx], stops[idx + 1], scaled - idx)


def format_ass_time(seconds: float) -> str:
    """Format seconds as ASS timestamp H:MM:SS.cs."""
    seconds = max(0.0, seconds)
    total_cs = int(round(seconds * 100))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _resolve_zh_font_file() -> Path | None:
    """Find bold Chinese font file for width measurement."""
    candidates = [
        Path(r"C:\Windows\Fonts\msyhbd.ttc"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\NotoSansSC-VF.ttf"),
    ]
    return next((p for p in candidates if p.is_file()), None)


def measure_line_width(text: str, font_size: int) -> float:
    """Measure rendered pixel width of a Chinese lyric line."""
    font_path = _resolve_zh_font_file()
    if font_path is None:
        return len(text) * font_size * 0.95
    try:
        font = ImageFont.truetype(str(font_path), font_size)
        bbox = font.getbbox(text)
        return float(bbox[2] - bbox[0]) + max(0, len(text) - 1) * 2.0
    except OSError:
        return len(text) * font_size * 0.95


def load_aligned_lines(aligned_json_path: Path) -> tuple[float, list[ZhLine]]:
    """Load aligned Chinese lines from aligned_full.json."""
    if not aligned_json_path.is_file():
        raise FileNotFoundError(f"Aligned JSON not found: '{aligned_json_path}'")

    payload = json.loads(aligned_json_path.read_text(encoding="utf-8"))
    audio_dur = float(payload.get("audio_duration", 120.0))
    raw_lines = payload.get("lines", [])

    zh_lines: list[ZhLine] = []
    for idx, entry in enumerate(raw_lines):
        tokens: list[ZhToken] = []
        for tok in entry.get("tokens", []):
            txt = str(tok.get("text", ""))
            if not txt:
                continue
            tokens.append(
                ZhToken(
                    text=txt,
                    start=float(tok["start"]),
                    end=float(tok["end"]),
                )
            )
        if tokens:
            zh_lines.append(
                ZhLine(
                    index=int(entry.get("index", idx)),
                    raw_text=str(entry.get("raw_text", "".join(t.text for t in tokens))),
                    tokens=tokens,
                )
            )
    return audio_dur, zh_lines


def _build_karaoke_text(tokens: list[ZhToken], t_preshow: float) -> str:
    """Construct ASS karaoke tag sequence preserving exact intra-line gaps."""
    parts: list[str] = []
    cursor_cs = int(round(t_preshow * 100))

    for tok in tokens:
        if tok.text in PUNCT_CHARS:
            parts.append("{\\kf4}" + tok.text)
            cursor_cs += 4
            continue

        ws_cs = int(round(tok.start * 100))
        we_cs = max(ws_cs + 4, int(round(tok.end * 100)))
        gap_cs = ws_cs - cursor_cs
        if gap_cs > 0:
            parts.append(f"{{\\k{gap_cs}}}")
            cursor_cs += gap_cs
        dur_cs = max(4, we_cs - cursor_cs)
        parts.append(f"{{\\kf{dur_cs}}}{tok.text}")
        cursor_cs += dur_cs

    return "".join(parts)


def generate_zh_ass(project_dir: Path) -> Path:
    """Compile Chinese ASS subtitles from aligned_full.json and song_meta.json."""
    lyrics_dir = project_dir / "02_lyrics"
    aligned_json_path = lyrics_dir / "aligned_full.json"
    ass_path = lyrics_dir / "timing.ass"
    meta_path = project_dir / "song_meta.json"

    meta: dict[str, object] = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    audio_dur, zh_lines = load_aligned_lines(aligned_json_path)
    if not zh_lines:
        raise ValueError(f"No valid lines found in '{aligned_json_path}'.")

    font_name = str(meta.get("font_name", DEFAULT_FONT_NAME))
    font_size = int(meta.get("font_size", DEFAULT_FONT_SIZE))
    subtitle_style = str(meta.get("subtitle_style", "gradient_clip"))
    intro_mode = str(meta.get("intro_mode", "permanent_title"))
    disable_countdown = bool(meta.get("disable_countdown", False))
    title_text = str(meta.get("display_title", meta.get("title", project_dir.name)))
    artist_text = str(meta.get("artist", ""))

    raw_grad = meta.get("gradient_colors", ["#E436D8", "#A548FF", "#606CFF", "#35B8FF"])
    if isinstance(raw_grad, list) and len(raw_grad) >= 2:
        grad_stops = [hex_to_rgb(str(c)) for c in raw_grad]
    else:
        grad_stops = [(228, 54, 216), (165, 72, 255), (96, 108, 255), (53, 184, 255)]

    active_solid_hex = str(meta.get("active_color", "#FF9900"))
    active_solid_ass = rgb_to_ass_bgr(*hex_to_rgb(active_solid_hex))
    outline_col = "&H00260B2E&" if subtitle_style == "gradient_clip" else "&H00151515&"
    shadow_col = "&H90080412&"
    base_unwiped = "&H00FFF8FC&"

    header = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "PlayResX: 1920",
        "PlayResY: 1080",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: KTV_Base,{font_name},{font_size},{base_unwiped if subtitle_style == 'gradient_clip' else active_solid_ass},{base_unwiped},{outline_col},{shadow_col},-1,0,0,0,100,100,2,0,1,6.5,3.0,1,0,0,0,1",
        f"Style: KTV_Grad,{font_name},{font_size},&H00FFFFFF,{base_unwiped},&H00000000,&H00000000,-1,0,0,0,100,100,2,0,1,0,0,1,0,0,0,1",
        f"Style: KTV_Countdown,{font_name},48,&H00FFFFFF,&H00808080,{outline_col},{shadow_col},-1,0,0,0,100,100,0,0,1,4.0,2.0,1,0,0,0,1",
        "Style: KTV_Intro_Title,Microsoft YaHei,46,&H00FFFFFF,&H00000000,&H00260B2E,&H80000000,-1,0,0,0,100,100,1.5,0,1,2.5,1.5,7,0,0,0,1",
        "Style: KTV_Intro_Credits,Microsoft YaHei,24,&H00F5F5F5,&H00000000,&H00260B2E,&H80000000,0,0,0,0,100,100,0.8,0,1,1.8,1.2,7,0,0,0,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    # Build alternating schedule and resolve same-track collisions
    schedule: list[list[object]] = []
    for idx, line in enumerate(zh_lines):
        t_sing_start = line.tokens[0].start
        t_sing_end = line.tokens[-1].end
        t_preshow = max(0.0, t_sing_start - 0.40)
        t_retire = min(audio_dur - 0.10, t_sing_end + 0.28)
        track = 1 if (idx % 2 == 0) else 2
        schedule.append([idx, t_preshow, t_sing_start, t_sing_end, t_retire, track, line])

    for k in range(2, len(schedule)):
        prev = schedule[k - 2]
        cur = schedule[k]
        prev_retire = float(prev[4])
        cur_preshow = float(cur[1])
        if cur_preshow < prev_retire + 0.04:
            prev_end = float(prev[3])
            cur_start = float(cur[2])
            mid = max(prev_end, min(cur_start, (prev_retire + cur_preshow) / 2.0))
            prev[4] = min(prev_retire, mid)
            cur[1] = max(float(prev[4]) + 0.04, cur_preshow)

    events: list[str] = []

    # Intro / permanent title
    if intro_mode == "permanent_title":
        events.append(
            f"Dialogue: 2,0:00:00.20,{format_ass_time(audio_dur - 0.3)},KTV_Intro_Title,,0,0,0,,{{\\an7\\pos(70,56)\\fad(300,400)}}{title_text}"
        )
    else:
        first_preshow = float(schedule[0][1])
        intro_end = max(3.5, first_preshow)
        events.append(
            f"Dialogue: 2,0:00:01.00,{format_ass_time(intro_end)},KTV_Intro_Title,,0,0,0,,{{\\an7\\pos(70,56)\\fad(350,300)}}{title_text}"
        )
        if artist_text:
            events.append(
                f"Dialogue: 2,0:00:01.00,{format_ass_time(intro_end)},KTV_Intro_Credits,,0,0,0,,{{\\an7\\pos(70,114)\\fad(350,300)}}{artist_text}"
            )

    num_bands = 10
    for idx_obj, t_preshow_obj, t_sing_start_obj, t_sing_end_obj, t_retire_obj, track_obj, line_obj in schedule:
        idx = int(idx_obj)
        t_preshow = float(t_preshow_obj)
        t_sing_start = float(t_sing_start_obj)
        t_retire = float(t_retire_obj)
        track = int(track_obj)
        assert isinstance(line_obj, ZhLine)

        # Check section-gap 3-dot countdown eligibility
        if not disable_countdown and t_sing_start >= COUNTDOWN_LEAD_SEC + 0.5:
            prev_end = float(schedule[idx - 1][3]) if idx > 0 else 0.0
            gap_before = t_sing_start - prev_end
            next_start = float(schedule[idx + 1][2]) if idx + 1 < len(schedule) else audio_dur
            gap_after = next_start - float(t_sing_end_obj)
            is_isolated = (gap_before >= SECTION_GAP_THRESHOLD) and (gap_after >= SECTION_GAP_THRESHOLD)
            if (idx == 0 or gap_before >= SECTION_GAP_THRESHOLD) and not is_isolated:
                cd_y = 665 if track == 1 else 835
                cd_pos = f"\\an1\\pos(90,{cd_y})" if track == 1 else f"\\an3\\pos(1830,{cd_y})"
                cd_start = t_sing_start - COUNTDOWN_LEAD_SEC
                cd_mid1 = t_sing_start - 2.0
                cd_mid2 = t_sing_start - 1.0
                events.append(
                    f"Dialogue: 2,{format_ass_time(cd_start)},{format_ass_time(cd_mid1)},KTV_Countdown,,0,0,0,,{{{cd_pos}}}● ● ●"
                )
                events.append(
                    f"Dialogue: 2,{format_ass_time(cd_mid1)},{format_ass_time(cd_mid2)},KTV_Countdown,,0,0,0,,{{{cd_pos}}}● ●"
                )
                events.append(
                    f"Dialogue: 2,{format_ass_time(cd_mid2)},{format_ass_time(t_sing_start)},KTV_Countdown,,0,0,0,,{{{cd_pos}}}●"
                )

        # Horizontal scaling check for long Chinese lines
        width_px = measure_line_width(line_obj.raw_text, font_size)
        fscx_tag = ""
        if width_px > MAX_LINE_WIDTH_PX:
            scale_pct = max(75, int(round((MAX_LINE_WIDTH_PX / width_px) * 100)))
            fscx_tag = f"\\fscx{scale_pct}"

        if track == 1:
            pos_y = 820
            pos_tag = f"\\an1\\pos(90,{pos_y}){fscx_tag}"
        else:
            pos_y = 990
            pos_tag = f"\\an3\\pos(1830,{pos_y}){fscx_tag}"
        y_top = int(round(pos_y - font_size * 1.08))
        y_bot = int(round(pos_y + font_size * 0.14))

        kf_text = _build_karaoke_text(line_obj.tokens, t_preshow)
        s_str = format_ass_time(t_preshow)
        e_str = format_ass_time(t_retire)

        events.append(
            f"Dialogue: 0,{s_str},{e_str},KTV_Base,,0,0,0,,{{{pos_tag}\\fad(80,100)}}{kf_text}"
        )

        if subtitle_style == "gradient_clip":
            band_h = (y_bot - y_top) / num_bands
            for b in range(num_bands):
                by1 = int(round(y_top + b * band_h))
                by2 = int(round(y_top + (b + 1) * band_h))
                t_col = (b + 0.5) / num_bands
                r, g, bl = multi_stop_gradient(grad_stops, t_col)
                ass_col = rgb_to_ass_bgr(r, g, bl)
                events.append(
                    f"Dialogue: {b + 1},{s_str},{e_str},KTV_Grad,,0,0,0,,{{{pos_tag}\\1c{ass_col}\\2a&HFF&\\fad(80,100)\\clip(0,{by1},1920,{by2})}}{kf_text}"
                )

    ass_path.write_text("\n".join(header + events) + "\n", encoding="utf-8")
    print(f"[zh_ass] Generated Chinese ASS: {ass_path} ({len(schedule)} lines, style={subtitle_style})")
    return ass_path


def verify_zh_ass(ass_path: Path) -> bool:
    """Verify structural integrity and zero track collisions for Chinese ASS subtitles."""
    if not ass_path.is_file():
        raise FileNotFoundError(f"ASS file not found: '{ass_path}'")

    def _parse_t(ts: str) -> float:
        h, m, s = ts.strip().split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)

    base_tracks: dict[int, list[tuple[float, float]]] = {1: [], 2: []}
    dialogue_count = 0
    for raw in ass_path.read_text(encoding="utf-8").splitlines():
        if not raw.startswith("Dialogue:"):
            continue
        dialogue_count += 1
        parts = raw.split(",", 9)
        t_start = _parse_t(parts[1])
        t_end = _parse_t(parts[2])
        style = parts[3].strip()
        text = parts[9]
        if t_end <= t_start:
            raise AssertionError(f"Invalid timestamp order in ASS line: {raw}")
        if style == "KTV_Base":
            track = 1 if "\\an1\\" in text else 2
            base_tracks[track].append((t_start, t_end))

    for track_id, intervals in base_tracks.items():
        intervals.sort(key=lambda x: x[0])
        for idx in range(1, len(intervals)):
            prev_end = intervals[idx - 1][1]
            cur_start = intervals[idx][0]
            if cur_start < prev_end - 0.01:
                raise AssertionError(f"Track {track_id} collision: {prev_end:.2f}s > {cur_start:.2f}s")

    print(f"[zh_ass] Integrity verified: {dialogue_count} Dialogue lines, zero track collisions.")
    return True


def main() -> int:
    """CLI entry point for zh_ass_generator."""
    parser = argparse.ArgumentParser(description="Compile Chinese KTV ASS subtitles.")
    parser.add_argument("project_dir", help="Path to song project directory.")
    args = parser.parse_args()

    generate_zh_ass(Path(args.project_dir).resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
