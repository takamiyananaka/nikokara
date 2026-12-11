#!/usr/bin/env python3
"""Universal Chinese acoustic forced alignment engine using torchaudio MMS_FA.

Completely isolated from the Japanese/English MMS-300m pipeline.
Designed for all Chinese genres (pop, ballad, rap, phonk, electronic):
- Whole-phrase pypinyin tokenization for context-aware polyphone disambiguation.
- Track-adaptive percentile dBFS gating (zero hardcoded absolute dBFS constants).
- VAD-island windowed forced alignment even when no LRC timestamps are provided.
- Global proportional floor projection (water-filling) for speech-rate-adaptive smooth KTV wipes.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchaudio
from pypinyin import Style, lazy_pinyin

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DIGIT_PINYIN = {
    "0": "ling", "1": "yi", "2": "er", "3": "san", "4": "si",
    "5": "wu", "6": "liu", "7": "qi", "8": "ba", "9": "jiu",
}
PUNCT_SET = set(" \t\r\n\u3000,，.。!！?？、;；:：-—~～()（）「」『』【】[]\"'“”‘’·")
METADATA_PREFIXES = ("作词", "作曲", "编曲", "混音", "母带", "制作人", "出品", "监制", "录音", "和声", "吉他", "贝斯")

_CACHED_BUNDLE = None
_CACHED_MODEL = None
_CACHED_DICT: dict[str, int] | None = None


@dataclass(frozen=True)
class InputPhrase:
    """Normalized Chinese lyric phrase with optional search window [win_start, win_end]."""

    index: int
    text: str
    win_start: float | None
    win_end: float | None


@dataclass(frozen=True)
class AdaptiveThresholds:
    """Track-adaptive dBFS thresholds derived from vocal stem dynamic range."""

    silence_db: float
    onset_db: float
    breath_db: float


def get_cached_zh_aligner(device: str = "auto") -> tuple[object, torch.nn.Module, dict[str, int]]:
    """Load and cache torchaudio MMS_FA forced alignment model in memory."""
    global _CACHED_BUNDLE, _CACHED_MODEL, _CACHED_DICT
    if _CACHED_MODEL is not None and _CACHED_DICT is not None:
        return _CACHED_BUNDLE, _CACHED_MODEL, _CACHED_DICT

    bundle = torchaudio.pipelines.MMS_FA
    target_device = "cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device)
    model = bundle.get_model().to(target_device)
    model.eval()
    dictionary = bundle.get_dict()

    _CACHED_BUNDLE = bundle
    _CACHED_MODEL = model
    _CACHED_DICT = dictionary
    return bundle, model, dictionary


def load_audio_mono_16k(wav_path: Path) -> tuple[torch.Tensor, float]:
    """Load WAV file into mono 16kHz float32 tensor via wave stdlib (zero torchcodec dependency)."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw_bytes = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        arr = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw_bytes, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes in '{wav_path}'.")

    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)

    duration = len(arr) / float(sr)
    waveform = torch.from_numpy(arr).unsqueeze(0)
    if sr != 16000:
        waveform = torchaudio.functional.resample(waveform, orig_freq=sr, new_freq=16000)
    return waveform, duration


def compute_frame_db(waveform_16k: torch.Tensor, frame_duration_s: float) -> np.ndarray:
    """Compute per-emission-frame RMS dBFS matching MMS_FA frame stride."""
    samples = waveform_16k.squeeze(0).cpu().numpy()
    hop = max(1, int(round(16000 * frame_duration_s)))
    win = hop * 2
    num_frames = max(1, len(samples) // hop)
    dbs = np.full(num_frames, -80.0, dtype=np.float32)
    for idx in range(num_frames):
        start = idx * hop
        seg = samples[start:start + win]
        if len(seg) > 0:
            rms = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
            dbs[idx] = 20.0 * np.log10(rms)
    return dbs


def compute_adaptive_thresholds(frame_db: np.ndarray) -> AdaptiveThresholds:
    """Derive track-adaptive dBFS thresholds from vocal stem percentile distribution."""
    valid = frame_db[frame_db > -75.0]
    if len(valid) < 50:
        return AdaptiveThresholds(silence_db=-28.0, onset_db=-25.0, breath_db=-32.0)

    noise_floor = float(np.percentile(valid, 15))
    vocal_peak = float(np.percentile(valid, 95))
    dr = max(8.0, vocal_peak - noise_floor)

    silence_db = max(-42.0, min(-24.0, noise_floor + 0.30 * dr))
    onset_db = max(-38.0, min(-21.0, noise_floor + 0.40 * dr))
    breath_db = max(-46.0, min(-26.0, noise_floor + 0.22 * dr))
    return AdaptiveThresholds(silence_db=silence_db, onset_db=onset_db, breath_db=breath_db)


def phrase_to_mms_char_entries(text: str, dictionary: dict[str, int]) -> list[tuple[str, str, list[int]]]:
    """Convert whole phrase to per-character MMS_FA token IDs with context-aware polyphone disambiguation."""
    # Run pypinyin on contiguous Chinese/text segments for word-level polyphone accuracy
    chars = list(text)
    # Build per-character pinyin using pypinyin's phrase segmentation
    py_list: list[str] = [""] * len(chars)
    han_indices = [i for i, c in enumerate(chars) if "\u4e00" <= c <= "\u9fff"]
    if han_indices:
        # Join only contiguous or phrase-level text for pypinyin segmentation
        han_text = "".join(chars[i] for i in han_indices)
        seg_pys = lazy_pinyin(han_text, style=Style.NORMAL, errors="ignore")
        if len(seg_pys) == len(han_indices):
            for idx, py in zip(han_indices, seg_pys):
                py_list[idx] = py

    entries: list[tuple[str, str, list[int]]] = []
    for idx, ch in enumerate(chars):
        if ch in PUNCT_SET:
            entries.append((ch, "", []))
            continue
        if ch in DIGIT_PINYIN:
            py = DIGIT_PINYIN[ch]
        elif "\u4e00" <= ch <= "\u9fff":
            py = py_list[idx] or (lazy_pinyin(ch, style=Style.NORMAL, errors="ignore") or [""])[0]
            py = py.replace("ü", "u").replace("v", "u")
        else:
            py = ch.lower()

        tok_ids = [dictionary[c] for c in py if c in dictionary and c != "-"]
        entries.append((ch, py, tok_ids))
    return entries


def load_zh_phrases(lyrics_dir: Path, audio_dur: float) -> list[InputPhrase]:
    """Load Chinese phrases from lyrics_zh.json, lyrics.lrc, or lyrics.txt."""
    zh_json = lyrics_dir / "lyrics_zh.json"
    if zh_json.is_file():
        data = json.loads(zh_json.read_text(encoding="utf-8"))
        raw_list = data.get("phrases", data) if isinstance(data, dict) else data
        phrases: list[InputPhrase] = []
        for idx, item in enumerate(raw_list):
            if isinstance(item, str):
                phrases.append(InputPhrase(index=idx, text=item.strip(), win_start=None, win_end=None))
            elif isinstance(item, dict):
                txt = str(item.get("text", "")).strip()
                ws = float(item["start"]) if item.get("start") is not None else None
                we = float(item["end"]) if item.get("end") is not None else None
                if txt:
                    phrases.append(InputPhrase(index=idx, text=txt, win_start=ws, win_end=we))
        if phrases:
            return phrases

    lrc_path = lyrics_dir / "lyrics.lrc"
    if lrc_path.is_file():
        pat = re.compile(r"^\[(\d+):(\d+(?:\.\d+)?)\]\s*(.+)$")
        parsed: list[tuple[float, str]] = []
        for line in lrc_path.read_text(encoding="utf-8").splitlines():
            m = pat.match(line.strip())
            if not m:
                continue
            t_sec = int(m.group(1)) * 60.0 + float(m.group(2))
            txt = m.group(3).strip()
            if not txt or any(txt.startswith(p) and (":" in txt or "：" in txt) for p in METADATA_PREFIXES):
                continue
            parsed.append((t_sec, txt))

        phrases = []
        for idx, (t_cur, txt) in enumerate(parsed):
            t_next = parsed[idx + 1][0] if idx + 1 < len(parsed) else audio_dur
            if (idx + 1 < len(parsed) and abs(t_next - t_cur) < 0.20) or (idx > 0 and abs(t_cur - parsed[idx - 1][0]) < 0.20):
                phrases.append(InputPhrase(index=idx, text=txt, win_start=None, win_end=None))
            else:
                ws = max(0.0, t_cur - 0.35)
                we = min(audio_dur, max(t_cur + 1.0, t_next + 0.35))
                phrases.append(InputPhrase(index=idx, text=txt, win_start=ws, win_end=we))
        if phrases:
            return phrases

    txt_path = lyrics_dir / "lyrics.txt"
    if txt_path.is_file():
        lines = [ln.strip() for ln in txt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return [InputPhrase(index=i, text=ln, win_start=None, win_end=None) for i, ln in enumerate(lines)]

    raise FileNotFoundError(f"No Chinese lyrics file (lyrics_zh.json / lyrics.lrc / lyrics.txt) found in '{lyrics_dir}'.")


def _redistribute_legato_run(run_items: list[dict[str, object]]) -> None:
    """Apply global proportional floor projection inside a contiguous legato run.

    Preserves total [run_start, run_end] and relative acoustic proportions while
    guaranteeing every character meets a speech-rate-adaptive minimum duration.
    """
    n = len(run_items)
    if n <= 1:
        return

    run_start = float(run_items[0]["start"])
    run_end = float(run_items[-1]["end"])
    total_span = run_end - run_start
    if total_span <= 0.0:
        return

    avg_dur = total_span / float(n)
    min_dur = min(0.145, max(0.085, 0.62 * avg_dur))
    if avg_dur <= min_dur:
        # Uniform fallback if the run is faster than min_dur
        step = total_span / float(n)
        for idx, it in enumerate(run_items):
            it["start"] = round(run_start + idx * step, 3)
            it["end"] = round(run_start + (idx + 1) * step, 3)
        return

    durs = np.array([max(0.02, float(it["end"]) - float(it["start"])) for it in run_items], dtype=np.float64)
    # Normalize durs to match total_span first
    durs *= total_span / float(durs.sum())

    # Exact water-filling floor projection (converges in <= n iterations)
    locked = np.zeros(n, dtype=bool)
    for _ in range(n):
        short = (~locked) & (durs < min_dur)
        if not short.any():
            break
        locked |= short
        rem_span = total_span - float(locked.sum()) * min_dur
        free = ~locked
        if not free.any() or rem_span <= 0.0:
            durs[:] = total_span / float(n)
            break
        free_sum = float(durs[free].sum())
        durs[locked] = min_dur
        if free_sum > 0.0:
            durs[free] *= rem_span / free_sum
        else:
            durs[free] = rem_span / float(free.sum())

    cursor = run_start
    for idx, it in enumerate(run_items):
        it["start"] = round(cursor, 3)
        cursor += float(durs[idx])
        it["end"] = round(cursor, 3)
    run_items[-1]["end"] = round(run_end, 3)


def _align_window(
    emission: torch.Tensor,
    frame_db: np.ndarray,
    frame_dur: float,
    thresh: AdaptiveThresholds,
    phrase: InputPhrase,
    dictionary: dict[str, int],
    win_start_s: float,
    win_end_s: float,
) -> list[dict[str, object]]:
    """Run CTC Viterbi forced alignment inside [win_start_s, win_end_s] with adaptive gating."""
    f_start = max(0, int(win_start_s / frame_dur))
    f_end = min(emission.shape[1], max(f_start + 10, int(win_end_s / frame_dur)))
    sub_em = emission[:, f_start:f_end, :].clone()
    sub_db = frame_db[f_start:f_end]

    # Track-adaptive silence suppression: force Viterbi to stay on <blank> in silent frames
    silent_mask = torch.from_numpy(sub_db < thresh.silence_db).to(sub_em.device)
    if silent_mask.any():
        sub_em[0, silent_mask, 1:] -= 12.0

    char_entries = phrase_to_mms_char_entries(phrase.text, dictionary)
    flat_targets: list[int] = []
    for _, _, tok_ids in char_entries:
        flat_targets.extend(tok_ids)

    if not flat_targets:
        return []

    targets = torch.tensor([flat_targets], dtype=torch.int32, device=sub_em.device)
    if sub_em.shape[1] < targets.shape[1]:
        dur = max(0.08, (win_end_s - win_start_s) / len(char_entries))
        return [
            {"text": ch, "pinyin": py, "start": round(win_start_s + i * dur, 3), "end": round(win_start_s + (i + 1) * dur, 3)}
            for i, (ch, py, _) in enumerate(char_entries)
        ]

    aligned_tokens, _ = torchaudio.functional.forced_align(sub_em, targets, blank=0)
    token_spans = torchaudio.functional.merge_tokens(aligned_tokens[0], torch.ones_like(aligned_tokens[0], dtype=torch.float32))

    span_idx = 0
    results: list[dict[str, object]] = []
    for ch, py, tok_ids in char_entries:
        if not tok_ids:
            prev_end = float(results[-1]["end"]) if results else win_start_s
            results.append({"text": ch, "pinyin": "", "start": round(prev_end, 3), "end": round(prev_end + 0.04, 3)})
            continue

        count = len(tok_ids)
        char_spans = token_spans[span_idx:span_idx + count]
        span_idx += count
        s_frame = f_start + char_spans[0].start
        e_frame = f_start + char_spans[-1].end
        t_s = s_frame * frame_dur
        t_e = max(t_s + 0.06, e_frame * frame_dur)
        results.append({"text": ch, "pinyin": py, "start": round(t_s, 3), "end": round(t_e, 3)})

    # Refinement 1: Snap first voiced char onset out of any silent valley
    voiced_indices = [idx for idx, it in enumerate(results) if it["text"] not in PUNCT_SET]
    if voiced_indices:
        first_item = results[voiced_indices[0]]
        i0 = max(0, int(float(first_item["start"]) / frame_dur))
        i1 = min(len(frame_db), int(float(first_item["end"]) / frame_dur))
        for k in range(i0, i1):
            if frame_db[k] >= thresh.onset_db:
                snapped = round(k * frame_dur, 3)
                if snapped > float(first_item["start"]) and snapped < float(first_item["end"]) - 0.04:
                    first_item["start"] = snapped
                break

    # Refinement 2: Continuous Onset-to-Next-Onset extension (preserve only real breath gaps >= 0.42s)
    for pos in range(len(voiced_indices) - 1):
        cur_item = results[voiced_indices[pos]]
        nxt_item = results[voiced_indices[pos + 1]]
        cur_s = float(cur_item["start"])
        cur_e = float(cur_item["end"])
        nxt_s = float(nxt_item["start"])

        if nxt_s <= cur_e:
            cur_item["end"] = round(max(cur_s + 0.06, nxt_s), 3)
            continue

        gap = nxt_s - cur_e
        if gap < 0.42:
            cur_item["end"] = round(nxt_s, 3)
        else:
            g0 = max(0, int(cur_e / frame_dur))
            g1 = min(len(frame_db), int(nxt_s / frame_dur))
            silent_frames = int(np.sum(frame_db[g0:g1] < thresh.breath_db)) if g1 > g0 else 0
            if silent_frames * frame_dur >= 0.32:
                sil_rel = np.where(frame_db[g0:g1] < thresh.breath_db)[0]
                if len(sil_rel) > 0:
                    cur_item["end"] = round((g0 + int(sil_rel[0])) * frame_dur, 3)
            else:
                cur_item["end"] = round(nxt_s, 3)

    # Refinement 3: Extend final character through its natural vocal release
    if voiced_indices:
        last_item = results[voiced_indices[-1]]
        l_e = float(last_item["end"])
        g0 = max(0, int(l_e / frame_dur))
        g1 = min(len(frame_db), int(min(win_end_s, l_e + 0.65) / frame_dur))
        if g1 > g0:
            ext_frame = g0
            sil_run = 0
            for k in range(g0, g1):
                if frame_db[k] < thresh.silence_db:
                    sil_run += 1
                    if sil_run >= 3:
                        break
                else:
                    sil_run = 0
                    ext_frame = k + 1
            if ext_frame > g0:
                last_item["end"] = round(max(l_e, ext_frame * frame_dur), 3)

    # Refinement 4: Trim only true prolonged leading/trailing silence (>= 0.25s) inside extra-long tokens (> 1.2s)
    for idx in voiced_indices:
        item = results[idx]
        t_s = float(item["start"])
        t_e = float(item["end"])
        if t_e - t_s > 1.20:
            i0 = max(0, int(t_s / frame_dur))
            i1 = min(len(frame_db), int(t_e / frame_dur))
            voiced = np.where(frame_db[i0:i1] >= thresh.silence_db)[0]
            if len(voiced) > 2:
                lead_sil_s = int(voiced[0]) * frame_dur
                trail_sil_s = ((i1 - i0 - 1) - int(voiced[-1])) * frame_dur
                new_s = (i0 + int(voiced[0])) * frame_dur if lead_sil_s >= 0.25 else t_s
                new_e = (i0 + int(voiced[-1]) + 1) * frame_dur if trail_sil_s >= 0.25 else t_e
                if new_e > new_s + 0.12:
                    item["start"] = round(new_s, 3)
                    item["end"] = round(new_e, 3)

    # Refinement 5: Global proportional floor projection per contiguous legato run
    if voiced_indices:
        cur_run: list[dict[str, object]] = [results[voiced_indices[0]]]
        for pos in range(1, len(voiced_indices)):
            prev_it = cur_run[-1]
            cur_it = results[voiced_indices[pos]]
            if float(cur_it["start"]) - float(prev_it["end"]) <= 0.03:
                cur_run.append(cur_it)
            else:
                _redistribute_legato_run(cur_run)
                cur_run = [cur_it]
        _redistribute_legato_run(cur_run)

    return results


def _detect_vad_islands(frame_db: np.ndarray, frame_dur: float, silence_db: float, audio_dur: float) -> list[tuple[float, float]]:
    """Detect contiguous active vocal islands in vocal.wav to skip instrumental interludes."""
    active = frame_db >= silence_db
    islands: list[tuple[float, float]] = []
    in_seg = False
    seg_start = 0.0

    for idx, is_act in enumerate(active):
        t = idx * frame_dur
        if is_act and not in_seg:
            in_seg = True
            seg_start = t
        elif not is_act and in_seg:
            if t - seg_start >= 0.30:
                islands.append((seg_start, t))
            in_seg = False
    if in_seg:
        islands.append((seg_start, audio_dur))

    # Merge islands separated by < 1.2s
    merged: list[tuple[float, float]] = []
    for s, e in islands:
        if merged and s - merged[-1][1] < 1.2:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged if merged else [(0.0, audio_dur)]


def align_chinese_project(
    project_dir: Path,
    *,
    vocal_wav_path: Path | None = None,
    output_json_path: Path | None = None,
    device: str = "auto",
) -> Path:
    """Run full windowed MMS_FA Chinese forced alignment for a song project."""
    vocal_path = vocal_wav_path or (project_dir / "01_audio" / "vocal.wav")
    if not vocal_path.is_file():
        raise FileNotFoundError(f"Vocal stem not found at '{vocal_path}'.")

    lyrics_dir = project_dir / "02_lyrics"
    out_json = output_json_path or (lyrics_dir / "aligned_full.json")

    _, model, dictionary = get_cached_zh_aligner(device=device)
    model_device = next(model.parameters()).device

    waveform_16k, audio_dur = load_audio_mono_16k(vocal_path)
    phrases = load_zh_phrases(lyrics_dir, audio_dur)

    with torch.inference_mode():
        emission, _ = model(waveform_16k.to(model_device))
        emission = torch.log_softmax(emission, dim=-1)

    num_frames = emission.shape[1]
    frame_dur = audio_dur / float(num_frames)
    frame_db = compute_frame_db(waveform_16k, frame_dur)
    thresh = compute_adaptive_thresholds(frame_db)

    has_all_windows = all(p.win_start is not None and p.win_end is not None for p in phrases)
    aligned_lines: list[dict[str, object]] = []

    if has_all_windows:
        for p in phrases:
            assert p.win_start is not None and p.win_end is not None
            tokens = _align_window(emission, frame_db, frame_dur, thresh, p, dictionary, p.win_start, p.win_end)
            if tokens:
                aligned_lines.append({
                    "index": p.index,
                    "raw_text": p.text,
                    "start": tokens[0]["start"],
                    "end": tokens[-1]["end"],
                    "tokens": tokens,
                })
    else:
        # VAD-island segmented alignment when no LRC timestamps exist (skips instrumental interludes)
        islands = _detect_vad_islands(frame_db, frame_dur, thresh.silence_db, audio_dur)
        total_island_dur = sum(e - s for s, e in islands)
        total_chars = max(1, sum(len(p.text) for p in phrases))

        phrase_cursor = 0
        for isl_idx, (isl_s, isl_e) in enumerate(islands):
            if phrase_cursor >= len(phrases):
                break
            isl_share = (isl_e - isl_s) / max(0.1, total_island_dur)
            target_chars = max(1, int(round(total_chars * isl_share)))

            isl_phrases: list[InputPhrase] = []
            acc_chars = 0
            while phrase_cursor < len(phrases):
                p = phrases[phrase_cursor]
                isl_phrases.append(p)
                acc_chars += len(p.text)
                phrase_cursor += 1
                if isl_idx < len(islands) - 1 and acc_chars >= target_chars:
                    break

            merged_text = "".join(p.text for p in isl_phrases)
            merged_p = InputPhrase(index=isl_idx, text=merged_text, win_start=isl_s, win_end=isl_e)
            flat_tokens = _align_window(emission, frame_db, frame_dur, thresh, merged_p, dictionary, isl_s, isl_e)

            tok_cursor = 0
            for p in isl_phrases:
                cnt = len(p.text)
                sub_toks = flat_tokens[tok_cursor:tok_cursor + cnt]
                tok_cursor += cnt
                if sub_toks:
                    aligned_lines.append({
                        "index": p.index,
                        "raw_text": p.text,
                        "start": sub_toks[0]["start"],
                        "end": sub_toks[-1]["end"],
                        "tokens": sub_toks,
                    })

    payload = {
        "project": project_dir.name,
        "language": "zh",
        "aligner": "MMS_FA_ZH_V2",
        "adaptive_thresholds": {
            "silence_db": round(thresh.silence_db, 2),
            "onset_db": round(thresh.onset_db, 2),
            "breath_db": round(thresh.breath_db, 2),
        },
        "audio_duration": round(audio_dur, 3),
        "lines": aligned_lines,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[zh_aligner] Aligned {len(aligned_lines)} Chinese phrases (adaptive silence={thresh.silence_db:.1f}dB) -> {out_json}")
    return out_json


def main() -> int:
    """CLI entry point for zh_aligner."""
    parser = argparse.ArgumentParser(description="Chinese acoustic forced alignment via MMS_FA.")
    parser.add_argument("project_dir", help="Path to song project directory.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Torch device.")
    args = parser.parse_args()

    align_chinese_project(Path(args.project_dir).resolve(), device=args.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
