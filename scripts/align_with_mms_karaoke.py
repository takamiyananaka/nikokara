#!/usr/bin/env python3
"""Acoustic forced alignment engine using open-source MMS Karaoke Wav2Vec2 CTC.

Adopts the community-standard architecture from Japan7/yohane and WhisperX:
- Model: NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn (fine-tuned on Japanese singing voice)
- Acoustic Alignment: torchaudio Wav2Vec2 CTC Viterbi forced alignment per line segment
- Syllable Mapping: Continuous mora transition timing with zero heuristic stacking
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

# Windows environment configuration to prevent DLL OOM and tqdm progress issues
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TQDM_DISABLE"] = "1"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy.io import wavfile
import torch
from torchaudio.functional import resample, merge_tokens
from torchaudio.pipelines._wav2vec2 import aligner
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from scripts.mono_lyrics_db import BACKING_LYRICS, MONO_LYRICS

LOCAL_MODEL_SNAPSHOT = Path(
    "C:/Users/cy/.cache/huggingface/hub/models--NextFire--mms-300m-ForcedAligner-karaoke-ja-Latn/snapshots/2ab2b5f46539ee284703c281f286b01d2410ee12"
)

KANA_TO_ROMAJI = {
    # Gojuon
    "あ": "a", "い": "i", "う": "u", "え": "e", "お": "o",
    "か": "ka", "き": "ki", "く": "ku", "け": "ke", "こ": "ko",
    "さ": "sa", "し": "shi", "す": "su", "せ": "se", "そ": "so",
    "た": "ta", "ち": "chi", "つ": "tsu", "て": "te", "と": "to",
    "な": "na", "に": "ni", "ぬ": "nu", "ね": "ne", "の": "no",
    "は": "ha", "ひ": "hi", "ふ": "fu", "へ": "he", "ほ": "ho",
    "ま": "ma", "み": "mi", "む": "mu", "め": "me", "も": "mo",
    "や": "ya", "ゆ": "yu", "よ": "yo",
    "ら": "ra", "り": "ri", "る": "ru", "れ": "re", "ろ": "ro",
    "わ": "wa", "を": "o", "ん": "n",
    # Dakuon & Handakuon
    "が": "ga", "ぎ": "gi", "ぐ": "gu", "げ": "ge", "ご": "go",
    "ざ": "za", "じ": "ji", "ず": "zu", "ぜ": "ze", "ぞ": "zo",
    "だ": "da", "ぢ": "ji", "づ": "zu", "で": "de", "ど": "do",
    "ば": "ba", "び": "bi", "ぶ": "bu", "べ": "be", "ぼ": "bo",
    "ぱ": "pa", "ぴ": "pi", "ぷ": "pu", "ぺ": "pe", "ぽ": "po",
    # Youon (compound kana)
    "きゃ": "kya", "きゅ": "kyu", "きょ": "kyo",
    "しゃ": "sha", "しゅ": "shu", "しょ": "sho",
    "ちゃ": "cha", "ちゅ": "chu", "ちょ": "cho",
    "にゃ": "nya", "にゅ": "nyu", "にょ": "nyo",
    "ひゃ": "hya", "ひゅ": "hyu", "ひょ": "hyo",
    "みゃ": "mya", "みゅ": "myu", "みょ": "myo",
    "りゃ": "rya", "りゅ": "ryu", "りょ": "ryo",
    "ぎゃ": "gya", "ぎゅ": "gyu", "ぎょ": "gyo",
    "じゃ": "ja", "じゅ": "ju", "じょ": "jo",
    "びゃ": "bya", "びゅ": "byu", "びょ": "byo",
    "ぴゃ": "pya", "ぴゅ": "pyu", "ぴょ": "pyo",
    # Special / Small
    "ぁ": "a", "ぃ": "i", "ぅ": "u", "ぇ": "e", "ぉ": "o",
    "っ": "t",
    "ー": "-",
}


def katakana_to_hiragana(text: str) -> str:
    """Convert Katakana characters to Hiragana."""
    res = []
    for c in text:
        code = ord(c)
        if 0x30A1 <= code <= 0x30F6:
            res.append(chr(code - 0x60))
        else:
            res.append(c)
    return "".join(res)


def token_to_romaji(text: str, ruby: str | None) -> str:
    """Convert a lyric token (kanji with ruby or standalone kana) to romaji syllables."""
    s = katakana_to_hiragana(ruby if ruby else text)
    res = []
    i = 0
    n = len(s)
    while i < n:
        if i + 1 < n and s[i:i+2] in KANA_TO_ROMAJI:
            res.append(KANA_TO_ROMAJI[s[i:i+2]])
            i += 2
        elif s[i] in KANA_TO_ROMAJI:
            res.append(KANA_TO_ROMAJI[s[i]])
            i += 1
        elif s[i] in "()（） ":
            i += 1
        else:
            i += 1
    return "".join(res)


def count_moras(text: str, ruby: str | None) -> int:
    """Count number of Japanese phonemic moras for a token."""
    s = katakana_to_hiragana(ruby if ruby else text)
    count = 0
    small_kana = set("ぁぃぅぇぉゃゅょゎ")
    for c in s:
        if c in "()（） ":
            continue
        if c not in small_kana:
            count += 1
    return max(1, count)


def regularize_line_timings(
    raw_onsets: list[float],
    raw_ends: list[float],
    last_raw_end: float,
    token_moras: list[int] | None = None,
    base_min_dur: float = 0.12,
    mora_min_dur: float = 0.10,
    breath_thresh: float = 0.20,
) -> list[tuple[float, float, float]]:
    """Regularize intra-line token timings for smooth KTV karaoke wipes.

    Guarantees:
    1. First syllable onset is preserved.
    2. Every syllable has duration >= mora-aware minimum (max(base_min_dur, moras * mora_min_dur)).
    3. Syllable i ends exactly when syllable i+1 begins within continuous singing.
    4. Breath gaps (> breath_thresh) cleanly release syllable i without swallowing silence.
    5. Two-pass duration borrowing operates within continuous singing chunks and never crosses breath gaps.
    """
    n = len(raw_onsets)
    if n == 0:
        return []

    if token_moras is None or len(token_moras) != n:
        min_durs = [base_min_dur] * n
    else:
        min_durs = [max(base_min_dur, m * mora_min_dur) for m in token_moras]

    if n == 1:
        st = raw_onsets[0]
        dur = max(min_durs[0], last_raw_end - st)
        en = st + dur
        return [(round(st, 3), round(en, 3), round(dur, 3))]

    # 1. Identify segments split by breath gaps
    split_indices = []
    for i in range(n - 1):
        clean_end_cand = max(raw_onsets[i] + min_durs[i], raw_ends[i])
        gap = raw_onsets[i + 1] - clean_end_cand
        if gap > breath_thresh:
            split_indices.append(i)

    segments = []
    prev_idx = 0
    for split_idx in split_indices:
        segments.append((prev_idx, split_idx))
        prev_idx = split_idx + 1
    segments.append((prev_idx, n - 1))

    result = []
    for p, q in segments:
        m = q - p + 1
        seg_start = raw_onsets[p]
        seg_min_durs = [min_durs[p + j] for j in range(m)]
        if q == n - 1:
            seg_end = last_raw_end
        else:
            clean_release = max(raw_onsets[q] + seg_min_durs[-1], raw_ends[q] + 0.05)
            seg_end = min(raw_onsets[q + 1] - 0.05, clean_release)

        total_dur = max(sum(seg_min_durs), seg_end - seg_start)
        seg_end = seg_start + total_dur

        seg_starts = [raw_onsets[p + j] for j in range(m)]
        seg_ends = seg_starts[1:] + [seg_end]
        durs = [max(0.01, seg_ends[j] - seg_starts[j]) for j in range(m)]

        # Forward pass: borrow from earlier long syllables
        for j in range(m):
            req_dur = seg_min_durs[j]
            if durs[j] < req_dur:
                deficit = req_dur - durs[j]
                for k in range(j - 1, -1, -1):
                    spare = durs[k] - seg_min_durs[k]
                    if spare > 0:
                        borrow = min(deficit, spare)
                        durs[k] -= borrow
                        deficit -= borrow
                        durs[j] += borrow
                        if deficit <= 0:
                            break

        # Backward pass: borrow from future long syllables
        for j in range(m - 1, -1, -1):
            req_dur = seg_min_durs[j]
            if durs[j] < req_dur:
                deficit = req_dur - durs[j]
                for k in range(j + 1, m):
                    spare = durs[k] - seg_min_durs[k]
                    if spare > 0:
                        borrow = min(deficit, spare)
                        durs[k] -= borrow
                        deficit -= borrow
                        durs[j] += borrow
                        if deficit <= 0:
                            break

        for j in range(m):
            durs[j] = max(durs[j], seg_min_durs[j])

        curr = seg_start
        for j in range(m):
            st = round(curr, 3)
            en = round(curr + durs[j], 3)
            dur = round(en - st, 3)
            result.append((st, en, dur))
            curr = en

    return result


def track_trailing_decay(
    audio: np.ndarray,
    sr: int,
    token_start: float,
    raw_end: float,
    max_search_end: float,
    win_dur: float = 0.040,
    hop_dur: float = 0.010,
    drop_db: float = 14.0,
    noise_floor_db: float = -36.0,
    confirm_dur: float = 0.080,
) -> float:
    """Track acoustic vocal energy decay to naturally extend trailing vowels.

    Complies with nikokara standards:
    - 40ms rolling window, 10ms hop
    - -14dB drop from peak or -36dB noise floor
    - 80ms confirmation window

    Args:
        audio: 1D mono audio waveform as float32 numpy array.
        sr: Audio sample rate in Hz (16000).
        token_start: Physical onset timestamp of trailing token in seconds.
        raw_end: Raw CTC acoustic end timestamp of trailing token in seconds.
        max_search_end: Strict right search bound (next line onset - 0.08s).
        win_dur: Rolling RMS window duration in seconds.
        hop_dur: Hop duration in seconds.
        drop_db: Energy drop threshold from peak in dB.
        noise_floor_db: Noise floor threshold in dBFS.
        confirm_dur: Confirmation duration in seconds.

    Returns:
        float: Confirmed vocal release timestamp in seconds.
    """
    win_len = int(win_dur * sr)
    hop_len = int(hop_dur * sr)
    confirm_frames = int(round(confirm_dur / hop_dur))
    noise_floor_rms = 10.0 ** (noise_floor_db / 20.0)
    drop_ratio = 10.0 ** (-drop_db / 20.0)

    s_start = max(0, int(token_start * sr))
    s_raw_end = max(s_start, int(raw_end * sr))
    s_max = min(len(audio) - win_len, int(max_search_end * sr))

    if s_max <= s_raw_end:
        return float(min(max_search_end, max(raw_end, raw_end)))

    # Measure initial peak RMS in the active token region
    peak_rms = 1e-6
    for s in range(s_start, min(s_max, s_raw_end + int(0.3 * sr)), hop_len):
        chunk = audio[s : s + win_len]
        r = float(np.sqrt(np.mean(chunk**2)))
        if r > peak_rms:
            peak_rms = r

    thresh_rms = max(noise_floor_rms, peak_rms * drop_ratio)

    consecutive_low = 0
    first_low_time: float | None = None
    decay_time: float | None = None

    for s in range(s_raw_end, s_max, hop_len):
        t_cur = s / sr
        chunk = audio[s : s + win_len]
        r = float(np.sqrt(np.mean(chunk**2)))

        # Update peak RMS if singer swells louder before decaying
        if consecutive_low == 0 and r > peak_rms:
            peak_rms = r
            thresh_rms = max(noise_floor_rms, peak_rms * drop_ratio)

        if r <= thresh_rms:
            if consecutive_low == 0:
                first_low_time = t_cur
            consecutive_low += 1
            if consecutive_low >= confirm_frames:
                decay_time = first_low_time
                break
        else:
            consecutive_low = 0
            first_low_time = None

    if decay_time is None:
        decay_time = first_low_time if first_low_time is not None else max_search_end

    return float(min(max_search_end, max(raw_end, decay_time)))


def align_all_lines(
    vocal_wav_path: Path,
    output_json_path: Path,
) -> dict:
    """Run segment-by-segment MMS Karaoke CTC forced alignment across all lines.

    Two-Pass Multi-Track Architecture:
    - Pass 1: Unified Event Timeline & Decoupled lookback (t_win_start = max(0.0, t_ref - 0.50))
      with generous acoustic envelope ($D_env_max$) to prevent cross-track acoustic slice bleed
      and premature line cutoff. Extracts raw acoustic onsets and ends for all vocal tracks.
    - Pass 2: Trailing vowel acoustic energy decay tracking bounded by subsequent lead/backing
      onsets and track-specific trailing limits, followed by mora-aware two-pass duration borrowing
      regularization to eliminate crushed tokens.

    Args:
        vocal_wav_path: Path to Demucs vocal stem wav.
        output_json_path: Path to output aligned_full.json.

    Returns:
        Dictionary containing aligned lead, backing, and composite line dictionaries.
    """
    print(f"Loading MMS Karaoke CTC model from {LOCAL_MODEL_SNAPSHOT}...")
    processor = Wav2Vec2Processor.from_pretrained(str(LOCAL_MODEL_SNAPSHOT), local_files_only=True)
    model = Wav2Vec2ForCTC.from_pretrained(str(LOCAL_MODEL_SNAPSHOT), local_files_only=True)
    model.eval()

    blank = model.config.pad_token_id
    tokenizer = processor.tokenizer
    target_sr = processor.feature_extractor.sampling_rate

    print(f"Loading vocal audio from {vocal_wav_path}...")
    sr, audio_data = wavfile.read(str(vocal_wav_path))
    if audio_data.dtype == np.int16:
        waveform = torch.from_numpy(audio_data.astype(np.float32) / 32768.0)
    elif audio_data.dtype == np.int32:
        waveform = torch.from_numpy(audio_data.astype(np.float32) / 2147483648.0)
    else:
        waveform = torch.from_numpy(audio_data.astype(np.float32))

    if waveform.ndim == 2:
        waveform = waveform.T.mean(0)
    else:
        waveform = waveform.squeeze()

    if sr != target_sr:
        print(f"Resampling audio from {sr}Hz to {target_sr}Hz...")
        waveform = resample(waveform.unsqueeze(0), sr, target_sr).squeeze(0)
        sr = target_sr

    total_duration_s = waveform.shape[0] / sr
    print(f"Vocal stem loaded: {total_duration_s:.2f}s ({waveform.shape[0]} samples)")

    # Construct unified chronological event timeline across all tracks
    all_events: list[dict] = []
    for idx, (t_ref, raw_text, tokens_def) in enumerate(MONO_LYRICS):
        all_events.append({
            "track_type": "lead",
            "lead_idx": idx,
            "line_index": idx + 1,
            "t_ref": t_ref,
            "raw_text": raw_text,
            "tokens_def": tokens_def,
        })
    for b_idx, (parent_line_idx, t_ref, raw_text, tokens_def) in enumerate(BACKING_LYRICS):
        all_events.append({
            "track_type": "backing",
            "backing_idx": b_idx,
            "line_index": b_idx + 1,
            "parent_line_index": parent_line_idx,
            "t_ref": t_ref,
            "raw_text": raw_text,
            "tokens_def": tokens_def,
        })
    all_events.sort(key=lambda e: e["t_ref"])

    # -------------------------------------------------------------
    # Pass 1 (Lead Lines): Extract raw CTC acoustic onsets and ends
    # Decouple t_win_start = max(0.0, t_ref - 0.50) to protect CNN receptive field
    # -------------------------------------------------------------
    print("Pass 1: Extracting raw CTC acoustic onsets and ends for Lead lines...")
    pass1_lead: list[dict] = []

    for idx, (t_ref, raw_text, tokens_def) in enumerate(MONO_LYRICS):
        # Prepare tokens for this line
        line_tokens_info = []
        char_token_seqs = []
        for char_text, ruby in tokens_def:
            is_punct = char_text in "()（） "
            r = token_to_romaji(char_text, ruby) if not is_punct else ""
            tok_seq = tokenizer.encode(r, add_special_tokens=False) if r else []
            moras = count_moras(char_text, ruby) if not is_punct else 0
            line_tokens_info.append({
                "text": char_text,
                "ruby": ruby if ruby else "",
                "romaji": r,
                "is_punct": is_punct,
                "moras": moras,
                "token_seq": tok_seq,
            })
            if tok_seq:
                char_token_seqs.append(tok_seq)

        flat_tokens = [t for seq in char_token_seqs for t in seq]

        # Generous Acoustic Envelope & Event Boundary Decoupling for Lead lines
        t_win_start = max(0.0, t_ref - 0.50)
        moras_in_line = sum(tok["moras"] for tok in line_tokens_info if not tok["is_punct"])
        d_env_max = min(16.0, max(12.0, moras_in_line * 0.85 + 5.0))
        t_env_limit = t_ref + d_env_max

        subsequent_leads = [ev for ev in all_events if ev["track_type"] == "lead" and ev["t_ref"] > t_ref]
        bound_lead = subsequent_leads[0]["t_ref"] - 0.05 if subsequent_leads else total_duration_s

        inter_backings = [
            ev for ev in all_events
            if ev["track_type"] == "backing" and t_ref < ev["t_ref"] < (subsequent_leads[0]["t_ref"] if subsequent_leads else total_duration_s)
        ]
        if inter_backings:
            first_b = inter_backings[0]
            if first_b["t_ref"] >= t_ref + 2.0:
                bound_backing = first_b["t_ref"] - 0.05
            else:
                bound_backing = bound_lead
        else:
            bound_backing = total_duration_s

        t_win_end = min(total_duration_s, t_env_limit, bound_lead, bound_backing)

        s0 = int(t_win_start * sr)
        s1 = int(t_win_end * sr)
        slice_wav = waveform[s0:s1]

        # Run CTC inference on line segment
        inputs = processor(audio=slice_wav.numpy(), sampling_rate=sr, return_tensors="pt")
        with torch.inference_mode():
            outputs = model(**inputs)
            emission = torch.nn.functional.log_softmax(outputs.logits, dim=-1)

        aligned_tokens, scores = aligner._align_emission_and_tokens(
            emission[0], flat_tokens, blank=blank
        )
        spans = merge_tokens(aligned_tokens, scores, blank=blank)

        num_frames = emission.size(1)
        ratio = slice_wav.size(0) / num_frames

        # Extract raw onsets and ends
        cursor = 0
        raw_onsets = []
        raw_ends = []
        for tok in line_tokens_info:
            if tok["is_punct"] or not tok["token_seq"]:
                continue
            c_spans = spans[cursor : cursor + len(tok["token_seq"])]
            cursor += len(tok["token_seq"])
            c_start = t_win_start + (ratio * c_spans[0].start) / sr
            c_end = t_win_start + (ratio * c_spans[-1].end) / sr
            raw_onsets.append(c_start)
            raw_ends.append(c_end)

        pass1_lead.append({
            "line_index": idx + 1,
            "t_ref": t_ref,
            "raw_text": raw_text,
            "line_tokens_info": line_tokens_info,
            "raw_onsets": raw_onsets,
            "raw_ends": raw_ends,
        })

    # -------------------------------------------------------------
    # Pass 1 (Backing Lines): Extract raw CTC acoustic onsets and ends
    # -------------------------------------------------------------
    print("Pass 1: Extracting raw CTC acoustic onsets and ends for Backing lines...")
    pass1_backing: list[dict] = []
    for b_idx, (parent_line_idx, t_ref, raw_text, tokens_def) in enumerate(BACKING_LYRICS):
        line_tokens_info = []
        char_token_seqs = []
        for char_text, ruby in tokens_def:
            is_punct = char_text in "()（） "
            r = token_to_romaji(char_text, ruby) if not is_punct else ""
            tok_seq = tokenizer.encode(r, add_special_tokens=False) if r else []
            moras = count_moras(char_text, ruby) if not is_punct else 0
            line_tokens_info.append({
                "text": char_text,
                "ruby": ruby if ruby else "",
                "romaji": r,
                "is_punct": is_punct,
                "moras": moras,
                "token_seq": tok_seq,
            })
            if tok_seq:
                char_token_seqs.append(tok_seq)

        flat_tokens = [t for seq in char_token_seqs for t in seq]

        t_win_start = max(0.0, t_ref - 0.50)
        moras_in_line = sum(tok["moras"] for tok in line_tokens_info if not tok["is_punct"])
        d_env_max = min(16.0, max(6.0, moras_in_line * 0.85 + 5.0))
        t_env_limit = t_ref + d_env_max

        subsequent_leads = [ev for ev in all_events if ev["track_type"] == "lead" and ev["t_ref"] > t_ref]
        lead_bound = subsequent_leads[0]["t_ref"] + 0.60 if subsequent_leads else total_duration_s

        subsequent_backings = [ev for ev in all_events if ev["track_type"] == "backing" and ev["t_ref"] > t_ref]
        backing_bound = subsequent_backings[0]["t_ref"] if subsequent_backings else total_duration_s

        t_win_end = min(total_duration_s, t_env_limit, lead_bound, backing_bound)
        slice_end = min(total_duration_s, lead_bound, backing_bound, t_win_end + 0.40)

        s0 = int(t_win_start * sr)
        s1 = int(slice_end * sr)
        slice_wav = waveform[s0:s1]

        inputs = processor(audio=slice_wav.numpy(), sampling_rate=sr, return_tensors="pt")
        with torch.inference_mode():
            outputs = model(**inputs)
            emission = torch.nn.functional.log_softmax(outputs.logits, dim=-1)

        aligned_tokens, scores = aligner._align_emission_and_tokens(
            emission[0], flat_tokens, blank=blank
        )
        spans = merge_tokens(aligned_tokens, scores, blank=blank)
        num_frames = emission.size(1)
        ratio = slice_wav.size(0) / num_frames

        cursor = 0
        raw_onsets = []
        raw_ends = []
        for tok in line_tokens_info:
            if tok["is_punct"] or not tok["token_seq"]:
                continue
            c_spans = spans[cursor : cursor + len(tok["token_seq"])]
            cursor += len(tok["token_seq"])
            c_start = t_win_start + (ratio * c_spans[0].start) / sr
            c_end = t_win_start + (ratio * c_spans[-1].end) / sr
            raw_onsets.append(c_start)
            raw_ends.append(c_end)

        pass1_backing.append({
            "line_index": b_idx + 1,
            "parent_line_index": parent_line_idx,
            "t_ref": t_ref,
            "raw_text": raw_text,
            "line_tokens_info": line_tokens_info,
            "raw_onsets": raw_onsets,
            "raw_ends": raw_ends,
        })

    # -------------------------------------------------------------
    # Pass 2 (Lead Lines): Trailing decay tracking and gap-aware regularization
    # -------------------------------------------------------------
    print("Pass 2: Trailing decay tracking and gap-aware duration regularization for Lead lines...")
    aligned_lines: list[dict] = []
    total_lines = len(pass1_lead)
    audio_np = waveform.numpy()

    for idx in range(total_lines):
        p1 = pass1_lead[idx]
        t_ref = p1["t_ref"]
        raw_text = p1["raw_text"]
        line_tokens_info = p1["line_tokens_info"]
        raw_onsets = list(p1["raw_onsets"])
        raw_ends = list(p1["raw_ends"])

        # 1. Next Lead line onset - 0.08s
        if idx + 1 < total_lines:
            bound_lead = pass1_lead[idx + 1]["raw_onsets"][0] - 0.08
            next_lead_ref = pass1_lead[idx + 1]["t_ref"]
        else:
            bound_lead = total_duration_s
            next_lead_ref = float("inf")

        # 2. Intermediate Backing line bound: Backing's raw_onsets[0] - 0.05
        intermediate_backings = [
            pb for pb in pass1_backing
            if p1["t_ref"] < pb["t_ref"] < next_lead_ref
        ]
        if intermediate_backings:
            bound_backing = min(pb["raw_onsets"][0] for pb in intermediate_backings) - 0.05
        else:
            bound_backing = total_duration_s

        # 3. raw_onsets[-1] + 3.5
        bound_trail = raw_onsets[-1] + 3.5

        max_search_end = min(total_duration_s, bound_lead, bound_backing, bound_trail)

        # Track trailing decay for the last singing token
        if max_search_end > raw_ends[-1]:
            last_raw_end = track_trailing_decay(
                audio_np,
                sr,
                token_start=raw_onsets[-1],
                raw_end=raw_ends[-1],
                max_search_end=max_search_end,
            )
        else:
            last_raw_end = max_search_end

        singing_moras = [tok["moras"] for tok in line_tokens_info if not tok["is_punct"]]
        last_min_dur = max(0.12, (singing_moras[-1] if singing_moras else 1) * 0.10)
        last_raw_end = max(raw_onsets[-1] + last_min_dur, last_raw_end)
        last_raw_end = min(max_search_end, last_raw_end)

        # Ensure raw_onsets do not overshoot last_raw_end
        if raw_onsets[-1] > last_raw_end - last_min_dur:
            raw_onsets[-1] = last_raw_end - last_min_dur
            for k in range(len(raw_onsets) - 2, -1, -1):
                k_min = max(0.12, singing_moras[k] * 0.10)
                if raw_onsets[k] > raw_onsets[k + 1] - k_min:
                    raw_onsets[k] = raw_onsets[k + 1] - k_min

        # Regularize intra-line timing
        regularized = regularize_line_timings(
            raw_onsets,
            raw_ends,
            last_raw_end,
            token_moras=singing_moras,
            base_min_dur=0.12,
            mora_min_dur=0.10,
            breath_thresh=0.20,
        )

        # Construct final tokens with punctuation
        final_tokens = []
        reg_it = iter(regularized)
        for tok in line_tokens_info:
            if tok["is_punct"]:
                prev_end = final_tokens[-1]["abs_end"] if final_tokens else round(t_ref, 3)
                final_tokens.append({
                    "text": tok["text"],
                    "ruby": "",
                    "is_punct": True,
                    "abs_start": prev_end,
                    "abs_end": prev_end,
                    "duration": 0.0,
                    "moras": 0,
                })
            else:
                st, en, dur = next(reg_it)
                final_tokens.append({
                    "text": tok["text"],
                    "ruby": tok["ruby"],
                    "is_punct": False,
                    "abs_start": st,
                    "abs_end": en,
                    "duration": dur,
                    "moras": tok["moras"],
                })

        non_punct = [t for t in final_tokens if not t["is_punct"]]
        line_onset = non_punct[0]["abs_start"] if non_punct else t_ref
        line_release = non_punct[-1]["abs_end"] if non_punct else t_ref + 2.0
        line_dur = round(line_release - line_onset, 3)

        aligned_lines.append({
            "line_index": idx + 1,
            "track_type": "lead",
            "raw_text": raw_text,
            "t_lrc": round(t_ref, 3),
            "t_acoustic_onset": round(line_onset, 3),
            "line_onset": round(line_onset, 3),
            "line_release": round(line_release, 3),
            "duration": line_dur,
            "tokens": final_tokens,
            "status": "success",
        })

    # -------------------------------------------------------------
    # Pass 2 (Backing Lines): Trailing decay tracking and gap-aware regularization
    # -------------------------------------------------------------
    print("Pass 2: Backing Vocals trailing decay tracking and regularization...")
    backing_aligned_lines: list[dict] = []
    for b_idx in range(len(pass1_backing)):
        p1 = pass1_backing[b_idx]
        t_ref = p1["t_ref"]
        raw_text = p1["raw_text"]
        parent_idx = p1["parent_line_index"]
        line_tokens_info = p1["line_tokens_info"]
        raw_onsets = list(p1["raw_onsets"])
        raw_ends = list(p1["raw_ends"])

        # 1. Next Lead line onset bounding (aware of concurrent/overlapping backing vocals)
        subsequent_leads = [
            pl for pl in pass1_lead
            if pl["t_ref"] > p1["t_ref"]
        ]
        if subsequent_leads:
            next_lead_onset = subsequent_leads[0]["raw_onsets"][0]
            if next_lead_onset < raw_ends[-1]:
                bound_lead = max(raw_ends[-1], next_lead_onset + 0.60)
            else:
                bound_lead = next_lead_onset - 0.05
        else:
            bound_lead = total_duration_s

        # 2. Next Backing line's raw_onsets[0] - 0.05
        subsequent_backings = [
            pb for pb in pass1_backing
            if pb["t_ref"] > p1["t_ref"]
        ]
        if subsequent_backings:
            bound_backing = subsequent_backings[0]["raw_onsets"][0] - 0.05
        else:
            bound_backing = total_duration_s

        # 3. raw_onsets[-1] + 1.8 (backing vocal trailing notes are short!)
        bound_trail = raw_onsets[-1] + 1.8

        max_search_end = min(total_duration_s, bound_lead, bound_backing, bound_trail)

        if max_search_end > raw_ends[-1]:
            last_raw_end = track_trailing_decay(
                audio_np,
                sr,
                token_start=raw_onsets[-1],
                raw_end=raw_ends[-1],
                max_search_end=max_search_end,
            )
        else:
            last_raw_end = max_search_end

        singing_moras = [tok["moras"] for tok in line_tokens_info if not tok["is_punct"]]
        last_min_dur = max(0.12, (singing_moras[-1] if singing_moras else 1) * 0.10)
        last_raw_end = max(raw_onsets[-1] + last_min_dur, last_raw_end)
        last_raw_end = min(max_search_end, last_raw_end)

        if raw_onsets[-1] > last_raw_end - last_min_dur:
            raw_onsets[-1] = last_raw_end - last_min_dur
            for k in range(len(raw_onsets) - 2, -1, -1):
                k_min = max(0.12, singing_moras[k] * 0.10)
                if raw_onsets[k] > raw_onsets[k + 1] - k_min:
                    raw_onsets[k] = raw_onsets[k + 1] - k_min

        regularized = regularize_line_timings(
            raw_onsets,
            raw_ends,
            last_raw_end,
            token_moras=singing_moras,
            base_min_dur=0.12,
            mora_min_dur=0.10,
            breath_thresh=0.20,
        )

        final_tokens = []
        reg_it = iter(regularized)
        for tok in line_tokens_info:
            if tok["is_punct"]:
                prev_end = final_tokens[-1]["abs_end"] if final_tokens else round(t_ref, 3)
                final_tokens.append({
                    "text": tok["text"],
                    "ruby": "",
                    "is_punct": True,
                    "abs_start": prev_end,
                    "abs_end": prev_end,
                    "duration": 0.0,
                    "moras": 0,
                })
            else:
                st, en, dur = next(reg_it)
                final_tokens.append({
                    "text": tok["text"],
                    "ruby": tok["ruby"],
                    "is_punct": False,
                    "abs_start": st,
                    "abs_end": en,
                    "duration": dur,
                    "moras": tok["moras"],
                })

        non_punct = [t for t in final_tokens if not t["is_punct"]]
        line_onset = non_punct[0]["abs_start"] if non_punct else t_ref
        line_release = non_punct[-1]["abs_end"] if non_punct else t_ref + 2.0
        line_dur = round(line_release - line_onset, 3)

        backing_aligned_lines.append({
            "line_index": b_idx + 1,
            "parent_line_index": parent_idx,
            "track_type": "backing",
            "raw_text": raw_text,
            "t_lrc": round(t_ref, 3),
            "t_acoustic_onset": round(line_onset, 3),
            "line_onset": round(line_onset, 3),
            "line_release": round(line_release, 3),
            "duration": line_dur,
            "tokens": final_tokens,
            "status": "success",
        })

    output_data = {
        "lead_lines": aligned_lines,
        "backing_lines": backing_aligned_lines,
        "lines": aligned_lines + backing_aligned_lines,
    }

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with output_json_path.open("w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(
        f"\nAlignment complete! Successfully aligned {len(aligned_lines)} lead lines "
        f"and {len(backing_aligned_lines)} backing lines to {output_json_path}"
    )
    return output_data


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="MMS Karaoke CTC forced alignment engine.")
    parser.add_argument(
        "--vocal",
        type=Path,
        default=Path("projects/<song_slug>/01_audio/vocal.wav"),
        help="Path to clean vocal.wav stem",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("projects/<song_slug>/02_lyrics/aligned_full.json"),
        help="Path to output aligned_full.json",
    )
    args = parser.parse_args()

    align_all_lines(args.vocal, args.output)


if __name__ == "__main__":
    main()
