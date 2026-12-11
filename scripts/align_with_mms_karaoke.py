#!/usr/bin/env python3
"""Acoustic forced alignment engine using open-source MMS Karaoke Wav2Vec2 CTC.

Adopts the community-standard architecture from Japan7/yohane and WhisperX:
- Model: NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn (fine-tuned on Japanese singing voice)
- Acoustic Alignment: torchaudio Wav2Vec2 CTC Viterbi forced alignment on continuous emission slices
- Syllable Mapping: Continuous mora transition timing with zero heuristic stacking
- Macro-Chunk Global Emission Slicing (1 forward pass per interlude chunk, zero boundary pinning)
- Universal G2P Phonetic Normalization (particles へ -> e, は -> wa)
- CTC Posterior & Acoustic Hybrid Trailing Release Tracking (Anti-Reverb Bleed)
- Mora-Aware Capping & Intra-Line Silence Detection (Anti-Bloat & Anti-Fracture)
- Strict Multi-Track Acoustic Boundaries (Anti-Collision)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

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

from scripts.env_utils import get_aligner_model_path
from scripts.en_g2p import english_phonetic_units, is_ascii_word, unit_count

PUNCT_CHARS = set("()（）『』「」【】［］[],. \t\r\n\u3000、。！？!?…―—;:-~～♪ｗ")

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
    "ゃ": "ya", "ゅ": "yu", "ょ": "yo", "ゎ": "wa",
    "っ": "t",
    "ー": "u",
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


def split_kana_into_moras(kana: str) -> list[str]:
    """Split Hiragana/Katakana string into linguistic phonological moras.

    Standards:
    - Regular kana (あ, か, ろ...) = 1 mora
    - Sokuon (っ, ッ), Hatsuon (ん, ン), Chouon (ー) = 1 mora
    - Small kana / Youon (ゃ, ゅ, ょ, ぁ, ぃ, ぅ, ぇ, ぉ, ゎ and katakana variants) merge with preceding kana into 1 mora
      e.g. 'きょう' -> ['きょ', 'う']
           'ちゅう' -> ['ちゅ', 'う']
           'こころ' -> ['こ', 'こ', 'ろ']
    """
    if not kana:
        return []
    moras: list[str] = []
    small_kana = set("ぁぃぅぇぉゃゅょゎァィゥェォャュョヮ")
    for c in kana:
        if c in small_kana and moras:
            moras[-1] += c
        elif c in PUNCT_CHARS:
            continue
        else:
            moras.append(c)
    return moras if moras else [kana]


def token_to_romaji(text: str, ruby: str | None, is_line_initial: bool = False) -> str:
    """Convert a lyric token to romaji syllables with universal Japanese G2P normalization.

    Rules:
    - Explicit ruby takes absolute precedence:
      - ruby == 'え' -> 'e', ruby == 'へ' -> 'he'
      - ruby == 'わ' -> 'wa', ruby == 'は' -> 'ha'
    - Unannotated particle defaults with linguistic boundary safety:
      - Line-initial tokens: Japanese sentences never start with grammatical particles「へ」or「は」;
        unannotated line-initial「へ」defaults to 'he' (e.g. 部屋),「は」defaults to 'ha' (e.g. 花, 春).
      - Mid/Post-phrase unannotated tokens:
        - text == 'へ' and (ruby is None or ruby == '') -> 'e' (grammatical directional particle)
        - text == 'は' and (ruby is None or ruby == '') -> 'wa' (grammatical topic marker particle)
    """
    if ruby == "え":
        return "e"
    if ruby == "へ":
        return "he"
    if ruby == "わ":
        return "wa"
    if ruby == "は":
        return "ha"

    if text == "へ" and (ruby is None or ruby == ""):
        return "he" if is_line_initial else "e"
    if text == "は" and (ruby is None or ruby == ""):
        return "ha" if is_line_initial else "wa"

    s = katakana_to_hiragana(ruby if ruby else text)
    res = []
    i = 0
    n = len(s)
    while i < n:
        if i + 1 < n and s[i : i + 2] in KANA_TO_ROMAJI:
            res.append(KANA_TO_ROMAJI[s[i : i + 2]])
            i += 2
        elif s[i] == "ー":
            last_v = None
            for prev_str in reversed(res):
                for ch in reversed(prev_str):
                    if ch in "aiueo":
                        last_v = ch
                        break
                if last_v is not None:
                    break
            res.append(last_v if last_v is not None else "u")
            i += 1
        elif s[i] in KANA_TO_ROMAJI:
            res.append(KANA_TO_ROMAJI[s[i]])
            i += 1
        elif s[i] in PUNCT_CHARS:
            i += 1
        elif s[i].isascii() and s[i].isalpha():
            res.append(s[i].lower())
            i += 1
        else:
            i += 1
    return "".join(res)


def count_moras(text: str, ruby: str | None) -> int:
    """Count number of Japanese phonemic moras or English syllables for a token."""
    if ruby:
        s = katakana_to_hiragana(ruby)
    else:
        stripped = text.strip()
        if stripped and all(c.isascii() and (c.isalpha() or c in "'-") for c in stripped):
            return unit_count(stripped)
        s = katakana_to_hiragana(text)
    count = 0
    small_kana = set("ぁぃぅぇぉゃゅょゎ")
    for c in s:
        if c in PUNCT_CHARS:
            continue
        if c not in small_kana:
            count += 1
    return max(1, count)


def get_mora_cap(moras: int) -> float:
    """Get maximum allowed duration for a token based on mora count.

    Standards:
    - 1-mora <= 1.70s
    - 2-mora <= 2.20s
    - Any token <= 3.00s (hard cap)
    """
    if moras == 1:
        return 1.70
    elif moras == 2:
        return 2.20
    return 3.00


def is_kanji(char: str) -> bool:
    """Check if character is Kanji."""
    return bool(char and "\u4e00" <= char <= "\u9fff")


def is_hiragana(char: str) -> bool:
    """Check if character is Hiragana."""
    return bool(char and "\u3040" <= char <= "\u309f")


def is_intra_word_pair(t1_text: str, t2_text: str) -> bool:
    """Check if pair is intra-word (Kanji stem + Okurigana or Kanji compound)."""
    k1 = is_kanji(t1_text)
    k2 = is_kanji(t2_text)
    h2 = is_hiragana(t2_text)
    return k1 and (h2 or k2)


def detect_silence_gap(
    audio: np.ndarray,
    sr: int,
    t_start: float,
    t_end: float,
    silence_thresh_db: float = -34.0,
    min_silence_dur: float = 0.20,
    win_dur: float = 0.040,
    hop_dur: float = 0.010,
) -> tuple[bool, float | None]:
    """Check if audio waveform drops below silence threshold for at least min_silence_dur.

    Args:
        audio: 1D audio waveform.
        sr: Sample rate in Hz.
        t_start: Start timestamp to search in seconds.
        t_end: End timestamp to search in seconds.
        silence_thresh_db: Silence threshold in dBFS (default -34.0).
        min_silence_dur: Minimum duration of consecutive silence in seconds (default 0.20).
        win_dur: Window duration in seconds.
        hop_dur: Hop duration in seconds.

    Returns:
        tuple[bool, float | None]: (has_silence, decay_boundary_time)
    """
    if t_end <= t_start + min_silence_dur:
        return False, None

    win_len = int(win_dur * sr)
    hop_len = int(hop_dur * sr)
    min_silence_frames = int(round(min_silence_dur / hop_dur))
    thresh_rms = 10.0 ** (silence_thresh_db / 20.0)

    s0 = max(0, int(t_start * sr))
    s1 = min(len(audio) - win_len, int(t_end * sr))

    consecutive_low = 0
    decay_time = None

    for s in range(s0, s1, hop_len):
        chunk = audio[s : s + win_len]
        r = float(np.sqrt(np.mean(chunk**2)))
        if r <= thresh_rms:
            if consecutive_low == 0:
                decay_time = s / sr
            consecutive_low += 1
            if consecutive_low >= min_silence_frames:
                return True, decay_time
        else:
            consecutive_low = 0
            decay_time = None

    return False, None


def detect_rearticulation_valley(
    audio: np.ndarray,
    sr: int,
    t_start: float,
    t_end: float,
    rel_dip_db: float = -10.0,
    min_valley_dur: float = 0.30,
    win_dur: float = 0.040,
    hop_dur: float = 0.010,
) -> tuple[float, float] | None:
    """Detect a sustained intra-token re-articulation valley (dip-relative).

    Singers sometimes fully stop phonating between moras of a sustained
    line-final token (a true breath/re-articulation pause) whose RMS valley
    floor may stay shallower than the absolute -34 dBFS silence gate on
    reverb-heavy or bleed-contaminated stems. Such a valley is detected with a
    dip-relative criterion (energy collapsing >= |rel_dip_db| below the
    token's own near-peak level), mirroring the CI token-groundedness
    dead-zone standard so the engine and the gate can never disagree.

    Args:
        audio: 1D audio waveform.
        sr: Sample rate in Hz.
        t_start: Token span start in seconds.
        t_end: Token span end in seconds.
        rel_dip_db: Relative dip depth in dB below the token 90th-percentile
            envelope level (default -10.0, matching CI dead-zone criteria).
        min_valley_dur: Minimum contiguous valley duration in seconds
            (default 0.30, safely below the CI 0.35s dead-zone violation line).
        win_dur: RMS window duration in seconds.
        hop_dur: RMS hop duration in seconds.

    Returns:
        tuple[float, float] | None: (valley_start, reattack_time) in seconds
        when a genuine re-articulation valley exists (>=3 voiced frames after
        the valley), otherwise None.
    """
    if t_end <= t_start + min_valley_dur:
        return None

    win_len = int(win_dur * sr)
    hop_len = int(hop_dur * sr)
    s0 = max(0, int(t_start * sr))
    s1 = min(len(audio) - win_len, int(t_end * sr))
    if s1 <= s0:
        return None

    frames = list(range(s0, s1, hop_len))
    if len(frames) < 8:
        return None
    env = np.empty(len(frames), dtype=np.float64)
    for fi, s in enumerate(frames):
        chunk = audio[s : s + win_len]
        env[fi] = 20.0 * np.log10(float(np.sqrt(np.mean(chunk**2))) + 1e-12)

    thresh = float(np.percentile(env, 90)) + rel_dip_db
    dead = env <= thresh

    # Trailing frames after the last voiced frame are legitimate release
    # decay (exempt per acoustic release policy); only INTERNAL dead air can
    # anchor a re-articulation split. Skip 2 head/tail transition frames.
    core = dead[2:-2] if len(dead) > 4 else dead
    voiced_idx = np.where(~core)[0]
    if len(voiced_idx) < 3:
        return None
    last_voiced = voiced_idx[-1]
    internal = dead[: last_voiced + 1]

    min_frames = int(round(min_valley_dur / hop_dur))
    best_start, best_len, run_start, run_len = -1, 0, -1, 0
    for fi, d in enumerate(internal):
        if d:
            if run_len == 0:
                run_start = fi
            run_len += 1
            if run_len > best_len:
                best_start, best_len = run_start, run_len
        else:
            run_len = 0
    if best_len < min_frames or best_start < 2:
        return None

    valley_start = t_start + (best_start * hop_dur)
    reattack = t_start + ((best_start + best_len) * hop_dur)
    # Require genuine re-articulation: >=3 voiced frames after the valley.
    tail_voiced = (~dead[best_start + best_len :]).sum()
    if tail_voiced < 3:
        return None
    return valley_start, reattack


def find_voice_onset(
    audio: np.ndarray,
    sr: int,
    t_search_start: float,
    t_ref: float,
    thresh_db: float = -42.0,
    win_dur: float = 0.040,
    hop_dur: float = 0.010,
    confirm_dur: float = 0.030,
) -> float | None:
    """Find voice onset timestamp before or around t_ref in audio waveform."""
    win_len = int(win_dur * sr)
    hop_len = int(hop_dur * sr)
    confirm_frames = int(round(confirm_dur / hop_dur))
    thresh_rms = 10.0 ** (thresh_db / 20.0)

    s_start = max(0, int(t_search_start * sr))
    s_end = min(len(audio) - win_len, int((t_ref + 0.50) * sr))

    consec = 0
    first_time = None
    for s in range(s_start, s_end, hop_len):
        chunk = audio[s : s + win_len]
        r = float(np.sqrt(np.mean(chunk**2)))
        if r >= thresh_rms:
            if consec == 0:
                first_time = s / sr
            consec += 1
            if consec >= confirm_frames:
                return first_time
        else:
            consec = 0
            first_time = None
    return None


def track_trailing_decay(
    audio: np.ndarray,
    sr: int,
    token_start: float,
    raw_end: float,
    max_search_end: float,
    moras: int = 1,
    win_dur: float = 0.040,
    hop_dur: float = 0.010,
    drop_db: float = 14.0,
    noise_floor_db: float = -34.0,
    confirm_dur: float = 0.080,
    chunk_emission: torch.Tensor | None = None,
    chunk_wav_start: float = 0.0,
    ratio: float = 320.0,
    primary_token_id: int | None = None,
    blank_id: int | None = None,
    is_line_final: bool = False,
    token_ids: list[int] | None = None,
) -> float:
    """Track acoustic vocal energy decay and CTC posterior probabilities to naturally extend trailing vowels.

    Complies with nikokara standards:
    - 40ms rolling window, 10ms hop
    - -14dB drop from peak or -34dBFS noise floor
    - CTC posterior tracking: P(y_t = c) < 0.15 and P(y_t = blank) > 0.70
    - 80ms confirmation window with vocal resumption check to prevent cutting off vocal dips
    - Capped by mora limits (intra-line: 1-mora <= 1.70s, 2-mora <= 2.20s; line-final: up to 6.00s natural release)
    - Fallback extension clamped to min(0.60, moras * 0.25) when ambiguous
    """
    if is_line_final:
        # Unproven extension stays bounded by the mora-physiological ceiling;
        # the 6.00s artistic-sustain ceiling only applies while dual evidence
        # (sustained RMS + CTC token posterior) keeps validating the trail.
        hard_cap = 6.00
    else:
        hard_cap = get_mora_cap(moras)
    physio_end = token_start + get_mora_cap(moras)
    max_allowed = min(max_search_end, token_start + hard_cap)

    win_len = int(win_dur * sr)
    hop_len = int(hop_dur * sr)
    confirm_frames = int(round(confirm_dur / hop_dur))
    noise_floor_rms = 10.0 ** (noise_floor_db / 20.0)
    drop_ratio = 10.0 ** (-drop_db / 20.0)

    s_start = max(0, int(token_start * sr))
    s_search_start = max(s_start, int((token_start + 0.125) * sr))
    s_raw_end = max(s_start, int(raw_end * sr))
    s_max = min(len(audio) - win_len, int(max_allowed * sr))

    if s_max <= s_search_start:
        return float(min(max_allowed, max(token_start + 0.125, raw_end)))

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
    # CTC posterior evidence clock: genuine held vowels keep the token's own
    # phoneme probability alive in SUSTAINED runs (measured 0.12-0.9 held for
    # hundreds of ms), while backing bleed flickers frame-to-frame (1-3 frames
    # per token). A qualified evidence refresh therefore requires p >= 0.10
    # sustained >= 80 ms over the token's phoneme set.
    posterior_support_thresh = 0.10
    evidence_run_min = 0.08
    evidence_window = 0.80
    evidence_grace = 0.15
    evidence_run_s = 0.0
    last_evidence_end = token_start
    ev_token_ids = token_ids if token_ids else (
        [primary_token_id] if primary_token_id is not None else None
    )

    for s in range(s_search_start, s_max, hop_len):
        t_cur = s / sr
        chunk = audio[s : s + win_len]
        r = float(np.sqrt(np.mean(chunk**2)))

        if consecutive_low == 0 and r > peak_rms:
            peak_rms = r
            thresh_rms = max(noise_floor_rms, peak_rms * drop_ratio)

        rms_released = (r <= thresh_rms)

        posterior_released = False
        if chunk_emission is not None and ev_token_ids and blank_id is not None:
            f = int((t_cur - chunk_wav_start) * sr / ratio)
            if 0 <= f < chunk_emission.size(0):
                p_c = max(
                    math.exp(float(chunk_emission[f, tid])) for tid in ev_token_ids
                )
                p_blank = math.exp(float(chunk_emission[f, blank_id]))
                if p_c >= posterior_support_thresh:
                    evidence_run_s += hop_dur
                    if evidence_run_s >= evidence_run_min:
                        last_evidence_end = t_cur
                else:
                    evidence_run_s = 0.0
                if p_c < 0.15 and p_blank > 0.70:
                    posterior_released = True
        else:
            evidence_run_s = 0.0

        if is_line_final:
            # Beyond the mora-physiological ceiling the trail must keep
            # re-validating sustained CTC token support: RMS alone cannot
            # separate a genuine held vowel from backing-instrument bleed,
            # and an interlude's first phrase gap can masquerade as decay.
            if (
                t_cur > physio_end
                and chunk_emission is not None
                and ev_token_ids
                and t_cur - last_evidence_end >= evidence_window
            ):
                decay_time = last_evidence_end + evidence_grace
                break
            is_release = rms_released
        else:
            if s < s_raw_end:
                is_release = rms_released
            else:
                is_release = posterior_released or rms_released

        if is_release:
            if consecutive_low == 0:
                first_low_time = t_cur
            consecutive_low += 1
            if consecutive_low >= confirm_frames:
                # Check for vocal resumption ahead within max 0.35s
                resumed = False
                resumption_limit = min(s_max, s + int(0.35 * sr))
                for s_ahead in range(s + hop_len, resumption_limit, hop_len):
                    chunk_ahead = audio[s_ahead : s_ahead + win_len]
                    if float(np.sqrt(np.mean(chunk_ahead**2))) > thresh_rms:
                        resumed = True
                        break
                if not resumed:
                    decay_time = first_low_time
                    break
        else:
            consecutive_low = 0
            first_low_time = None

    if decay_time is None:
        fallback_ext = min(0.60, moras * 0.25)
        decay_time = first_low_time if first_low_time is not None else (raw_end + fallback_ext)

    return float(min(max_allowed, max(token_start + 0.125, decay_time)))


def _frame_token_evidence(
    chunk_emission: torch.Tensor,
    chunk_wav_start: float,
    ratio: float,
    sr: int,
    t_lo: float,
    t_hi: float,
    token_ids: list[int],
    blank_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Per-frame token-set evidence over [t_lo, t_hi].

    Returns:
        tuple: (times, set_sum, blank_prob, hop_s) where set_sum is the SUM of
        phoneme probabilities of the token's CTC label set per frame
        (AGENTS.md line-final evidence standard uses set membership mass),
        blank_prob the blank probability per frame.
    """
    f_lo = max(0, int((t_lo - chunk_wav_start) * sr / ratio))
    f_hi = min(int(chunk_emission.size(0)), int((t_hi - chunk_wav_start) * sr / ratio) + 1)
    hop = ratio / sr
    if f_hi <= f_lo or not token_ids:
        return np.zeros(0), np.zeros(0), np.zeros(0), hop
    em = chunk_emission[f_lo:f_hi]
    ids = [i for i in token_ids if 0 <= i < em.size(1)]
    if not ids:
        return np.zeros(0), np.zeros(0), np.zeros(0), hop
    set_sum = em[:, ids].exp().sum(dim=1)
    blank_p = em[:, blank_id].exp() if 0 <= blank_id < em.size(1) else torch.zeros_like(set_sum)
    times = chunk_wav_start + (np.arange(f_lo, f_hi) * hop)
    return times, set_sum.cpu().numpy(), blank_p.cpu().numpy(), hop


def _longest_evidence_run(
    times: np.ndarray,
    good: np.ndarray,
    max_bridge_s: float,
) -> tuple[float, float] | None:
    """Longest [start, end] span of ``good`` frames bridging gaps <= max_bridge_s."""
    idx = np.where(good)[0]
    if len(idx) == 0:
        return None
    hop = float(times[1] - times[0]) if len(times) > 1 else 0.0
    best_start_i = int(idx[0])
    best_end_i = int(idx[0])
    cur_start_i = int(idx[0])
    prev_i = int(idx[0])
    for k in idx[1:]:
        if times[k] - times[prev_i] > max_bridge_s + 1e-9:
            if k - cur_start_i > best_end_i - best_start_i:
                best_start_i, best_end_i = cur_start_i, prev_i
            cur_start_i = int(k)
        prev_i = int(k)
    if prev_i - cur_start_i > best_end_i - best_start_i:
        best_start_i, best_end_i = cur_start_i, prev_i
    return float(times[best_start_i]), float(times[best_end_i] + hop)


def pass2_point5_acoustic_rearbitration(
    regularized: list[tuple[float, float, float]],
    singing_tokens: list[dict[str, Any]],
    audio: np.ndarray,
    sr: int,
    chunk_emission: torch.Tensor | None,
    chunk_wav_start: float,
    ratio: float,
    blank_id: int,
    next_lead_onset: float,
    t_ref: float,
) -> tuple[list[tuple[float, float, float]], list[dict[str, Any]]]:
    """Pass 2.5: phoneme-posterior boundary re-arbitration on regulated spans.

    Three universal defect classes the Viterbi + duration regularization can
    produce even on a globally optimal path, each fixed at the acoustic
    evidence level (MMS phoneme posteriors; AGENTS.md "人声归属争议必须以
    MMS 音素后验逐帧仲裁为准"):

    A. Long-sustain line-final triples (e.g. つ/か/ら holds): cap-shedding
       distributes the sustain evenly, but the singer's phoneme transitions
       sit elsewhere. Each internal boundary in a flagged final region
       (last-3 span >= 2.5s) is re-anchored from per-token evidence runs;
       when a CTC-blank-dominant no-vocal gap separates the two runs, the
       gap is kept honestly and recorded for the CI fracture exemption.

    B. Line-final token re-anchor + soft-tail release: soft-sung tails fail
       the single-phoneme P >= 0.10 gate of the Pass-2 release extension, so
       the wipe completes seconds before the singer stops. The final token
       is re-anchored at its longest set-evidence run (sum >= 0.08, blank
       < 0.70, gaps <= 0.15s bridged) and extended while dual evidence
       (set mass + non-dominant blank + voiced RMS) persists — the blank
       gate keeps the historical anti-bleed guarantee (Demucs bleed carries
       energy but zero token mass).

    C. Harmony-echo onset latch: layered self-harmony can sing the line's
       opening word before the lead voice, and the Viterbi latches the first
       token onto the echo (degenerate first-mora span). When the first
       token is degenerate or the raw onset sits far from the LRC anchor,
       the onset is re-anchored at the first sustained strong set-evidence
       run of the first token.

    Args:
        regularized: Regulated (start, end, dur) tuples for singing tokens.
        singing_tokens: Non-punct token dicts (need ``token_seq``, ``raw_mora_spans``).
        audio: Vocal waveform for the RMS release gate.
        sr: Sample rate.
        chunk_emission: Macro-chunk log-softmax emission matrix.
        chunk_wav_start: Chunk audio start time in seconds.
        ratio: Samples per emission frame.
        blank_id: CTC blank label id.
        next_lead_onset: Hard cap (next lead onset) for release extension.
        t_ref: LRC anchor of this line.

    Returns:
        tuple: (re-arbitrated (start, end, dur) tuples, recorded acoustic gaps).
    """
    reg = [list(t) for t in regularized]
    n = len(reg)
    acoustic_gaps: list[dict[str, Any]] = []
    if n == 0 or chunk_emission is None or ratio <= 0:
        return regularized, acoustic_gaps

    hop_hint = ratio / sr
    _dbg = os.environ.get("NIKOKARA_DEBUG_PASS25")

    def no_vocal_between(t0: float, t1: float, ids_a: list[int], ids_b: list[int]) -> bool:
        """True when BOTH token phoneme sets carry near-zero mass across the span.

        Loud instrumental bleed defeats absolute RMS gates while carrying
        near-zero probability mass for the surrounding tokens (the documented
        anti-bleed signature), so mass -- not RMS -- arbitrates no-vocal gaps.
        """
        _, s_a, _, _ = _frame_token_evidence(
            chunk_emission, chunk_wav_start, ratio, sr, t0, t1, ids_a, blank_id
        )
        _, s_b, _, _ = _frame_token_evidence(
            chunk_emission, chunk_wav_start, ratio, sr, t0, t1, ids_b, blank_id
        )
        if len(s_a) == 0 or len(s_b) == 0:
            return False
        quiet = (s_a < 0.08) & (s_b < 0.08)
        return float(np.mean(quiet)) >= 0.60

    # ---- A. Final-region boundary re-arbitration (evidence runs + honest gaps) ----
    if n >= 3:
        final_span = reg[-1][1] - reg[-3][0]
        if final_span >= 2.5:
            for i in range(n - 3, n - 1):
                b_cur = reg[i + 1][0]
                lo = max(reg[i][0] + 0.18, b_cur - 1.5)
                # The right token's span may itself be misallocated (that is
                # what this arbitration fixes), so its evidence window must
                # extend beyond the current span end AND beyond the next-next
                # token's START -- the boundary under repair cannot be searched
                # inside a window clipped by the very spans being corrected
                # (circular dependency: the ら onset being early-latched had
                # hidden the か burst evidence behind the window edge).
                _right_limit = (reg[i + 2][1] - 0.05) if i + 2 < n else (reg[i + 1][1] + 0.8)
                hi = min(_right_limit, b_cur + 2.5)
                if hi <= lo:
                    continue
                t_l, s_l, _, _ = _frame_token_evidence(
                    chunk_emission, chunk_wav_start, ratio, sr, lo, hi,
                    singing_tokens[i]["token_seq"], blank_id,
                )
                t_r, s_r, b_r, _ = _frame_token_evidence(
                    chunk_emission, chunk_wav_start, ratio, sr, lo, hi,
                    singing_tokens[i + 1]["token_seq"], blank_id,
                )
                if len(t_l) == 0 or len(t_r) == 0:
                    continue
                n_l = max(1, len(singing_tokens[i]["token_seq"]))
                n_r = max(1, len(singing_tokens[i + 1]["token_seq"]))
                good_l = s_l / n_l >= 0.08
                good_r = (s_r / n_r >= 0.08) & (b_r < 0.70)
                run_l = _longest_evidence_run(t_l, good_l, max_bridge_s=0.15)
                run_r = _longest_evidence_run(t_r, good_r, max_bridge_s=0.15)
                if run_r is None:
                    if _dbg:
                        _n_r = max(1, len(singing_tokens[i + 1]["token_seq"]))
                        print(f"[P25A] t_ref={t_ref:.2f} i={i} run_r=None ids={singing_tokens[i + 1]['token_seq']} "
                              f"n={len(singing_tokens[i + 1]['token_seq'])} "
                              f"mean_max={float(np.max(s_r / _n_r)):.3f} mean_argmax_t={t_r[int(np.argmax(s_r / _n_r))]:.2f} "
                              f"blank_at_max={float(b_r[int(np.argmax(s_r / _n_r))]):.3f} window=[{lo:.2f},{hi:.2f}]")
                    continue
                right_start = run_r[0]
                if _dbg:
                    print(f"[P25A] t_ref={t_ref:.2f} i={i} '{singing_tokens[i]['text']}'|'{singing_tokens[i + 1]['text']}' "
                          f"run_l={run_l} run_r={run_r} gap={None if run_l is None else round(right_start - run_l[1], 2)}")
                if run_l is not None and right_start - run_l[1] > 0.40:
                    # Honest no-vocal gap between the two evidence runs.
                    gap_lo, gap_hi = run_l[1], right_start
                    left_cap = get_mora_cap(singing_tokens[i]["moras"])
                    needs_split = gap_hi - gap_lo > 0.40 and (
                        no_vocal_between(
                            gap_lo, gap_hi,
                            singing_tokens[i]["token_seq"], singing_tokens[i + 1]["token_seq"],
                        )
                        or (gap_hi - reg[i][0]) > left_cap
                    )
                    if needs_split:
                        # Anchor the left release at the RMS valley ONSET
                        # (decay boundary), not at the left evidence end:
                        # unvoiced frication / soft tails carry zero phoneme
                        # mass but are still audibly sung (user-verified:
                        # "还在唱tsu的时候ka已经跑完了").
                        valley = detect_rearticulation_valley(
                            audio, sr, gap_lo, min(gap_hi, gap_lo + 2.0),
                            rel_dip_db=-14.0, min_valley_dur=0.12,
                        )
                        if valley is not None and valley[0] < gap_hi:
                            gap_lo = max(gap_lo, valley[0])
                        if abs(reg[i][1] - gap_lo) > 0.02:
                            reg[i][1] = round(gap_lo, 3)
                            reg[i][2] = round(reg[i][1] - reg[i][0], 3)
                        if reg[i + 1][0] < gap_hi:
                            reg[i + 1][0] = round(gap_hi, 3)
                            # The split must not starve the right token below a
                            # perceptible wipe: give it twice the codified floor
                            # (2 x max(0.125, moras x 0.10)), cascading into the
                            # next token's start when spans collide.
                            _r_min_end = reg[i + 1][0] + 2.0 * max(
                                0.125, singing_tokens[i + 1]["moras"] * 0.10
                            )
                            if reg[i + 1][1] < _r_min_end:
                                reg[i + 1][1] = round(_r_min_end, 3)
                                if i + 2 < n and reg[i + 2][0] < reg[i + 1][1]:
                                    reg[i + 2][0] = reg[i + 1][1]
                            reg[i + 1][2] = round(reg[i + 1][1] - reg[i + 1][0], 3)
                        acoustic_gaps.append({
                            "start": round(gap_lo, 3),
                            "end": round(gap_hi, 3),
                            "kind": "ctc_blank_dominant",
                        })
                        if _dbg:
                            print(f"[P25A] t_ref={t_ref:.2f} gap {gap_lo:.2f}->{gap_hi:.2f} "
                                  f"between '{singing_tokens[i]['text']}'|'{singing_tokens[i + 1]['text']}'")
                    continue
                # Crossover mode: re-anchor at the RIGHT token's strong
                # unique-phoneme onset. Dominance flickers where neighboring
                # moras share vowels (か/ら share /a/: both sides carry
                # identical a-mass through inter-vowel sustains), so the
                # boundary anchors where the right token's DISTINCTIVE
                # consonant mass (P >= 0.15) first sustains >= 0.15s.
                shared = set(singing_tokens[i]["token_seq"]) & set(singing_tokens[i + 1]["token_seq"])
                right_u = [x for x in singing_tokens[i + 1]["token_seq"] if x not in shared]
                if not right_u:
                    continue
                t_ru, s_ru, b_ru, _ = _frame_token_evidence(
                    chunk_emission, chunk_wav_start, ratio, sr, lo, hi, right_u, blank_id,
                )
                if len(t_ru) == 0:
                    continue
                good_ru = (s_ru >= 0.15) & (b_ru < 0.70)
                strong_r = _longest_evidence_run(t_ru, good_ru, max_bridge_s=0.10)
                if strong_r is None:
                    continue
                new_b = strong_r[0]
                if abs(new_b - b_cur) > 0.35:
                    new_b = min(new_b, reg[i][1] + 1.5)
                    new_b = max(new_b, reg[i][0] + 0.10)
                    new_b = min(new_b, reg[i + 1][1] + 0.30)
                    if abs(new_b - b_cur) > 0.35:
                        reg[i][1] = round(new_b, 3)
                        reg[i][2] = round(reg[i][1] - reg[i][0], 3)
                        reg[i + 1][0] = round(new_b, 3)
                        # Ensure right token has at least 2 x floor duration,
                        # cascading into the next token's start if needed
                        _r_min = reg[i + 1][0] + 2.0 * max(
                            0.125, singing_tokens[i + 1]["moras"] * 0.10
                        )
                        if reg[i + 1][1] < _r_min:
                            reg[i + 1][1] = round(_r_min, 3)
                            if i + 2 < n and reg[i + 2][0] < reg[i + 1][1]:
                                reg[i + 2][0] = reg[i + 1][1]
                                reg[i + 2][2] = round(reg[i + 2][1] - reg[i + 2][0], 3)
                        reg[i + 1][2] = round(reg[i + 1][1] - reg[i + 1][0], 3)

    # ---- B. Line-final token re-anchor + soft-tail release ----
    if n >= 1:
        last_ids = singing_tokens[-1]["token_seq"]
        prev_end = reg[-2][1] if n >= 2 else reg[-1][0]
        scan_lo = max(prev_end, reg[-1][0] - 0.5)
        scan_hi = min(next_lead_onset, reg[-1][0] + 6.5)
        if scan_hi > scan_lo:
            times, set_sum, blank_p, hop = _frame_token_evidence(
                chunk_emission, chunk_wav_start, ratio, sr, scan_lo, scan_hi,
                last_ids, blank_id,
            )
            if len(times) > 0:
                win_len = max(1, int(0.040 * sr))
                n_last_ids = max(1, len(last_ids))
                voiced = np.zeros(len(times), dtype=bool)
                for fi, t in enumerate(times):
                    s = int(t * sr)
                    if s + win_len > len(audio):
                        break
                    r = float(np.sqrt(np.mean(audio[s : s + win_len] ** 2)))
                    voiced[fi] = (20 * np.log10(r + 1e-9)) > -30.0
                # Extension evidence: the AGENTS.md line-final standard (set
                # membership mass P(y_t in seq) >= 0.10).
                good = (set_sum >= 0.10) & (blank_p < 0.70) & voiced
                # Span guard: mean per-phoneme mass (NOT raw sum) -- multi-
                # phoneme sets accumulate residual mass everywhere and must be
                # normalized for cross-token comparability.
                good_span = (set_sum / n_last_ids >= 0.08) & (blank_p < 0.70) & voiced
                run = _longest_evidence_run(times, good, max_bridge_s=0.15)
                if _dbg:
                    print(
                        f"[P25B] t_ref={t_ref:.2f} last='{singing_tokens[-1]['text']}' "
                        f"scan=[{scan_lo:.2f},{scan_hi:.2f}] nframes={len(times)} "
                        f"good={int(good.sum())}/{len(times)} run={run} "
                        f"cur=[{reg[-1][0]:.2f},{reg[-1][1]:.2f}] "
                        f"setsum_max={float(set_sum.max()):.3f} blank_min={float(blank_p.min()):.3f}"
                    )
                if run is not None:
                    r0, r1 = run
                    # Evidence quality INSIDE the current final-token span: a
                    # span that already sits on its own evidence must never be
                    # re-anchored onto a later foreign run (short promiscuous
                    # tokens like い light up inside the NEXT line's harmony).
                    span_mask = (times >= reg[-1][0]) & (times <= reg[-1][1])
                    span_good = bool(np.any(good_span & span_mask))
                    touches_current = r0 <= reg[-1][1] + 0.15
                    if not touches_current and span_good:
                        if _dbg:
                            print(f"[P25B] t_ref={t_ref:.2f} foreign run {r0:.2f}->{r1:.2f} "
                                  f"ignored (span already evidenced)")
                        run = None
                        r0 = r1 = 0.0
                    if run is not None and not touches_current and not span_good:
                        pass  # misplaced span: fall through to the re-anchor path below
                    ext_allowed = run is not None and (touches_current or (r0 - reg[-1][0] > 0.25 and not span_good))
                    if run is not None and r0 - reg[-1][0] > 0.25 and not span_good:
                        new_start = round(r0, 3)
                        if n >= 2:
                            min_prev = reg[-2][0] + 0.10
                            new_start = max(new_start, min_prev)
                        old_start = reg[-1][0]
                        reg[-1][0] = new_start
                        if n >= 2 and reg[-2][1] > new_start:
                            reg[-2][1] = new_start
                            reg[-2][2] = round(reg[-2][1] - reg[-2][0], 3)
                        exposed = new_start - (reg[-2][1] if n >= 2 else old_start)
                        if n >= 2 and exposed > 0.37:
                            if no_vocal_between(
                                reg[-2][1], new_start,
                                singing_tokens[-2]["token_seq"], singing_tokens[-1]["token_seq"],
                            ):
                                acoustic_gaps.append({
                                    "start": round(reg[-2][1], 3),
                                    "end": round(new_start, 3),
                                    "kind": "ctc_blank_dominant",
                                })
                            else:
                                reg[-2][1] = max(reg[-2][0] + 0.050, min(new_start, round(new_start - 0.35, 3)))
                                reg[-2][2] = round(reg[-2][1] - reg[-2][0], 3)
                        if _dbg:
                            print(f"[P25B] t_ref={t_ref:.2f} re-anchor last {old_start:.2f}->{new_start:.2f}")
                    ext_end = r1 if ext_allowed else reg[-1][1]
                    fail_start: float | None = None
                    for fi, t in enumerate(times):
                        if t < max(ext_end, reg[-1][0] + 0.10):
                            continue
                        if good[fi]:
                            ext_end = float(t + hop)
                            fail_start = None
                        else:
                            if fail_start is None:
                                fail_start = float(t)
                            if t - fail_start > 0.35:
                                break
                    ext_end = min(ext_end, next_lead_onset, reg[-1][0] + 6.0) if ext_allowed else reg[-1][1]
                    if ext_end - reg[-1][1] > 0.10:
                        if _dbg:
                            print(f"[P25B] t_ref={t_ref:.2f} extend last {reg[-1][1]:.2f}->{ext_end:.2f}")
                        reg[-1][1] = round(ext_end, 3)
                    # Mush-extension: heavily stylized line-final vowels can be
                    # acoustically UNATTRIBUTABLE (max phoneme probability near
                    # zero, token set mass ~0) while clearly voiced and NOT
                    # blank-dominant. That signature is distinct from the
                    # documented bleed case (blank > 0.70 = zero vocal mass),
                    # so a voiced non-blank-dominant mush tail extends the
                    # line-final release, bounded to +1.2s.
                    if ext_allowed:
                        mush_end = reg[-1][1]
                        m_fail: float | None = None
                        for fi, t in enumerate(times):
                            if t < max(mush_end, reg[-1][0] + 0.10):
                                continue
                            if t > next_lead_onset or t > reg[-1][0] + 6.0:
                                break
                            if voiced[fi] and blank_p[fi] < 0.50 and set_sum[fi] < 0.10:
                                mush_end = float(t + hop)
                                m_fail = None
                            else:
                                if m_fail is None:
                                    m_fail = float(t)
                                if t - m_fail > 0.35:
                                    break
                        mush_end = min(mush_end, next_lead_onset, reg[-1][0] + 6.0, reg[-1][1] + 1.2)
                        if mush_end - reg[-1][1] > 0.10:
                            if _dbg:
                                print(f"[P25B] t_ref={t_ref:.2f} mush-extend last {reg[-1][1]:.2f}->{mush_end:.2f}")
                            reg[-1][1] = round(mush_end, 3)
                    reg[-1][2] = round(reg[-1][1] - reg[-1][0], 3)

    # ---- C. Harmony-echo onset re-verification ----
    if n >= 2:
        first = singing_tokens[0]
        raw_moras = first.get("raw_mora_spans") or []
        first_mora_short = bool(raw_moras) and (raw_moras[0][1] - raw_moras[0][0]) < 0.08
        onset_far = abs(reg[0][0] - t_ref) > 0.6
        if (reg[0][1] - reg[0][0] >= 0.8 and first_mora_short) or onset_far:
            scan_hi = min(reg[0][0] + 2.5, t_ref + 1.5, reg[1][1])
            scan_lo = reg[0][0]
            if scan_hi > scan_lo + 0.3:
                times, set_mean, _, _ = _frame_token_evidence(
                    chunk_emission, chunk_wav_start, ratio, sr, scan_lo, scan_hi,
                    first["token_seq"], blank_id,
                )
                if len(times) > 0:
                    n_ids = max(1, len(first["token_seq"]))
                    first_id = first["token_seq"][0]
                    _, p_first, _, _ = _frame_token_evidence(
                        chunk_emission, chunk_wav_start, ratio, sr, scan_lo, scan_hi,
                        [first_id], blank_id,
                    )
                    # The onset consonant is the anti-echo signature: harmony
                    # echoes of neighboring syllables share vowels but not the
                    # leading consonant of this line's first token.
                    good = ((set_mean / n_ids) >= 0.15) & (p_first >= 0.25)
                    run = _longest_evidence_run(times, good, max_bridge_s=0.06)
                    if run is not None:
                        t_star = run[0]
                        req_min_span = sum(t.get("moras", 1) for t in singing_tokens) * 0.090
                        if t_star - reg[0][0] > 0.30 and (next_lead_onset - t_star >= req_min_span):
                            new_start = round(t_star, 3)
                            reg[0][0] = new_start
                            new_next = max(reg[1][0], round(new_start + 0.12, 3))
                            if new_next < reg[1][1]:
                                reg[1][0] = round(new_next, 3)
                                reg[1][2] = round(reg[1][1] - reg[1][0], 3)
                            reg[0][1] = round(max(new_start + 0.12, min(reg[0][1], new_next - 0.02)), 3)
                            # The old first-token end often predates the true
                            # onset (inverted span); equal-split the available
                            # span so neither token is starved below floor.
                            if reg[0][1] - reg[0][0] < 0.125 and reg[1][1] > reg[0][0]:
                                avail = reg[1][1] - reg[0][0]
                                half = min(0.30, max(0.125, avail / 2))
                                reg[0][1] = round(reg[0][0] + half, 3)
                                reg[1][0] = reg[0][1]
                            reg[0][2] = round(reg[0][1] - reg[0][0], 3)
                            reg[1][2] = round(reg[1][1] - reg[1][0], 3)
                            # Ensure monotonicity and positive durations cascade forward
                            for k in range(1, n):
                                if reg[k][0] < reg[k - 1][1]:
                                    reg[k][0] = reg[k - 1][1]
                                min_k = 0.050
                                if reg[k][1] < reg[k][0] + min_k:
                                    reg[k][1] = round(reg[k][0] + min_k, 3)
                                reg[k][2] = round(reg[k][1] - reg[k][0], 3)
                            if _dbg:
                                print(f"[P25C] t_ref={t_ref:.2f} onset re-anchor -> {new_start:.2f}")

    return [(round(r[0], 3), round(r[1], 3), round(r[2], 3)) for r in reg], acoustic_gaps


def regularize_line_timings(
    raw_onsets: list[float],
    raw_ends: list[float],
    last_raw_end: float,
    token_moras: list[int],
    token_texts: list[str],
    audio: np.ndarray | None = None,
    sr: int = 16000,
    base_min_dur: float = 0.125,
    mora_min_dur: float = 0.100,
    silence_thresh_db: float = -34.0,
    min_silence_dur: float = 0.20,
    valley_thresh_db: float = -10.0,
    valley_min_dur: float = 0.30,
) -> list[tuple[float, float, float]]:
    """Regularize intra-line token timings for smooth KTV karaoke wipes.

    Guarantees:
    1. Base minimum duration >= 0.125s (zero floor clamping <= 0.121s).
    2. Rigid upper caps based on mora count (1-mora <= 1.70s, 2-mora <= 2.20s, cap <= 3.00s).
    3. Continuous singing between tokens without vocal silence (gap == 0).
    4. Audio silence guard: splits and releases cleanly when RMS < -34 dBFS for >= 0.20s.
    5. Two-pass duration borrowing balances minimum and maximum durations within chunks.
    6. Intra-word gaps <= 0.35s and intra-phrase gaps <= 0.40s.
    7. Intra-span silence valley audit: a token whose raw span crosses a real
       re-articulation valley (RMS < valley_thresh_db for >= valley_min_dur)
       is force-split there so duration debt can never bleed through physical
       silence into subsequent tokens (energy-grounded redistribution).
    """
    n = len(raw_onsets)
    if n == 0:
        return []

    min_durs = [max(base_min_dur, m * mora_min_dur) for m in token_moras]
    max_durs = [get_mora_cap(m) for m in token_moras]
    if n > 0:
        # Allow line-final trailing vowel to naturally extend to last_raw_end without artificial truncation
        max_durs[-1] = max(max_durs[-1], last_raw_end - raw_onsets[-1])

    # Fast rap duration adaptation: when available duration is less than sum of minimum durations
    avail_line_dur = max(0.0, last_raw_end - raw_onsets[0])
    total_min_dur = sum(min_durs)
    if avail_line_dur < total_min_dur and total_min_dur > 0 and avail_line_dur > 0:
        scale = avail_line_dur / total_min_dur
        min_durs = [max(0.050, d * scale) for d in min_durs]

    if n == 1:
        st = raw_onsets[0]
        en = min(last_raw_end, st + max_durs[0])
        dur = max(min_durs[0], en - st)
        en = st + dur
        return [(round(st, 3), round(en, 3), round(dur, 3))]

    # 1. Identify true silence / breath gaps in audio waveform
    split_indices: list[int] = []
    decay_points: dict[int, float] = {}

    # 1a. Intra-span re-articulation valley audit (guarantee #7): a long
    # token whose raw span crosses a real re-articulation valley is released
    # at the valley onset and the next token re-anchors at the re-attack
    # point, so duration debt can never bleed through a physical breath into
    # a single token. Dip-relative criteria mirror the CI token-groundedness
    # dead-zone standard; the exposed gap is capped at the intra-phrase
    # fracture limit (0.40s) to stay consistent with assertion 3.
    if audio is not None and n > 1:
        for i in range(n - 1):
            span = raw_ends[i] - raw_onsets[i]
            if span < 0.60:
                continue
            valley = detect_rearticulation_valley(
                audio,
                sr,
                raw_onsets[i],
                raw_ends[i],
                rel_dip_db=valley_thresh_db,
                min_valley_dur=valley_min_dur,
            )
            if valley is None:
                continue
            valley_start, reattack_t = valley
            if valley_start <= raw_onsets[i] + 0.5 * min_durs[i]:
                continue
            new_end = valley_start
            new_next_onset = max(new_end + 0.05, min(reattack_t, raw_onsets[i + 1]))
            if new_next_onset - new_end > 0.40:
                new_next_onset = new_end + 0.40
            if new_next_onset >= raw_onsets[i] + min_durs[i]:
                raw_ends[i] = new_end
                raw_onsets[i + 1] = new_next_onset

    for i in range(n - 1):
        t_start_check = max(raw_onsets[i] + min_durs[i], raw_ends[i])
        t_end_check = raw_onsets[i + 1]
        if t_end_check - t_start_check >= min_silence_dur and audio is not None:
            has_silence, decay_time = detect_silence_gap(
                audio,
                sr,
                t_start_check,
                t_end_check,
                silence_thresh_db=silence_thresh_db,
                min_silence_dur=min_silence_dur,
            )
            if has_silence:
                split_indices.append(i)
                decay_points[i] = decay_time if decay_time is not None else t_start_check

    segments: list[tuple[int, int]] = []
    prev_idx = 0
    for split_idx in split_indices:
        segments.append((prev_idx, split_idx))
        prev_idx = split_idx + 1
    segments.append((prev_idx, n - 1))

    result: list[tuple[float, float, float]] = []

    for p, q in segments:
        m = q - p + 1
        seg_start = raw_onsets[p]
        seg_min_durs = [min_durs[p + j] for j in range(m)]
        seg_max_durs = [max_durs[p + j] for j in range(m)]

        if q == n - 1:
            seg_end = last_raw_end
        else:
            decay_time = decay_points.get(q, raw_ends[q])
            clean_release = max(raw_onsets[q] + seg_min_durs[-1], decay_time)
            seg_end = min(raw_onsets[q + 1] - 0.05, clean_release)

            is_intra = is_intra_word_pair(token_texts[q], token_texts[q + 1])
            if is_intra:
                if raw_onsets[q + 1] - seg_end > 0.35:
                    seg_end = max(seg_end, raw_onsets[q + 1] - 0.35)
            elif q not in split_indices:
                if raw_onsets[q + 1] - seg_end > 0.40:
                    seg_end = max(seg_end, raw_onsets[q + 1] - 0.40)

        total_min = sum(seg_min_durs)
        total_max = sum(seg_max_durs)
        avail_seg = max(0.0, seg_end - seg_start)
        if avail_seg < total_min and total_min > 0:
            scale = avail_seg / total_min
            seg_min_durs = [d * scale for d in seg_min_durs]
            total_min = sum(seg_min_durs)
        seg_dur = max(total_min, seg_end - seg_start)
        seg_dur = min(total_max, seg_dur)
        seg_end = seg_start + seg_dur

        seg_starts = [raw_onsets[p + j] for j in range(m)]
        seg_starts[0] = seg_start
        for j in range(1, m):
            seg_starts[j] = max(seg_starts[j - 1] + seg_min_durs[j - 1], seg_starts[j])
            rem_min = sum(seg_min_durs[k] for k in range(j, m))
            if seg_starts[j] > seg_end - rem_min:
                seg_starts[j] = seg_end - rem_min

        seg_ends = seg_starts[1:] + [seg_end]
        durs = [max(seg_min_durs[j], seg_ends[j] - seg_starts[j]) for j in range(m)]

        # Two-pass duration borrowing: satisfy minimums
        for j in range(m):
            req = seg_min_durs[j]
            if durs[j] < req:
                deficit = req - durs[j]
                for k in range(j - 1, -1, -1):
                    spare = durs[k] - seg_min_durs[k]
                    if spare > 0:
                        borrow = min(deficit, spare)
                        durs[k] -= borrow
                        durs[j] += borrow
                        deficit -= borrow
                        if deficit <= 0:
                            break

        for j in range(m - 1, -1, -1):
            req = seg_min_durs[j]
            if durs[j] < req:
                deficit = req - durs[j]
                for k in range(j + 1, m):
                    spare = durs[k] - seg_min_durs[k]
                    if spare > 0:
                        borrow = min(deficit, spare)
                        durs[k] -= borrow
                        durs[j] += borrow
                        deficit -= borrow
                        if deficit <= 0:
                            break

        for j in range(m):
            durs[j] = max(durs[j], seg_min_durs[j])

        # Two-pass duration shedding: satisfy maximums (mora caps)
        for j in range(m - 1, -1, -1):
            limit = seg_max_durs[j]
            if durs[j] > limit:
                excess = durs[j] - limit
                for k in range(j + 1, m):
                    capacity = seg_max_durs[k] - durs[k]
                    if capacity > 0:
                        transfer = min(excess, capacity)
                        durs[j] -= transfer
                        durs[k] += transfer
                        excess -= transfer
                        if excess <= 0:
                            break

        for j in range(m):
            limit = seg_max_durs[j]
            if durs[j] > limit:
                excess = durs[j] - limit
                for k in range(j - 1, -1, -1):
                    capacity = seg_max_durs[k] - durs[k]
                    if capacity > 0:
                        transfer = min(excess, capacity)
                        durs[j] -= transfer
                        durs[k] += transfer
                        excess -= transfer
                        if excess <= 0:
                            break

        for j in range(m):
            durs[j] = min(durs[j], seg_max_durs[j])

        curr = seg_start
        for j in range(m):
            st = round(curr, 3)
            en = round(curr + durs[j], 3)
            dur = round(en - st, 3)
            result.append((st, en, dur))
            curr = en

    # Post-regularization gap safety check across segment boundaries
    for _ in range(5):
        changed = False
        for i in range(len(result) - 1):
            st_next = result[i + 1][0]
            en_curr = result[i][1]
            gap = round(st_next - en_curr, 3)
            if gap > 0.001:
                is_intra = is_intra_word_pair(token_texts[i], token_texts[i + 1])
                max_allowed_gap = 0.35 if is_intra else 0.40
                if gap > max_allowed_gap:
                    allowed_en = round(st_next - max_allowed_gap, 3)
                    st_curr = result[i][0]
                    cap_en = round(st_curr + max_durs[i], 3)
                    new_en = min(cap_en, max(en_curr, allowed_en))
                    dur_curr = round(new_en - st_curr, 3)
                    if (st_curr, new_en, dur_curr) != result[i]:
                        result[i] = (st_curr, new_en, dur_curr)
                        changed = True

                    if round(st_next - new_en, 3) > max_allowed_gap:
                        new_st_next = round(new_en + max_allowed_gap, 3)
                        en_next = result[i + 1][1]
                        dur_next = round(en_next - new_st_next, 3)
                        if dur_next > max_durs[i + 1]:
                            dur_next = max_durs[i + 1]
                            en_next = round(new_st_next + dur_next, 3)
                        elif dur_next < min_durs[i + 1]:
                            dur_next = min_durs[i + 1]
                            en_next = round(new_st_next + dur_next, 3)
                        if (new_st_next, en_next, dur_next) != result[i + 1]:
                            result[i + 1] = (new_st_next, en_next, dur_next)
                            changed = True
        if not changed:
            break

    # 1b. Post-regularization intra-span valley audit (guarantee #7): even
    # when the Viterbi raw spans are short, mora-cap shedding can
    # redistribute duration debt across a physical breath and bury a
    # re-articulation valley inside a single final token span. Audit the
    # FINAL spans: a token whose regulated span crosses a real valley is
    # released at the valley onset and the next token re-anchors at the
    # re-attack point, with the exposed gap capped at the intra-phrase
    # fracture limit so assertion 3 and assertion 6 stay consistent.
    if audio is not None:
        for i in range(len(result) - 1):
            st_i, en_i, _ = result[i]
            if en_i - st_i < valley_min_dur + 0.20:
                continue
            valley = detect_rearticulation_valley(
                audio,
                sr,
                st_i,
                en_i,
                rel_dip_db=valley_thresh_db,
                min_valley_dur=valley_min_dur,
            )
            if valley is None:
                continue
            valley_start, reattack_t = valley
            if valley_start <= st_i + 0.5 * min_durs[i]:
                continue
            new_end = round(valley_start, 3)
            gap = min(max(0.05, reattack_t - new_end), 0.40)
            new_next = round(new_end + gap, 3)
            st_next, en_next, _ = result[i + 1]
            if new_next <= st_i + min_durs[i] or new_next >= en_next:
                continue
            result[i] = (st_i, new_end, round(new_end - st_i, 3))
            result[i + 1] = (new_next, en_next, round(en_next - new_next, 3))

    return result


def resolve_mora_timings(
    token_start: float,
    token_end: float,
    moras: list[str],
    raw_mora_spans: list[tuple[float, float]],
) -> list[dict[str, Any]]:
    """Compute exact continuous acoustic mora timings anchored to token bounds.

    Standards:
    - Sum of mora durations == token duration exactly.
    - Each mora duration > 0.
    - Monotonically continuous (mora[i].end == mora[i+1].start).
    - First mora anchored to token_start, last mora anchored to token_end.
    - Trailing resonance naturally absorbed by the last mora.
    - Intermediate moras maintain acoustic proportional ratio.
    """
    num_moras = len(moras)
    if num_moras <= 1:
        kana = moras[0] if moras else ""
        d = round(token_end - token_start, 3)
        return [{
            "kana": kana,
            "start": round(token_start, 3),
            "end": round(token_end, 3),
            "dur": d,
        }]

    # Compute raw durations from Viterbi spans
    raw_durs = [max(0.040, r_end - r_start) for r_start, r_end in raw_mora_spans]
    total_token_dur = round(token_end - token_start, 3)
    front_raw_dur = sum(raw_durs[:-1])

    if total_token_dur - front_raw_dur >= 0.060:
        durs = list(raw_durs[:-1]) + [total_token_dur - front_raw_dur]
    else:
        total_raw = sum(raw_durs)
        durs = [total_token_dur * (rd / total_raw) for rd in raw_durs]

    min_mora_dur = min(0.040, total_token_dur / num_moras)
    for i in range(num_moras):
        if durs[i] < min_mora_dur:
            deficit = min_mora_dur - durs[i]
            durs[i] = min_mora_dur
            max_idx = max(range(num_moras), key=lambda k: durs[k])
            durs[max_idx] = max(min_mora_dur, durs[max_idx] - deficit)

    curr_sum = sum(durs)
    if abs(curr_sum - total_token_dur) > 1e-6:
        diff = total_token_dur - curr_sum
        durs[-1] += diff

    timings: list[dict[str, Any]] = []
    curr_t = token_start
    for i in range(num_moras):
        if i == num_moras - 1:
            nxt_t = token_end
        else:
            nxt_t = round(curr_t + durs[i], 3)
            if nxt_t <= curr_t:
                nxt_t = round(curr_t + 0.010, 3)
            if nxt_t >= token_end:
                nxt_t = round(token_end - 0.010 * (num_moras - 1 - i), 3)

        m_dur = round(nxt_t - curr_t, 3)
        timings.append({
            "kana": moras[i],
            "start": round(curr_t, 3),
            "end": round(nxt_t, 3),
            "dur": m_dur,
        })
        curr_t = nxt_t

    return timings


def redistribute_tail_duration_debt(
    aligned_lines: list[dict],
    audio_np: np.ndarray,
    sr: int,
    base_min_dur: float = 0.125,
) -> int:
    """Rebalance floor-clamped tail token clusters (Pass 2.5, universal).

    Detects the floor-clamp signature: a run of >= 2 consecutive tokens at
    the end of a line pinned to ``base_min_dur`` (+/- 5 ms). Real singing
    never produces several acoustically equal minimum-length syllables in a
    row; this signature means the CTC emitter postponed the trailing word
    cluster's onset and the regularizer clamped them to the floor while the
    inflated preceding token absorbed the duration debt (cross-token spill).

    Rebalancing operates only inside affected lines (other lines remain
    bit-identical for zero regression):
      1. Shrink non-final inflated tokens (duration far above their mora
         share of the healthy median mora duration) toward proportional
         share, keeping a 1.35x tolerance for legitimate intra-line drama.
      2. Extend the line release rightward only when physical voiced energy
         persists past the old release (RMS > -38 dBFS evidence) and the
         next line's acoustic onset permits (hard gap >= 0.05 s). Never
         dumps duration into silence (anti silence-bleeding redline).
      3. Re-split the rebalanced window strictly proportional to mora
         counts with min/max clamps, keeping strict monotonicity, then
         re-derive mora_timings for every modified token.

    Args:
        aligned_lines: Aligned lead line dictionaries (mutated in place).
        audio_np: Mono waveform at ``sr`` for physical energy verification.
        sr: Sample rate of ``audio_np``.
        base_min_dur: Floor duration used by the regularizer.

    Returns:
        Number of lines modified.
    """
    frame = int(0.010 * sr)
    if frame <= 0 or audio_np.size < frame:
        return 0
    n_frames = audio_np.size // frame
    rms_db = np.full(n_frames, -120.0)
    if n_frames > 0:
        frames = audio_np[: n_frames * frame].reshape(n_frames, frame).astype(np.float64)
        rms = np.sqrt(np.mean(frames**2, axis=1)) + 1e-12
        rms_db = 20.0 * np.log10(rms)

    def voiced_ratio(t0: float, t1: float) -> float:
        a = max(0, int(t0 / 0.010))
        b = min(n_frames, max(a + 1, int(t1 / 0.010)))
        seg = rms_db[a:b]
        if seg.size == 0:
            return 0.0
        return float(np.mean(seg > -38.0))

    modified = 0
    total_lines = len(aligned_lines)
    for li, line in enumerate(aligned_lines):
        toks = [t for t in line.get("tokens", []) if not t.get("is_punct")]
        if len(toks) < 4:
            continue
        durs = [t["abs_end"] - t["abs_start"] for t in toks]
        moras = [max(1, int(t.get("moras") or 1)) for t in toks]
        per_mora = [d / m for d, m in zip(durs, moras)]
        # Healthy median must exclude floor-clamped tokens, otherwise the
        # clamp signature itself drags the median down (self-bootstrapping
        # pollution) and the computed debt collapses.
        healthy_src = [pm for pm, d in zip(per_mora, durs) if abs(d - base_min_dur) > 0.005]
        if not healthy_src:
            healthy_src = per_mora
        healthy = float(np.median(healthy_src))
        healthy = min(0.45, max(0.18, healthy))

        # Detect trailing floor-clamp run (>= 2 consecutive floor-pinned tokens)
        k = len(toks)
        while k > 0 and abs(durs[k - 1] - base_min_dur) <= 0.005:
            k -= 1
        clamp_len = len(toks) - k
        if clamp_len < 2:
            continue

        clamp_moras = sum(moras[k:])
        clamp_durs = sum(durs[k:])
        debt = clamp_moras * healthy - clamp_durs
        if debt <= 0.05:
            continue

        # Collect recoverable excess from inflated non-clamped tokens. Only
        # significant inflation (> 0.12 s above the tolerant share) counts,
        # so legitimate sustained notes are not crushed to fill the debt;
        # the remainder is repaid by physically-evidenced release shift.
        # The 1.8x tolerance keeps mid-line tokens with normal rubato inside
        # the redistribution window (stretching them would claim unvoiced
        # spans and fail the acoustic-groundedness gate).
        recoverable = 0.0
        first_shrink = None
        for j in range(k - 1, -1, -1):
            excess = durs[j] - moras[j] * healthy * 1.8
            if excess > 0.12:
                recoverable += excess
                first_shrink = j

        next_onset = (
            aligned_lines[li + 1]["line_onset"]
            if li + 1 < total_lines
            else audio_np.size / sr
        )
        max_release = next_onset - 0.05

        needed_shift = max(0.0, debt - recoverable)
        shift = 0.0
        if needed_shift > 0.02:
            room = max_release - line["line_release"]
            shift = min(needed_shift, max(0.0, room))
            if shift > 0.02:
                # Physical evidence gate: voiced energy must persist into the
                # extended window; never dump duration into silence.
                if voiced_ratio(line["line_release"] + 0.02, line["line_release"] + shift) < 0.30:
                    shift = 0.0
            if shift <= 0.02:
                shift = 0.0

        if first_shrink is None and shift <= 0.02:
            continue

        win_start_idx = first_shrink if first_shrink is not None else k
        win_start = toks[win_start_idx]["abs_start"]
        win_end = line["line_release"] + shift
        win_tokens = toks[win_start_idx:]
        win_moras = moras[win_start_idx:]
        total_moras = sum(win_moras)
        win_len = win_end - win_start
        if total_moras <= 0 or win_len <= 0.05:
            continue

        # Proportional re-split with clamps, then monotonic normalization
        raw = [win_len * (m / total_moras) for m in win_moras]
        floor_d = [max(base_min_dur, m * 0.10) for m in win_moras]
        caps: list[float] = []
        for jx, m in enumerate(win_moras):
            is_last = (win_start_idx + jx) == (len(toks) - 1)
            caps.append(6.0 if is_last else get_mora_cap(m))
        for _ in range(2):
            for jx in range(len(raw)):
                if raw[jx] < floor_d[jx]:
                    deficit = floor_d[jx] - raw[jx]
                    raw[jx] = floor_d[jx]
                    for kk in range(len(raw) - 1, -1, -1):
                        if kk == jx:
                            continue
                        spare = raw[kk] - floor_d[kk]
                        if spare > 0:
                            take = min(deficit, spare)
                            raw[kk] -= take
                            deficit -= take
                            if deficit <= 0:
                                break
            for jx in range(len(raw)):
                if raw[jx] > caps[jx]:
                    excess = raw[jx] - caps[jx]
                    raw[jx] = caps[jx]
                    for kk in range(len(raw)):
                        if kk == jx:
                            continue
                        capacity = caps[kk] - raw[kk]
                        if capacity > 0:
                            take = min(excess, capacity)
                            raw[kk] += take
                            excess -= take
                            if excess <= 0:
                                break
        scale = win_len / sum(raw)
        raw = [d * scale for d in raw]

        curr = win_start
        for jx, tok in enumerate(win_tokens):
            st = round(curr, 3)
            en = round(curr + raw[jx], 3)
            tok["abs_start"] = st
            tok["abs_end"] = en
            tok["duration"] = round(en - st, 3)
            m_list = [m.get("kana", "") for m in tok.get("mora_timings", [])]
            if not m_list:
                m_list = [tok.get("ruby") or tok["text"]] * max(1, int(tok.get("moras") or 1))
            r_spans = [(m.get("start", st), m.get("end", en)) for m in tok.get("mora_timings", [])]
            tok["mora_timings"] = resolve_mora_timings(st, en, m_list, r_spans)
            curr = en

        new_release = round(win_end, 3)
        line["line_release"] = new_release
        line["duration"] = round(new_release - line["line_onset"], 3)
        for t in reversed(line["tokens"]):
            if not t.get("is_punct"):
                break
            t["abs_start"] = new_release
            t["abs_end"] = new_release
        modified += 1
        print(
            f"  [Tail-Debt] line{line.get('line_index', li + 1):02d} "
            f"clamped={clamp_len} debt={debt:.2f}s recovered={recoverable:.2f}s shifted={shift:.2f}s"
        )
    return modified


def load_lyrics_db(project_dir: Path) -> tuple[list, list, dict]:
    """Dynamically load structured lyrics database from song project workspace.

    Args:
        project_dir: Path to the song project workspace directory.

    Returns:
        A tuple of (MONO_LYRICS, BACKING_LYRICS).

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

    return mono_lyrics, backing_lyrics


_CACHED_PROCESSOR: Wav2Vec2Processor | None = None
_CACHED_MODEL: Wav2Vec2ForCTC | None = None


def get_cached_mms_aligner() -> tuple[Wav2Vec2Processor, Wav2Vec2ForCTC]:
    """Retrieve or load cached in-memory MMS Karaoke CTC processor and model singleton.

    Returns:
        tuple[Wav2Vec2Processor, Wav2Vec2ForCTC]: Loaded processor and eval-mode model.
    """
    global _CACHED_PROCESSOR, _CACHED_MODEL
    if _CACHED_PROCESSOR is None or _CACHED_MODEL is None:
        aligner_model_path = get_aligner_model_path()
        print(f"Loading MMS Karaoke CTC model from {aligner_model_path}...")
        is_local_dir = Path(aligner_model_path).is_dir()
        _CACHED_PROCESSOR = Wav2Vec2Processor.from_pretrained(str(aligner_model_path), local_files_only=is_local_dir)
        _CACHED_MODEL = Wav2Vec2ForCTC.from_pretrained(str(aligner_model_path), local_files_only=is_local_dir)
        _CACHED_MODEL.eval()
    return _CACHED_PROCESSOR, _CACHED_MODEL


def align_all_lines(
    vocal_wav_path: Path,
    output_json_path: Path,
    project_dir: Path | None = None,
    processor: Wav2Vec2Processor | None = None,
    model: Wav2Vec2ForCTC | None = None,
) -> dict:
    """Run universal segment-by-segment MMS Karaoke CTC forced alignment.

    Two-Pass Multi-Track Architecture:
    - Pass 1 (Macro-Chunk Global Emission Slicing):
      - Groups all_events into Macro-Chunks based on structural interludes (gaps >= 10.0s).
      - Runs model ONCE per chunk with 1.50s receptive margins to completely eliminate boundary pinning.
      - Slices chunk emission directly for each line and aligns tokens via torchaudio CTC.
      - Universal G2P phonetic normalization for Japanese particles.
    - Pass 2 (Posterior & Acoustic Hybrid Decay & Regularization):
      - Trailing decay tracking using combined CTC posterior probabilities (P(c) < 0.15, P(blank) > 0.70)
        and audio RMS decay (-14dB / -34dBFS) to defeat synth/reverb bleed.
      - Strict multi-track boundary (backing release <= next lead onset - 0.05).
      - Mora-aware two-pass duration borrowing regularization with audio silence guard.

    Args:
        vocal_wav_path: Path to Demucs vocal stem wav.
        output_json_path: Path to output aligned_full.json.
        project_dir: Optional path to song project workspace directory.

    Returns:
        Dictionary containing aligned lead, backing, and composite line dictionaries.
    """
    if project_dir is None:
        if output_json_path.parent.name == "02_lyrics":
            project_dir = output_json_path.parent.parent
        elif vocal_wav_path.parent.name == "01_audio":
            project_dir = vocal_wav_path.parent.parent
        else:
            project_dir = output_json_path.parent

    mono_lyrics, backing_lyrics = load_lyrics_db(project_dir)

    if processor is None or model is None:
        processor, model = get_cached_mms_aligner()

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
    audio_np = waveform.numpy()
    print(f"Vocal stem loaded: {total_duration_s:.2f}s ({waveform.shape[0]} samples)")


    all_events: list[dict] = []
    for idx, (t_ref, raw_text, tokens_def) in enumerate(mono_lyrics):
        all_events.append({
            "track_type": "lead",
            "lead_idx": idx,
            "line_index": idx + 1,
            "t_ref": t_ref,
            "raw_text": raw_text,
            "tokens_def": tokens_def,
        })
    for b_idx, (parent_line_idx, t_ref, raw_text, tokens_def) in enumerate(backing_lyrics):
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
    # Pass 1: Macro-Chunk Global Emission Slicing (Lead & Backing)
    # -------------------------------------------------------------
    print("Pass 1: Extracting CTC acoustic onsets and ends via Macro-Chunk Global Emission Slicing...")

    # 1. Prepare tokenization and phonetic structures for all events
    for ev in all_events:
        tokens_def = ev["tokens_def"]
        line_tokens_info = []
        char_token_seqs = []
        first_singing_idx = next((i for i, item in enumerate(tokens_def) if item[0] not in PUNCT_CHARS), 0)
        num_toks = len(tokens_def)
        for token_idx, token_item in enumerate(tokens_def):
            char_text = token_item[0]
            ruby = token_item[1]
            explicit_bounds = token_item[2] if len(token_item) >= 3 else None
            is_punct = char_text in PUNCT_CHARS
            is_initial = (token_idx == first_singing_idx)

            # Check for compound kana (拗音) where base kana + small kana are split into 2 tokens
            # e.g., ("ち", None) followed by ("ゃ", None) -> "ちゃ" ("cha")
            # Base kana gets consonant prefix ("ch"), small kana gets vowel suffix ("a")
            romaji_override = None
            if not is_punct:
                # Check if current is base kana followed by small kana
                if token_idx + 1 < num_toks:
                    next_c, next_r = tokens_def[token_idx + 1][:2]
                    compound_kana = katakana_to_hiragana((ruby or char_text) + (next_r or next_c))
                    if compound_kana in KANA_TO_ROMAJI:
                        comp_rom = KANA_TO_ROMAJI[compound_kana]
                        romaji_override = comp_rom[:-1]
                # Check if current is small kana preceded by base kana
                if romaji_override is None and token_idx > 0:
                    prev_c, prev_r = tokens_def[token_idx - 1][:2]
                    compound_kana = katakana_to_hiragana((prev_r or prev_c) + (ruby or char_text))
                    if compound_kana in KANA_TO_ROMAJI:
                        comp_rom = KANA_TO_ROMAJI[compound_kana]
                        romaji_override = comp_rom[-1:]

            if is_punct:
                r = ""
                tok_seq = []
                mora_info = []
            elif romaji_override:
                r = romaji_override
                tok_seq = tokenizer.encode(r, add_special_tokens=False) if r else []
                mora_info = [{"kana": char_text, "len_tokens": len(tok_seq)}]
            else:
                if ruby:
                    moras_list = split_kana_into_moras(ruby)
                    mora_romajis = [token_to_romaji("", m) for m in moras_list]
                else:
                    if is_ascii_word(char_text):
                        # English phonetic G2P: feed acoustically real Latin
                        # phonetic units (CMUdict-based, Japanese-inventory
                        # approximation) instead of raw orthographic letters.
                        moras_list = list(english_phonetic_units(char_text))
                        mora_romajis = list(moras_list)
                    elif char_text == "ー" and line_tokens_info:
                        last_v = None
                        for prev_tok in reversed(line_tokens_info):
                            prev_rom = prev_tok.get("romaji", "")
                            for ch in reversed(prev_rom):
                                if ch in "aiueo":
                                    last_v = ch
                                    break
                            if last_v is not None:
                                break
                        if last_v is None:
                            last_v = "u"
                        moras_list = [char_text]
                        mora_romajis = [last_v]
                    else:
                        moras_list = split_kana_into_moras(char_text)
                        mora_romajis = [
                            token_to_romaji(m, None, is_line_initial=(is_initial and idx_m == 0))
                            for idx_m, m in enumerate(moras_list)
                        ]
                mora_tok_seqs = [tokenizer.encode(mr, add_special_tokens=False) for mr in mora_romajis]
                r = "".join(mora_romajis)
                tok_seq = [t for seq in mora_tok_seqs for t in seq]
                mora_info = [
                    {"kana": m, "len_tokens": len(seq)}
                    for m, seq in zip(moras_list, mora_tok_seqs)
                ]

            moras = count_moras(char_text, ruby) if not is_punct else 0
            line_tokens_info.append({
                "text": char_text,
                "ruby": ruby if ruby else "",
                "romaji": r,
                "is_punct": is_punct,
                "moras": moras,
                "token_seq": tok_seq,
                "mora_info": mora_info,
                "explicit_bounds": explicit_bounds,
            })
            if tok_seq:
                char_token_seqs.append(tok_seq)
        ev["line_tokens_info"] = line_tokens_info
        ev["flat_tokens"] = [t for seq in char_token_seqs for t in seq]
        ev["moras_in_line"] = sum(tok["moras"] for tok in line_tokens_info if not tok["is_punct"])

        non_punct_defs = [item for item in tokens_def if item[0] not in PUNCT_CHARS]

        def _is_bounds_pair(v: object) -> bool:
            return (
                isinstance(v, (tuple, list))
                and len(v) == 2
                and all(isinstance(x, (int, float)) for x in v)
            )

        def _is_mora_spans(v: object) -> bool:
            return (
                isinstance(v, (tuple, list))
                and len(v) >= 1
                and all(_is_bounds_pair(m) for m in v)
            )

        has_explicit = (
            len(non_punct_defs) > 0
            and all(
                len(item) >= 3
                and item[2] is not None
                and (_is_bounds_pair(item[2]) or _is_mora_spans(item[2]))
                for item in non_punct_defs
            )
        )
        ev["has_explicit_bounds"] = has_explicit

    # 2. Compute dynamic receptive windows for each event
    for idx, ev in enumerate(all_events):
        t_ref = ev["t_ref"]
        if ev["track_type"] == "lead":
            prev_leads = [e for e in all_events[:idx] if e["track_type"] == "lead"]
            is_interlude = (len(prev_leads) == 0 or (t_ref - prev_leads[-1]["t_ref"] >= 3.0))
            lookback = 1.00 if is_interlude else 0.50
            t_floor = prev_leads[-1]["t_ref"] + 0.05 if prev_leads else 0.0
            if is_interlude:
                detected_onset = find_voice_onset(audio_np, sr, max(0.0, t_floor, t_ref - 0.50), t_ref, thresh_db=-46.0)
                if detected_onset is not None:
                    ev["t_win_start"] = max(0.0, t_floor, detected_onset - 0.05)
                    ev["is_interlude_onset"] = True
                else:
                    ev["t_win_start"] = max(0.0, t_floor, t_ref - lookback)
                    ev["is_interlude_onset"] = False
            else:
                ev["t_win_start"] = max(0.0, t_floor, t_ref - lookback)
                ev["is_interlude_onset"] = False

            subsequent_leads = [e for e in all_events[idx + 1 :] if e["track_type"] == "lead"]
            bound_lead = subsequent_leads[0]["t_ref"] - 0.05 if subsequent_leads else total_duration_s

            next_lead_gap = bound_lead - t_ref
            if next_lead_gap >= 8.0:
                d_env_max = min(16.0, max(6.0, ev["moras_in_line"] * 0.50 + 3.0))
            else:
                d_env_max = min(16.0, max(12.0, ev["moras_in_line"] * 0.85 + 5.0))
            t_env_limit = t_ref + d_env_max

            # Lead track is fully orthogonal and must NEVER be bounded by Backing track onset!
            ev["t_win_end"] = min(total_duration_s, t_env_limit, bound_lead)
        else:
            ev["t_win_start"] = max(0.0, t_ref - 0.50)
            d_env_max = min(16.0, max(6.0, ev["moras_in_line"] * 0.85 + 5.0))
            t_env_limit = t_ref + d_env_max

            subsequent_leads = [e for e in all_events[idx + 1 :] if e["track_type"] == "lead"]
            lead_bound = subsequent_leads[0]["t_ref"] - 0.05 if subsequent_leads else total_duration_s

            subsequent_backings = [e for e in all_events[idx + 1 :] if e["track_type"] == "backing"]
            backing_bound = subsequent_backings[0]["t_ref"] if subsequent_backings else total_duration_s
            ev["t_win_end"] = min(total_duration_s, t_env_limit, lead_bound, backing_bound)

    # 3. Group all_events into Macro-Chunks based on structural interludes or safe duration bounds
    macro_chunks: list[list[dict]] = []
    current_chunk = [all_events[0]]
    for i in range(1, len(all_events)):
        prev_ev = all_events[i - 1]
        curr_ev = all_events[i]
        est_gap = curr_ev["t_ref"] - (prev_ev["t_ref"] + prev_ev["moras_in_line"] * 0.35)
        curr_chunk_span = curr_ev["t_ref"] - current_chunk[0]["t_ref"]
        # Split on structural interlude (>= 7.0s) or safe span limit (>= 60.0s with sub-gap >= 4.0s).
        # Never split in the middle of continuous verse/chorus singing (< 4.0s gap),
        # which would sever joint Viterbi alignment across adjacent lines.
        if est_gap >= 7.0 or (est_gap >= 4.0 and curr_chunk_span >= 60.0):
            macro_chunks.append(current_chunk)
            current_chunk = [curr_ev]
        else:
            current_chunk.append(curr_ev)
    macro_chunks.append(current_chunk)

    print(f"Grouped {len(all_events)} events into {len(macro_chunks)} Macro-Chunks.")

    # 4. Process each Macro-Chunk: run model ONCE per chunk and slice emissions for lines
    prev_lead_release = 0.0
    for c_idx, chunk in enumerate(macro_chunks):
        t_chunk_start = min(ev["t_win_start"] for ev in chunk)
        t_chunk_end = max(ev["t_win_end"] for ev in chunk)

        # Margin for continuous acoustic receptive field:
        # If the chunk starts after an interlude with a detected voice onset, anchor directly to t_chunk_start
        # to avoid padding dead silence which alters Wav2Vec2 self-attention representations.
        if chunk[0].get("is_interlude_onset", False):
            t_wav_start = max(0.0, t_chunk_start)
        else:
            t_wav_start = max(0.0, t_chunk_start - 1.50)

        is_chunk_followed_by_interlude = (
            c_idx + 1 < len(macro_chunks) and (macro_chunks[c_idx + 1][0]["t_ref"] - t_chunk_end >= 8.0)
        ) or (c_idx + 1 == len(macro_chunks))
        if is_chunk_followed_by_interlude:
            t_wav_end = min(total_duration_s, t_chunk_end)
        else:
            t_wav_end = min(total_duration_s, t_chunk_end + 1.50)

        s_start = int(t_wav_start * sr)
        s_end = int(t_wav_end * sr)
        w_chunk = waveform[s_start:s_end]

        print(
            f"Macro-Chunk {c_idx + 1}/{len(macro_chunks)}: {len(chunk)} events, "
            f"audio span [{t_wav_start:.2f}s -> {t_wav_end:.2f}s] ({t_wav_end - t_wav_start:.2f}s)..."
        )
        inputs = processor(audio=w_chunk.numpy(), sampling_rate=sr, return_tensors="pt")
        with torch.inference_mode():
            outputs = model(**inputs)
            chunk_emission = torch.nn.functional.log_softmax(outputs.logits, dim=-1)[0]
        ratio = w_chunk.size(0) / chunk_emission.size(0)

        # ---- Joint Lead-Sequence Viterbi (Chunk-Level Forced Alignment) ----
        # One Viterbi pass over the chunk's FULL emission matrix with ALL
        # lead lines' tokens concatenated in performance order. This yields
        # the globally optimal NON-OVERLAPPING partition of line boundaries
        # and eliminates per-line window heuristics: LRC anchors can be off
        # by >1s, and independent per-line windows let each line steal the
        # previous line's tail syllables (systematic subtitle-lead defect).
        # Partition lead lines into contiguous runs of unpinned lines so that
        # when an explicit-bounds line is present, its audio span is not
        # usurped by unpinned lines (eliminating boundary-inversion collapses).
        lead_groups: list[tuple[list[dict], float, float]] = []
        cur_group: list[dict] = []
        cur_start = t_wav_start

        for ev in chunk:
            if ev["track_type"] != "lead":
                continue
            if ev.get("has_explicit_bounds"):
                if cur_group:
                    b_onsets = [
                        t["explicit_bounds"][0]
                        for t in ev["line_tokens_info"]
                        if not t["is_punct"] and t.get("explicit_bounds") is not None
                    ]
                    bound_end = float(b_onsets[0]) if b_onsets else ev["t_ref"]
                    lead_groups.append((cur_group, cur_start, bound_end))
                    cur_group = []
                b_releases = [
                    t["explicit_bounds"][1]
                    for t in ev["line_tokens_info"]
                    if not t["is_punct"] and t.get("explicit_bounds") is not None
                ]
                cur_start = float(b_releases[-1]) if b_releases else ev["t_ref"] + 2.0
            else:
                cur_group.append(ev)
        if cur_group:
            lead_groups.append((cur_group, cur_start, t_wav_end))

        for group_evs, g_start, g_end in lead_groups:
            joint_tokens: list[int] = [t for ev in group_evs for t in ev["flat_tokens"]]
            if not joint_tokens:
                continue
            f_start = max(0, int((g_start - t_wav_start) * sr / ratio))
            f_end = min(chunk_emission.size(0), int((g_end - t_wav_start) * sr / ratio) + 1)
            if f_end - f_start < len(joint_tokens):
                f_end = min(chunk_emission.size(0), f_start + len(joint_tokens))
            if f_end - f_start < len(joint_tokens):
                f_start = max(0, f_end - len(joint_tokens))

            group_emission = chunk_emission[f_start:f_end]
            joint_aligned, joint_scores = aligner._align_emission_and_tokens(
                group_emission, joint_tokens, blank=blank
            )
            joint_spans = merge_tokens(joint_aligned, joint_scores, blank=blank)
            span_cursor = 0
            for ev in group_evs:
                raw_onsets: list[float] = []
                raw_ends: list[float] = []
                for tok in ev["line_tokens_info"]:
                    if tok["is_punct"] or not tok["token_seq"]:
                        continue
                    c_spans = joint_spans[span_cursor : span_cursor + len(tok["token_seq"])]
                    span_cursor += len(tok["token_seq"])
                    c_start = t_wav_start + ((f_start + c_spans[0].start) * ratio) / sr
                    c_end = t_wav_start + ((f_start + c_spans[-1].end) * ratio) / sr
                    raw_onsets.append(c_start)
                    raw_ends.append(c_end)
                    raw_mora_spans = []
                    m_offset = 0
                    for m_item in tok.get("mora_info", []):
                        m_len = m_item["len_tokens"]
                        if m_len > 0:
                            m_sp = c_spans[m_offset : m_offset + m_len]
                            m_offset += m_len
                            m_s = t_wav_start + ((f_start + m_sp[0].start) * ratio) / sr
                            m_e = t_wav_start + ((f_start + m_sp[-1].end) * ratio) / sr
                            raw_mora_spans.append((m_s, m_e))
                        else:
                            raw_mora_spans.append((c_start, c_end))
                    if not raw_mora_spans:
                        raw_mora_spans = [(c_start, c_end)]
                    tok["raw_mora_spans"] = raw_mora_spans
                ev["raw_onsets"] = raw_onsets
                ev["raw_ends"] = raw_ends
                if os.environ.get("NIKOKARA_DEBUG_RAW"):
                    toks_dbg = [
                        t["text"] for t in ev["line_tokens_info"]
                        if not t["is_punct"] and t["token_seq"]
                    ]
                    pairs = " ".join(
                        f"{t}:{o:.3f}-{e:.3f}"
                        for t, o, e in zip(toks_dbg, raw_onsets, raw_ends)
                    )
                    print(f"[RAWDBG] L{ev['line_index']} {pairs}")
                ev["chunk_emission"] = chunk_emission
                ev["chunk_wav_start"] = t_wav_start
                ev["ratio"] = ratio

                # ---- Interlude Onset CTC Arbitration (anti bleed-pin) ----
                # RMS-based interlude onset detection cannot distinguish human
                # voice from Demucs stem residual bleed (harmonic bleed keeps
                # ~-15 dBFS through interludes, far above any absolute gate).
                # When the RMS-derived early window pins the Viterbi's first
                # token onset to the window start, arbitrate the pinned early
                # hypothesis against the LRC-anchored later hypothesis with a
                # real CTC loss differential, and adopt the later hypothesis
                # only when it is materially better. Genuine early anacrusis
                # singing always keeps the lower loss and is never touched.
                if (
                    ev.get("is_interlude_onset")
                    and raw_onsets
                    and raw_onsets[0] <= t_wav_start + 0.10
                    and ev["t_ref"] > raw_onsets[0] + 0.15
                ):
                    seq_tokens = [
                        t
                        for tok in ev["line_tokens_info"]
                        if not tok["is_punct"] and tok["token_seq"]
                        for t in tok["token_seq"]
                    ]
                    if seq_tokens:
                        fE = int((ev["t_win_end"] - t_wav_start) * sr / ratio)
                        fB = int((ev["t_ref"] - t_wav_start) * sr / ratio)
                        total_moras_line = sum(
                            tok["moras"]
                            for tok in ev["line_tokens_info"]
                            if not tok["is_punct"]
                        )
                        min_frames = max(10, int(total_moras_line * 0.095 * sr / ratio))
                        fA = 0
                        if fE - fB >= min_frames and fE - fA >= min_frames:
                            emA = chunk_emission[fA:fE]
                            emB = chunk_emission[fB:fE]
                            tgt = torch.tensor(seq_tokens, dtype=torch.long)
                            with torch.inference_mode():
                                lossA = torch.nn.functional.ctc_loss(
                                    emA.unsqueeze(1), tgt.unsqueeze(0),
                                    torch.tensor([emA.shape[0]]), torch.tensor([len(seq_tokens)]),
                                    blank=blank, reduction="sum",
                                ).item()
                                lossB = torch.nn.functional.ctc_loss(
                                    emB.unsqueeze(1), tgt.unsqueeze(0),
                                    torch.tensor([emB.shape[0]]), torch.tensor([len(seq_tokens)]),
                                    blank=blank, reduction="sum",
                                ).item()
                            if lossB / emB.shape[0] < lossA / emA.shape[0] * 0.90:
                                alignedB, scoresB = aligner._align_emission_and_tokens(
                                    emB, seq_tokens, blank=blank
                                )
                                spansB = merge_tokens(alignedB, scoresB, blank=blank)
                                tB = ev["t_ref"]
                                cursor_b = 0
                                new_onsets: list[float] = []
                                new_ends: list[float] = []
                                for tok in ev["line_tokens_info"]:
                                    if tok["is_punct"] or not tok["token_seq"]:
                                        continue
                                    sp = spansB[cursor_b : cursor_b + len(tok["token_seq"])]
                                    cursor_b += len(tok["token_seq"])
                                    c_start = tB + (sp[0].start * ratio) / sr
                                    c_end = tB + (sp[-1].end * ratio) / sr
                                    new_onsets.append(c_start)
                                    new_ends.append(c_end)
                                    m_offset_b = 0
                                    raw_mora_spans = []
                                    for m_item in tok.get("mora_info", []):
                                        m_len = m_item["len_tokens"]
                                        if m_len > 0:
                                            m_sp = sp[m_offset_b : m_offset_b + m_len]
                                            m_offset_b += m_len
                                            raw_mora_spans.append((
                                                tB + (m_sp[0].start * ratio) / sr,
                                                tB + (m_sp[-1].end * ratio) / sr,
                                            ))
                                        else:
                                            raw_mora_spans.append((c_start, c_end))
                                    tok["raw_mora_spans"] = raw_mora_spans
                                ev["raw_onsets"] = new_onsets
                                ev["raw_ends"] = new_ends
                                print(
                                    f"  [Onset-Arbitration] L{ev['line_index']}: "
                                    f"bleed-pinned onset arbitrated early->late "
                                    f"(loss/frame {lossA / emA.shape[0]:.3f} -> {lossB / emB.shape[0]:.3f}), "
                                    f"onset re-anchored to CTC evidence."
                                )
                if raw_ends:
                    prev_lead_release = raw_ends[-1]

        for ev in chunk:
            if ev.get("has_explicit_bounds"):
                raw_onsets = []
                raw_ends = []
                for tok in ev["line_tokens_info"]:
                    if tok["is_punct"]:
                        continue
                    b = tok["explicit_bounds"]
                    num_m = len(tok.get("mora_info", [])) or 1
                    if _is_mora_spans(b) and not _is_bounds_pair(b):
                        # Mora-level explicit bounds (e.g. asymmetric ruby
                        # clusters): token window derived from first/last mora.
                        raw_mora_spans = [(float(m[0]), float(m[1])) for m in b]
                        if len(raw_mora_spans) != num_m:
                            raw_mora_spans = [(raw_mora_spans[0][0], raw_mora_spans[-1][1])] * num_m
                        st_val = raw_mora_spans[0][0]
                        en_val = raw_mora_spans[-1][1]
                    else:
                        st_val = float(b[0])
                        en_val = float(b[1])
                        raw_mora_spans = [(st_val, en_val)] * num_m
                    raw_onsets.append(st_val)
                    raw_ends.append(en_val)
                    tok["raw_mora_spans"] = raw_mora_spans
                ev["raw_onsets"] = raw_onsets
                ev["raw_ends"] = raw_ends
                ev["chunk_emission"] = chunk_emission
                ev["chunk_wav_start"] = t_wav_start
                ev["ratio"] = ratio
                if ev["track_type"] == "lead" and raw_ends:
                    prev_lead_release = raw_ends[-1]
                continue

            if ev["track_type"] == "lead":
                # Lead lines were already decoded by the joint chunk-level
                # Viterbi above; only backing events use per-line windows.
                continue

            t_ref = ev["t_ref"]
            if ev["track_type"] == "lead":
                t_floor = max(0.0, prev_lead_release + 0.05)
                is_interlude = (t_ref - prev_lead_release >= 3.0)
                lookback = 1.00 if is_interlude else 0.50
                if is_interlude:
                    detected_onset = find_voice_onset(audio_np, sr, max(t_floor, t_ref - 0.50), t_ref, thresh_db=-46.0)
                    if detected_onset is not None:
                        t_win_start = max(t_floor, detected_onset - 0.05)
                    else:
                        t_win_start = max(t_floor, t_ref - lookback)
                else:
                    t_win_start = max(t_floor, t_ref - lookback)
            else:
                t_win_start = ev["t_win_start"]

            t_win_end = ev["t_win_end"]

            f_start = max(0, int((t_win_start - t_wav_start) * sr / ratio))
            f_end = min(chunk_emission.size(0), int((t_win_end - t_wav_start) * sr / ratio) + 1)
            if f_end - f_start < len(ev["flat_tokens"]):
                f_end = min(chunk_emission.size(0), f_start + len(ev["flat_tokens"]))
            if f_end - f_start < len(ev["flat_tokens"]):
                f_start = max(0, f_end - len(ev["flat_tokens"]))

            line_emission = chunk_emission[f_start:f_end]
            aligned_tokens, scores = aligner._align_emission_and_tokens(
                line_emission, ev["flat_tokens"], blank=blank
            )
            spans = merge_tokens(aligned_tokens, scores, blank=blank)

            cursor = 0
            raw_onsets = []
            raw_ends = []
            for tok in ev["line_tokens_info"]:
                if tok["is_punct"] or not tok["token_seq"]:
                    continue
                c_spans = spans[cursor : cursor + len(tok["token_seq"])]
                cursor += len(tok["token_seq"])
                c_start = t_wav_start + ((f_start + c_spans[0].start) * ratio) / sr
                c_end = t_wav_start + ((f_start + c_spans[-1].end) * ratio) / sr
                raw_onsets.append(c_start)
                raw_ends.append(c_end)

                raw_mora_spans = []
                m_offset = 0
                for m_item in tok.get("mora_info", []):
                    m_len = m_item["len_tokens"]
                    if m_len > 0:
                        m_sp = c_spans[m_offset : m_offset + m_len]
                        m_offset += m_len
                        m_s = t_wav_start + ((f_start + m_sp[0].start) * ratio) / sr
                        m_e = t_wav_start + ((f_start + m_sp[-1].end) * ratio) / sr
                        raw_mora_spans.append((m_s, m_e))
                    else:
                        raw_mora_spans.append((c_start, c_end))
                if not raw_mora_spans:
                    raw_mora_spans = [(c_start, c_end)]
                tok["raw_mora_spans"] = raw_mora_spans

            ev["raw_onsets"] = raw_onsets
            ev["raw_ends"] = raw_ends
            ev["chunk_emission"] = chunk_emission
            ev["chunk_wav_start"] = t_wav_start
            ev["ratio"] = ratio

            if ev["track_type"] == "lead":
                prev_lead_release = raw_ends[-1]

    # ---- Inter-line silence arbitration on the joint decode ----
    # Hard physical evidence separates consecutive lead lines when present:
    # a "no-speech" region (vocal-stem RMS <= -26 dBFS, OR CTC blank
    # dominance - which also catches loud instrumental bleed that carries
    # energy but no voice) lasting >= 0.12s. The previous line cannot
    # sustain through it and the next line cannot start inside it. The
    # joint Viterbi path occasionally hugs the region START instead of its
    # END (residual early-latch on breath gaps / bleed); record hard
    # caps/floors for Pass 2 to enforce.
    def _find_interline_silence(
        wav: np.ndarray,
        sr_: int,
        t0: float,
        t1: float,
        emission: torch.Tensor | None = None,
        t_wav_start: float = 0.0,
        ratio: float = 0.0,
        blank_id: int = -1,
        target_b0: float | None = None,
    ) -> tuple[float, float] | None:
        if t1 <= t0 + 0.12:
            return None
        win_len = int(0.030 * sr_)
        hop_len = max(1, int(0.010 * sr_))
        s0 = max(0, int(t0 * sr_))
        s1 = min(len(wav) - win_len, int(t1 * sr_))
        if s1 <= s0:
            return None
        n_frames = (s1 - s0) // hop_len + 1
        if n_frames < 6:
            return None
        env = np.empty(n_frames, dtype=np.float64)
        for fi in range(n_frames):
            s = s0 + fi * hop_len
            chunk = wav[s : s + win_len]
            env[fi] = 20.0 * np.log10(float(np.sqrt(np.mean(chunk**2))) + 1e-12)
        no_speech = env <= -26.0
        if emission is not None and blank_id >= 0 and ratio > 0:
            emis_argmax = emission.argmax(dim=-1)
            for fi in range(n_frames):
                if no_speech[fi]:
                    continue
                t_frame = (s0 + fi * hop_len) / sr_
                f = int(round((t_frame - t_wav_start) * sr_ / ratio))
                if 0 <= f < emission.size(0) and int(emis_argmax[f]) == blank_id:
                    no_speech[fi] = True
        runs: list[tuple[float, float]] = []
        run_start = None
        for fi in range(n_frames):
            if no_speech[fi]:
                if run_start is None:
                    run_start = fi
            else:
                if run_start is not None:
                    v0 = s0 / sr_ + run_start * hop_len / sr_
                    v1 = s0 / sr_ + fi * hop_len / sr_
                    if v1 - v0 >= 0.12:
                        runs.append((round(v0, 3), round(v1, 3)))
                run_start = None
        if run_start is not None:
            v0 = s0 / sr_ + run_start * hop_len / sr_
            v1 = s1 / sr_
            if v1 - v0 >= 0.12:
                runs.append((round(v0, 3), round(v1, 3)))
        if not runs:
            return None
        if target_b0 is not None:
            return min(runs, key=lambda r: abs(r[1] - target_b0))
        return runs[0]

    lead_seq = [ev for ev in all_events if ev["track_type"] == "lead"]
    lead_seq.sort(key=lambda x: x["lead_idx"])

    def _emission_for(ev_a: dict, ev_b: dict, t: float) -> tuple[torch.Tensor | None, float, float]:
        """Pick the chunk emission (a's or b's) whose wav span covers time t."""
        for ev in (ev_b, ev_a):
            emis = ev.get("chunk_emission")
            if emis is None or not ev.get("ratio"):
                continue
            t_start = float(ev.get("chunk_wav_start", 0.0))
            t_end = t_start + emis.size(0) * float(ev["ratio"]) / sr
            if t_start - 0.05 <= t <= t_end + 0.05:
                return emis, t_start, float(ev["ratio"])
        return None, 0.0, 0.0

    for a_ev, b_ev in zip(lead_seq, lead_seq[1:]):
        a_onsets = a_ev.get("raw_onsets") or []
        b_onsets = b_ev.get("raw_onsets") or []
        if not a_onsets or not b_onsets:
            continue
        b0 = b_onsets[0]
        # Search centered on B's decoded onset: bounded so search cannot reach
        # before A's last token onset (consonant closures before the tail token
        # are intra-line, not inter-line silences).
        w0 = max(0.0, b0 - 1.20)
        if a_onsets:
            w0 = max(w0, a_onsets[-1] + 0.05)
        w1 = min(total_duration_s, b0 + 1.20)
        emis, t_ws, rat = _emission_for(a_ev, b_ev, b0)
        gap = _find_interline_silence(
            audio_np,
            sr,
            w0,
            w1,
            emission=emis,
            t_wav_start=t_ws,
            ratio=rat,
            blank_id=blank,
            target_b0=b0,
        )
        if gap is None:
            continue
        g0, g1 = gap
        # Cross-Silence Anacrusis Absorption (cross-line liaison pickup):
        # When the joint Viterbi path places B's leading MORA(S) fully in the
        # pre-silence voiced region (start before g0, end before g1 - CTC
        # mora ends hug the RMS silence onset since both describe the same
        # physical boundary) and B's remaining moras resume after the silence,
        # the singer has carried B's opening moras into A's tail window:
        #   '...wasurete | DA (pause) KARA IMA DAKE...'  (line-head pickup)
        #   '...sugata | NA (pause) NI wo nozomi...'     (mora-level split)
        # The silence is then an INTRA-line pause, NOT a line boundary:
        # silence_floor would tear the pickup moras off acoustic reality.
        # Dual evidence guards against the early-latch topology the floor
        # exists for: (a) mora-level spans (a multi-mora token like 'risou'
        # legitimately straddles the pause, only its leading moras precede
        # it); (b) the pre-silence mora span must be VOICED - early-latch
        # draws the mora onto breath/bleed silence, a genuine pickup sings it.
        b_mora_spans: list[tuple[float, float]] = []
        for _tok in b_ev.get("line_tokens_info", []):
            if _tok.get("is_punct"):
                continue
            b_mora_spans.extend(_tok.get("raw_mora_spans") or [])

        def _span_voiced(s_v: float, e_v: float) -> bool:
            if e_v <= s_v:
                return False
            mid = 0.5 * (s_v + e_v)
            i0 = int(max(0.0, mid - 0.03) * sr)
            i1 = int(min(len(audio_np), mid + 0.03) * sr)
            if i1 <= i0:
                return False
            r = float(np.sqrt(np.mean(audio_np[i0:i1] ** 2)))
            return r > 10.0 ** (-26.0 / 20.0)

        has_pre_silence_mora = any(
            s <= g0 and e <= g1 - 0.02 and _span_voiced(s, e)
            for s, e in b_mora_spans
        )
        has_post_silence_mora = any(s >= g1 - 0.05 for s, _ in b_mora_spans)
        if has_pre_silence_mora and has_post_silence_mora:
            b_ev["cross_silence_anacrusis"] = True
            continue
        # B must start after a no-speech run that ends near/after its decode
        # The silence must start at or before B's decode (early-latch protection);
        # silences starting significantly after B are intra-line breath pauses or trailing gaps.
        if g0 <= b0 + 0.10 and b0 - 0.10 <= g1 <= b0 + 1.20:
            b_ev["silence_floor"] = g1 + 0.02
        # A cannot sustain through a no-speech run starting near its tail.
        # The silence must start AFTER Line A's last token onset plus minimal duration!
        min_last_dur = max(0.10, 0.10 * (a_ev.get("line_tokens_info", [{}])[-1].get("moras") or 1))
        if g0 >= a_onsets[-1] + min_last_dur:
            a_ev["silence_cap_after"] = g0

    pass1_lead = [ev for ev in all_events if ev["track_type"] == "lead"]
    pass1_lead.sort(key=lambda x: x["lead_idx"])
    pass1_backing = [ev for ev in all_events if ev["track_type"] == "backing"]
    pass1_backing.sort(key=lambda x: x["backing_idx"])

    # -------------------------------------------------------------
    # Pass 2 (Lead Lines): Trailing decay tracking and gap-aware regularization
    # -------------------------------------------------------------
    print("Pass 2: Trailing decay tracking and gap-aware duration regularization for Lead lines...")
    aligned_lines: list[dict] = []
    total_lines = len(pass1_lead)

    for idx in range(total_lines):
        p1 = pass1_lead[idx]
        t_ref = p1["t_ref"]
        raw_text = p1["raw_text"]
        line_tokens_info = p1["line_tokens_info"]
        line_acoustic_gaps: list[dict] = []

        if p1.get("has_explicit_bounds"):
            final_tokens = []
            for tok in line_tokens_info:
                if tok["is_punct"] or tok.get("explicit_bounds") is None:
                    prev_end = final_tokens[-1]["abs_end"] if final_tokens else round(t_ref, 3)
                    final_tokens.append({
                        "text": tok["text"],
                        "ruby": "",
                        "is_punct": True,
                        "abs_start": prev_end,
                        "abs_end": prev_end,
                        "duration": 0.0,
                        "moras": 0,
                        "mora_timings": [],
                    })
                else:
                    b = tok["explicit_bounds"]
                    if _is_mora_spans(b) and not _is_bounds_pair(b):
                        st, en = float(b[0][0]), float(b[-1][1])
                    else:
                        st, en = float(b[0]), float(b[1])
                    dur = round(en - st, 3)
                    mora_list = [m["kana"] for m in tok.get("mora_info", [])]
                    if not mora_list:
                        mora_list = [tok["ruby"] if tok["ruby"] else tok["text"]]
                    raw_m_spans = tok.get("raw_mora_spans", [(st, en)])
                    mora_timings = resolve_mora_timings(st, en, mora_list, raw_m_spans)
                    final_tokens.append({
                        "text": tok["text"],
                        "ruby": tok["ruby"],
                        "is_punct": False,
                        "abs_start": round(st, 3),
                        "abs_end": round(en, 3),
                        "duration": dur,
                        "moras": tok["moras"],
                        "mora_timings": mora_timings,
                    })

            non_punct = [t for t in final_tokens if not t["is_punct"]]
            line_onset = non_punct[0]["abs_start"] if non_punct else t_ref
            line_release = non_punct[-1]["abs_end"] if non_punct else t_ref + 2.0
            line_dur = round(line_release - line_onset, 3)

            for t in final_tokens:
                if not t["is_punct"]:
                    break
                t["abs_start"] = line_onset
                t["abs_end"] = line_onset
            for t in reversed(final_tokens):
                if not t["is_punct"]:
                    break
                t["abs_start"] = line_release
                t["abs_end"] = line_release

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
            continue

        raw_onsets = list(p1["raw_onsets"])
        raw_ends = list(p1["raw_ends"])

        singing_moras = [tok["moras"] for tok in line_tokens_info if not tok["is_punct"]]
        singing_texts = [tok["text"] for tok in line_tokens_info if not tok["is_punct"]]
        singing_tokens = [tok for tok in line_tokens_info if not tok["is_punct"] and tok["token_seq"]]
        last_mora_cap = get_mora_cap(singing_moras[-1] if singing_moras else 1)
        last_singing_tok_id = singing_tokens[-1]["token_seq"][-1] if singing_tokens else None

        # 1. Next Lead line onset - 0.05s
        if idx + 1 < total_lines:
            bound_lead = pass1_lead[idx + 1]["raw_onsets"][0] - 0.05
            next_lead_ref = pass1_lead[idx + 1]["t_ref"]
        else:
            bound_lead = total_duration_s
            next_lead_ref = float("inf")

        # Lead track trailing decay: bounded by subsequent Lead line and antiphonous Backing lines
        bound_backing = total_duration_s
        for b_ev in pass1_backing:
            if b_ev.get("raw_onsets"):
                b_on = float(b_ev["raw_onsets"][0])
                if raw_onsets and b_on > raw_onsets[-1] + 0.10 and b_on < bound_lead:
                    bound_backing = min(bound_backing, b_on + 0.05)
                    break

        max_search_end = min(total_duration_s, bound_lead, bound_backing, raw_onsets[-1] + 6.00)
        silence_cap = p1.get("silence_cap_after")
        if silence_cap is not None:
            max_search_end = min(max_search_end, float(silence_cap))

        # Track trailing decay for the last singing token
        last_raw_end = track_trailing_decay(
            audio_np,
            sr,
            token_start=raw_onsets[-1],
            raw_end=min(raw_ends[-1], max_search_end),
            max_search_end=max_search_end,
            moras=singing_moras[-1] if singing_moras else 1,
            chunk_emission=p1.get("chunk_emission"),
            chunk_wav_start=p1.get("chunk_wav_start", 0.0),
            ratio=p1.get("ratio", 320.0),
            primary_token_id=last_singing_tok_id,
            blank_id=blank,
            is_line_final=True,
            token_ids=list(singing_tokens[-1]["token_seq"]) if singing_tokens else None,
        )

        # Lead line collision guard: cannot start before previous lead line release + 0.05s
        min_lead_onset = round(aligned_lines[-1]["line_release"] + 0.05, 3) if aligned_lines else 0.0
        silence_floor = p1.get("silence_floor")
        if silence_floor is not None:
            min_lead_onset = max(min_lead_onset, round(float(silence_floor), 3))
        if raw_onsets and raw_onsets[0] < min_lead_onset:
            raw_onsets[0] = min_lead_onset
            for k in range(len(raw_onsets) - 1):
                if raw_onsets[k + 1] < raw_onsets[k] + 0.05:
                    raw_onsets[k + 1] = raw_onsets[k] + 0.05

        last_min_dur = max(0.125, (singing_moras[-1] if singing_moras else 1) * 0.10)
        # Fast rap duration adaptation for last_min_dur and raw_onsets backward propagation
        avail_line = max(0.0, last_raw_end - raw_onsets[0])
        req_line_min = sum(max(0.125, m * 0.10) for m in singing_moras)
        scale_k = min(1.0, avail_line / req_line_min) if req_line_min > 0 else 1.0
        eff_last_min = max(0.050, last_min_dur * scale_k)

        last_raw_end = max(raw_onsets[-1] + eff_last_min, last_raw_end)
        last_raw_end = min(max_search_end, last_raw_end)

        # Ensure raw_onsets do not overshoot last_raw_end nor undershoot min_lead_onset
        if raw_onsets and raw_onsets[-1] > last_raw_end - eff_last_min:
            raw_onsets[-1] = last_raw_end - eff_last_min
            for k in range(len(raw_onsets) - 2, -1, -1):
                k_min = max(0.050, max(0.125, singing_moras[k] * 0.10) * scale_k)
                if raw_onsets[k] > raw_onsets[k + 1] - k_min:
                    raw_onsets[k] = raw_onsets[k + 1] - k_min

        if raw_onsets and raw_onsets[0] < min_lead_onset:
            raw_onsets[0] = min_lead_onset
            for k in range(len(raw_onsets) - 1):
                k_min = max(0.050, max(0.125, singing_moras[k] * 0.10) * scale_k)
                if raw_onsets[k + 1] < raw_onsets[k] + k_min:
                    raw_onsets[k + 1] = raw_onsets[k] + k_min

        # Regularize intra-line timing with universal two-pass borrowing
        regularized = regularize_line_timings(
            raw_onsets,
            raw_ends,
            last_raw_end,
            token_moras=singing_moras,
            token_texts=singing_texts,
            audio=audio_np,
            sr=sr,
            base_min_dur=0.125,
            mora_min_dur=0.100,
        )

        # Pass 2.5: phoneme-posterior boundary re-arbitration (lead lines).
        # Fixes long-sustain boundary misallocation, soft line-final tails and
        # harmony-echo onset latches at the acoustic evidence level.
        if idx + 1 < total_lines:
            _next_ev = pass1_lead[idx + 1]
            # Hard acoustic bound: the current line's release extension must
            # NEVER extend into the next line's decoded acoustic onset!
            _next_onset_cap = float(_next_ev["raw_onsets"][0])
        else:
            _next_onset_cap = min(float(total_duration_s), float(last_raw_end) + 8.0)
        if bound_backing < _next_onset_cap:
            _next_onset_cap = bound_backing
        regularized, line_acoustic_gaps = pass2_point5_acoustic_rearbitration(
            regularized,
            singing_tokens,
            audio_np,
            sr,
            chunk_emission=p1.get("chunk_emission"),
            chunk_wav_start=float(p1.get("chunk_wav_start", 0.0)),
            ratio=float(p1.get("ratio", 0.0)),
            blank_id=blank,
            next_lead_onset=_next_onset_cap - 0.05,
            t_ref=float(t_ref),
        )

        final_tokens = []
        reg_it = iter(regularized)
        for tok in line_tokens_info:
            if tok["is_punct"] or not tok["token_seq"]:
                prev_end = final_tokens[-1]["abs_end"] if final_tokens else round(t_ref, 3)
                final_tokens.append({
                    "text": tok["text"],
                    "ruby": "",
                    "is_punct": True,
                    "abs_start": prev_end,
                    "abs_end": prev_end,
                    "duration": 0.0,
                    "moras": 0,
                    "mora_timings": [],
                })
            else:
                st, en, dur = next(reg_it)
                mora_list = [m["kana"] for m in tok.get("mora_info", [])]
                if not mora_list:
                    mora_list = [tok["ruby"] if tok["ruby"] else tok["text"]]
                raw_m_spans = tok.get("raw_mora_spans", [(st, en)])
                mora_timings = resolve_mora_timings(st, en, mora_list, raw_m_spans)
                final_tokens.append({
                    "text": tok["text"],
                    "ruby": tok["ruby"],
                    "is_punct": False,
                    "abs_start": st,
                    "abs_end": en,
                    "duration": dur,
                    "moras": tok["moras"],
                    "mora_timings": mora_timings,
                })

        non_punct = [t for t in final_tokens if not t["is_punct"]]
        line_onset = non_punct[0]["abs_start"] if non_punct else t_ref
        line_release = non_punct[-1]["abs_end"] if non_punct else t_ref + 2.0

        if idx + 1 < total_lines:
            next_lead_onset = _next_onset_cap
            max_lead_release = next_lead_onset - 0.05
            if line_release > max_lead_release:
                line_release = round(max_lead_release, 3)
                if non_punct:
                    non_punct[-1]["abs_end"] = line_release
                    non_punct[-1]["duration"] = round(max(0.060, line_release - non_punct[-1]["abs_start"]), 3)
                    if "mora_timings" in non_punct[-1]:
                        last_tok = non_punct[-1]
                        m_list = [m["kana"] for m in last_tok["mora_timings"]]
                        r_spans = [(m["start"], m["end"]) for m in last_tok["mora_timings"]]
                        last_tok["mora_timings"] = resolve_mora_timings(
                            last_tok["abs_start"], last_tok["abs_end"], m_list, r_spans
                        )

        line_dur = round(line_release - line_onset, 3)

        # Ensure leading punctuation is anchored to line_onset and trailing to line_release
        for t in final_tokens:
            if not t["is_punct"]:
                break
            t["abs_start"] = line_onset
            t["abs_end"] = line_onset
        for t in reversed(final_tokens):
            if not t["is_punct"]:
                break
            t["abs_start"] = line_release
            t["abs_end"] = line_release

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
            "acoustic_gaps": line_acoustic_gaps,
            "status": "success",
        })

    # Sequential lead track collision guard: guarantee gap >= -0.05s between all consecutive lead lines
    for i in range(len(aligned_lines) - 1):
        curr_rel = aligned_lines[i]["line_release"]
        next_ons = aligned_lines[i + 1]["line_onset"]
        if next_ons - curr_rel < -0.05:
            max_rel = round(next_ons - 0.05, 3)
            aligned_lines[i]["line_release"] = max_rel
            aligned_lines[i]["duration"] = round(max_rel - aligned_lines[i]["line_onset"], 3)
            cur_tokens = [t for t in aligned_lines[i]["tokens"] if not t["is_punct"]]
            if cur_tokens:
                cur_tokens[-1]["abs_end"] = max_rel
                cur_tokens[-1]["duration"] = round(max(0.060, max_rel - cur_tokens[-1]["abs_start"]), 3)
            for t in reversed(aligned_lines[i]["tokens"]):
                if not t["is_punct"]:
                    break
                t["abs_start"] = max_rel
                t["abs_end"] = max_rel

    # -------------------------------------------------------------
    # Pass 2.5: Universal tail duration-debt redistribution
    # (floor-clamp signature = CTC onset postponement + regularizer
    #  clamping; rebalance inflated tokens and physically-voiced release)
    # -------------------------------------------------------------
    n_debt_fixed = redistribute_tail_duration_debt(
        aligned_lines,
        audio_np=audio_np,
        sr=sr,
        base_min_dur=0.125,
    )
    if n_debt_fixed:
        print(
            f"Pass 2.5: Tail duration-debt redistribution rebalanced {n_debt_fixed} line(s) "
            f"exhibiting the floor-clamp signature."
        )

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

        if p1.get("has_explicit_bounds"):
            final_tokens = []
            for tok in line_tokens_info:
                if tok["is_punct"] or tok.get("explicit_bounds") is None:
                    prev_end = final_tokens[-1]["abs_end"] if final_tokens else round(t_ref, 3)
                    final_tokens.append({
                        "text": tok["text"],
                        "ruby": "",
                        "is_punct": True,
                        "abs_start": prev_end,
                        "abs_end": prev_end,
                        "duration": 0.0,
                        "moras": 0,
                        "mora_timings": [],
                    })
                else:
                    b = tok["explicit_bounds"]
                    if _is_mora_spans(b) and not _is_bounds_pair(b):
                        st, en = float(b[0][0]), float(b[-1][1])
                    else:
                        st, en = float(b[0]), float(b[1])
                    dur = round(en - st, 3)
                    mora_list = [m["kana"] for m in tok.get("mora_info", [])]
                    if not mora_list:
                        mora_list = [tok["ruby"] if tok["ruby"] else tok["text"]]
                    raw_m_spans = tok.get("raw_mora_spans", [(st, en)])
                    mora_timings = resolve_mora_timings(st, en, mora_list, raw_m_spans)
                    final_tokens.append({
                        "text": tok["text"],
                        "ruby": tok["ruby"],
                        "is_punct": False,
                        "abs_start": round(st, 3),
                        "abs_end": round(en, 3),
                        "duration": dur,
                        "moras": tok["moras"],
                        "mora_timings": mora_timings,
                    })

            non_punct = [t for t in final_tokens if not t["is_punct"]]
            line_onset = non_punct[0]["abs_start"] if non_punct else t_ref
            line_release = non_punct[-1]["abs_end"] if non_punct else t_ref + 2.0
            line_dur = round(line_release - line_onset, 3)

            for t in final_tokens:
                if not t["is_punct"]:
                    break
                t["abs_start"] = line_onset
                t["abs_end"] = line_onset
            for t in reversed(final_tokens):
                if not t["is_punct"]:
                    break
                t["abs_start"] = line_release
                t["abs_end"] = line_release

            backing_aligned_lines.append({
                "line_index": b_idx + 1,
                "track_type": "backing",
                "parent_line_index": parent_idx,
                "raw_text": raw_text,
                "t_lrc": round(t_ref, 3),
                "t_acoustic_onset": round(line_onset, 3),
                "line_onset": round(line_onset, 3),
                "line_release": round(line_release, 3),
                "duration": line_dur,
                "tokens": final_tokens,
                "status": "success",
            })
            continue

        raw_onsets = list(p1["raw_onsets"])
        raw_ends = list(p1["raw_ends"])

        singing_moras = [tok["moras"] for tok in line_tokens_info if not tok["is_punct"]]
        singing_texts = [tok["text"] for tok in line_tokens_info if not tok["is_punct"]]
        singing_tokens = [tok for tok in line_tokens_info if not tok["is_punct"] and tok["token_seq"]]
        last_mora_cap = get_mora_cap(singing_moras[-1] if singing_moras else 1)
        last_singing_tok_id = singing_tokens[-1]["token_seq"][-1] if singing_tokens else None

        # 1. Next Lead line onset bounding (STRICT upper bound: next_lead_onset - 0.05s)
        lead_by_idx = {l["line_index"]: l for l in aligned_lines}
        next_lead_onset = total_duration_s
        if parent_idx is not None and (parent_idx + 2) in lead_by_idx:
            next_lead_onset = lead_by_idx[parent_idx + 2]["line_onset"]
        else:
            sorted_leads = sorted(aligned_lines, key=lambda l: l.get("line_onset", 0.0))
            for ll in sorted_leads:
                if ll.get("line_onset", 0.0) >= p1["raw_onsets"][-1] - 0.05 or ll.get("t_lrc", 0.0) > t_ref:
                    next_lead_onset = ll["line_onset"]
                    break
        bound_lead = next_lead_onset - 0.05

        # 2. Next Backing line bound
        subsequent_backings = [
            pb for pb in pass1_backing
            if pb["t_ref"] > p1["t_ref"]
        ]
        if subsequent_backings:
            bound_backing = subsequent_backings[0]["raw_onsets"][0] - 0.05
        else:
            bound_backing = total_duration_s

        # 3. Trailing decay boundary constrained by track bounds and generous vocal trailing limit (up to 6.00s)
        max_search_end = min(total_duration_s, bound_lead, bound_backing, raw_onsets[-1] + 6.00)

        last_raw_end = track_trailing_decay(
            audio_np,
            sr,
            token_start=raw_onsets[-1],
            raw_end=min(raw_ends[-1], max_search_end),
            max_search_end=max_search_end,
            moras=singing_moras[-1] if singing_moras else 1,
            chunk_emission=p1.get("chunk_emission"),
            chunk_wav_start=p1.get("chunk_wav_start", 0.0),
            ratio=p1.get("ratio", 320.0),
            primary_token_id=last_singing_tok_id,
            blank_id=blank,
            is_line_final=True,
        )

        last_min_dur = max(0.125, (singing_moras[-1] if singing_moras else 1) * 0.10)
        # Fast rap duration adaptation for last_min_dur and raw_onsets backward propagation
        avail_line = max(0.0, last_raw_end - raw_onsets[0])
        req_line_min = sum(max(0.125, m * 0.10) for m in singing_moras)
        scale_k = min(1.0, avail_line / req_line_min) if req_line_min > 0 else 1.0
        eff_last_min = last_min_dur * scale_k

        last_raw_end = max(raw_onsets[-1] + eff_last_min, last_raw_end)
        last_raw_end = min(max_search_end, last_raw_end)

        if raw_onsets[-1] > last_raw_end - eff_last_min:
            raw_onsets[-1] = last_raw_end - eff_last_min
            for k in range(len(raw_onsets) - 2, -1, -1):
                k_min = max(0.125, singing_moras[k] * 0.10) * scale_k
                if raw_onsets[k] > raw_onsets[k + 1] - k_min:
                    raw_onsets[k] = raw_onsets[k + 1] - k_min

        min_backing_onset = round(backing_aligned_lines[-1]["line_release"] + 0.05, 3) if backing_aligned_lines else 0.0
        if raw_onsets and raw_onsets[0] < min_backing_onset:
            raw_onsets[0] = min_backing_onset
            for k in range(len(raw_onsets) - 1):
                k_min = max(0.050, max(0.125, singing_moras[k] * 0.10) * scale_k)
                if raw_onsets[k + 1] < raw_onsets[k] + k_min:
                    raw_onsets[k + 1] = raw_onsets[k] + k_min

        regularized = regularize_line_timings(
            raw_onsets,
            raw_ends,
            last_raw_end,
            token_moras=singing_moras,
            token_texts=singing_texts,
            audio=audio_np,
            sr=sr,
            base_min_dur=0.125,
            mora_min_dur=0.100,
        )

        final_tokens = []
        reg_it = iter(regularized)
        for tok in line_tokens_info:
            if tok["is_punct"] or not tok["token_seq"]:
                prev_end = final_tokens[-1]["abs_end"] if final_tokens else round(t_ref, 3)
                final_tokens.append({
                    "text": tok["text"],
                    "ruby": "",
                    "is_punct": True,
                    "abs_start": prev_end,
                    "abs_end": prev_end,
                    "duration": 0.0,
                    "moras": 0,
                    "mora_timings": [],
                })
            else:
                st, en, dur = next(reg_it)
                mora_list = [m["kana"] for m in tok.get("mora_info", [])]
                if not mora_list:
                    mora_list = [tok["ruby"] if tok["ruby"] else tok["text"]]
                raw_m_spans = tok.get("raw_mora_spans", [(st, en)])
                mora_timings = resolve_mora_timings(st, en, mora_list, raw_m_spans)
                final_tokens.append({
                    "text": tok["text"],
                    "ruby": tok["ruby"],
                    "is_punct": False,
                    "abs_start": st,
                    "abs_end": en,
                    "duration": dur,
                    "moras": tok["moras"],
                    "mora_timings": mora_timings,
                })

        non_punct = [t for t in final_tokens if not t["is_punct"]]
        line_onset = non_punct[0]["abs_start"] if non_punct else t_ref
        line_release = non_punct[-1]["abs_end"] if non_punct else t_ref + 2.0

        # Strict collision guard assertion
        if line_release > bound_lead:
            line_release = round(bound_lead, 3)
            if non_punct:
                non_punct[-1]["abs_end"] = line_release
                non_punct[-1]["duration"] = round(line_release - non_punct[-1]["abs_start"], 3)
                if "mora_timings" in non_punct[-1]:
                    last_tok = non_punct[-1]
                    m_list = [m["kana"] for m in last_tok["mora_timings"]]
                    r_spans = [(m["start"], m["end"]) for m in last_tok["mora_timings"]]
                    last_tok["mora_timings"] = resolve_mora_timings(
                        last_tok["abs_start"], last_tok["abs_end"], m_list, r_spans
                    )

        line_dur = round(line_release - line_onset, 3)

        # Ensure leading punctuation is anchored to line_onset and trailing to line_release
        for t in final_tokens:
            if not t["is_punct"]:
                break
            t["abs_start"] = line_onset
            t["abs_end"] = line_onset
        for t in reversed(final_tokens):
            if not t["is_punct"]:
                break
            t["abs_start"] = line_release
            t["abs_end"] = line_release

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
        "project",
        type=Path,
        nargs="?",
        default=None,
        help="Path to song project directory (e.g. projects/<song_slug>)",
    )
    parser.add_argument(
        "--vocal",
        type=Path,
        default=None,
        help="Path to clean vocal.wav stem",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path to output aligned_full.json",
    )
    args = parser.parse_args()

    if not args.project:
        parser.error("project directory is required.")

    project_dir = args.project.resolve()
    vocal_path = args.vocal or (project_dir / "01_audio" / "vocal.wav")
    output_path = args.output or (project_dir / "02_lyrics" / "aligned_full.json")

    align_all_lines(vocal_path, output_path, project_dir=project_dir)


if __name__ == "__main__":
    main()
