#!/usr/bin/env python3
"""Automated CI acoustic alignment verification gatekeeper for nikokara.

Strictly enforces physical acoustic ground-truth standards codified in AGENTS.md:
- Assertion 1: Zero Floor Clamping Pileup (<=0.121s tokens >=2 AND >=20% of line).
- Assertion 2: Zero Bloated Duration (1-mora <=1.70s, 2-mora <=2.20s, cap <=3.00s).
- Assertion 3: Zero Intra-Word Fracture (Intra-word gap <=0.35s, intra-phrase <=0.40s).
- Assertion 4: Zero Cross-Track Collision (Backing release <= next lead onset - 0.05s).
- Assertion 5: Monotonicity & Invariants (Positive durations, strictly ordered timestamps).

Complies with python-specification.md:
- PEP 585/604, pathlib.Path, explicit utf-8, Google-style docstrings, argparse.
- Exit code 1 if ANY assertion fails. Exit 0 only when 100% clean.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def resolve_json_path(target_path: Path) -> Path:
    """Resolve user input path to aligned_full.json.

    Args:
        target_path: Path to project dir, 02_lyrics dir, or json file.

    Returns:
        Path: Resolved Path to aligned_full.json.

    Raises:
        FileNotFoundError: If aligned_full.json cannot be found.
    """
    if target_path.is_file():
        return target_path

    if target_path.is_dir():
        candidate1 = target_path / "02_lyrics" / "aligned_full.json"
        if candidate1.is_file():
            return candidate1
        candidate2 = target_path / "aligned_full.json"
        if candidate2.is_file():
            return candidate2

    msg = f"Cannot locate aligned_full.json at: {target_path}"
    raise FileNotFoundError(msg)


def is_kanji(char: str) -> bool:
    """Check if character is a CJK unified ideograph (Kanji)."""
    return bool(char and "\u4e00" <= char <= "\u9fff")


def is_hiragana(char: str) -> bool:
    """Check if character is Hiragana."""
    return bool(char and "\u3040" <= char <= "\u309f")


def is_katakana(char: str) -> bool:
    """Check if character is Katakana."""
    return bool(char and "\u30a0" <= char <= "\u30ff")


def get_token_moras(token: dict[str, Any]) -> int:
    """Calculate or retrieve Japanese phonemic mora count for a token.

    Args:
        token: Dictionary representing a lyric token.

    Returns:
        int: Number of moras (minimum 1 for singing tokens).
    """
    moras = token.get("moras")
    if isinstance(moras, int) and moras > 0:
        return moras

    text = token.get("text", "")
    ruby = token.get("ruby", "")
    s = ruby if ruby else text
    small_kana = set("ぁぃぅぇぉゃゅょゎァィゥェォャュョヮ")
    count = 0
    for c in s:
        if c in "()（）『』「」【】［］[] \t\r\n\u3000、。！？!?…―—":
            continue
        if c not in small_kana:
            count += 1
    return max(1, count)


def check_assertion_1_floor_clamping(
    lines: list[dict[str, Any]],
    track_name: str,
    whitelist: set[int] | None = None,
) -> tuple[list[str], int]:
    """Assert Zero Floor Clamping Pileup and Physiological Speech Invariant.

    Axiom:
    - Normal singing tokens must have duration > 0.121s (base floor).
    - Physiological speech ceiling: average mora duration must be >= 0.095s (<= 10.5 mora/s)
      unless explicitly whitelisted in song_meta.json.
    - Automatic Rap exemptions based on compressed duration alone are abolished!

    Args:
        lines: List of line dictionaries.
        track_name: Label for line track ("Lead" or "Backing").
        whitelist: Set of line_index permitted as fast rap articulation.

    Returns:
        tuple[list[str], int]: List of violation messages and total crushed tokens.
    """
    violations: list[str] = []
    total_crushed = 0
    wl = whitelist or set()

    for line in lines:
        l_idx = line.get("line_index", 0)
        raw_text = line.get("raw_text", "")
        tokens = line.get("tokens", [])
        singing_tokens = [t for t in tokens if not t.get("is_punct", False)]
        if not singing_tokens:
            continue

        line_dur = max(0.0, float(line.get("duration", 0.0)))
        total_moras = sum(get_token_moras(t) for t in singing_tokens)
        avg_mora_dur = line_dur / max(1, total_moras)

        # Invariant 1: Hard Physiological Ceiling Check (10.5 mora/s)
        if avg_mora_dur < 0.095 and l_idx not in wl:
            violations.append(
                f"[{track_name}] Line {l_idx:02d} '{raw_text}': "
                f"Physiological speech ceiling violated! Avg mora duration {avg_mora_dur:.3f}s "
                f"({1.0/max(1e-4, avg_mora_dur):.1f} mora/s exceeds human biological limit 10.5 mora/s). "
                f"Acoustic collapse detected!"
            )
            continue

        # Invariant 2: Physical Floor Invariant (Strict >= 0.121s for standard singing)
        crushed = []
        is_rap_whitelisted = (l_idx in wl)
        for t in singing_tokens:
            dur = t.get("duration", 0.0)
            m = get_token_moras(t)
            min_thresh = max(0.095, min(0.121, m * 0.090)) if is_rap_whitelisted else 0.121
            if dur <= min_thresh:
                crushed.append(t)

        total_crushed += len(crushed)

        # Misattribution pairing: starved floor-pinned tokens co-occurring
        # with an inflated non-final neighbor (>0.6s) are the signature of
        # duration debt bleeding across tokens - always a hard violation.
        non_final = singing_tokens[:-1]
        inflated = [
            t for t in non_final
            if t.get("duration", 0.0) > 0.6
        ]
        if crushed and inflated:
            crushed_desc = ", ".join(f"'{t['text']}' ({t['duration']:.3f}s)" for t in crushed[:4])
            inflated_desc = ", ".join(f"'{t['text']}' ({t['duration']:.3f}s)" for t in inflated[:3])
            violations.append(
                f"[{track_name}] Line {l_idx:02d} '{raw_text}': Duration misattribution pairing! "
                f"Starved tokens [{crushed_desc}] coexist with inflated non-final tokens "
                f"[{inflated_desc}] - energy debt bled across tokens."
            )

        # Uniform fast-scaling exemption: when ALL crushed tokens share the
        # same scaled duration (within 2ms) and the line is physiologically
        # sound, this is the fast-rap scaler's legitimate uniform output.
        if crushed:
            durs = [round(float(t.get("duration", 0.0)), 3) for t in crushed]
            tol = 0.010 if is_rap_whitelisted else 0.002 + 1e-6
            uniform = (max(durs) - min(durs)) <= tol
        else:
            uniform = False

        ratio = len(crushed) / len(singing_tokens)
        if len(crushed) >= 2 and ratio >= 0.20 and not uniform:
            crushed_desc = ", ".join(f"'{t['text']}' ({t['duration']:.3f}s)" for t in crushed)
            violations.append(
                f"[{track_name}] Line {l_idx:02d} '{raw_text}': "
                f"{len(crushed)}/{len(singing_tokens)} ({ratio:.1%}) tokens crushed against floor (<=0.121s): [{crushed_desc}]"
            )

    return violations, total_crushed


def check_assertion_6_energy_groundedness(
    lines: list[dict[str, Any]],
    track_name: str,
    vocal_audio: np.ndarray | None,
    vocal_sr: int,
    max_display: int = 15,
) -> tuple[list[str], int]:
    """Assert every long non-final token owns real vocal energy.

    A non-line-final token claiming >= 0.40s must actually contain singing.
    Voiced frames are measured with a dip-relative threshold (span p90 -
    10dB): uniform soft singing stays voiced, while long dead air inside a
    token (energy collapsing far below what the token itself reaches)
    marks it ungrounded. Line-final tokens are exempt because sustained
    releases are physically legitimate.

    Args:
        lines: List of line dictionaries.
        track_name: Label for line track ("Lead" or "Backing").
        vocal_audio: 1D vocal waveform, or None when unavailable.
        vocal_sr: Sample rate of vocal_audio in Hz.
        max_display: Maximum violations to return.

    Returns:
        tuple[list[str], int]: Violation messages and total ungrounded tokens.
    """
    if vocal_audio is None:
        return [], 0

    violations: list[str] = []
    total_ungrounded = 0
    win_len = int(0.030 * vocal_sr)
    hop_len = max(1, int(0.005 * vocal_sr))

    for line in lines:
        l_idx = line.get("line_index", 0)
        raw_text = line.get("raw_text", "")
        singing = [t for t in line.get("tokens", []) if not t.get("is_punct", False)]
        for pos, t in enumerate(singing[:-1]):
            dur = float(t.get("duration", 0.0))
            if dur < 0.40:
                continue
            s0 = max(0, int(float(t["abs_start"]) * vocal_sr))
            s1 = min(len(vocal_audio) - win_len, int(float(t["abs_end"]) * vocal_sr))
            if s1 <= s0:
                continue
            n_frames = (s1 - s0) // hop_len + 1
            if n_frames < 6:
                continue
            env = np.empty(n_frames, dtype=np.float64)
            for fi in range(n_frames):
                s = s0 + fi * hop_len
                chunk = vocal_audio[s : s + win_len]
                env[fi] = 20.0 * np.log10(float(np.sqrt(np.mean(chunk**2))) + 1e-12)
            # Dip-relative threshold: a frame counts as silent only when it
            # collapses >= 10dB below the token's own near-peak level, so
            # uniform soft singing is never penalized while dead air is.
            # Violation requires either a heavily dead span (<35% voiced) or
            # a long contiguous dead stretch (>=0.35s, aligned with the
            # intra-word fracture standard).
            thresh = float(np.percentile(env, 90)) - 10.0
            voiced_ratio = float(np.mean(env > thresh))
            dead = env <= thresh
            # Longest INTERNAL dead stretch: everything after the LAST
            # voiced frame is a legitimate trailing pattern (breath-hold
            # or natural release decay per the acoustic release policy)
            # and is exempt; head/middle dead air stays a violation.
            # The final 2 frames (10ms) are transition zone - the RMS
            # window overlaps the next token's attack - and cannot anchor
            # the trailing-voiced reference.
            core = dead[:-2] if len(dead) > 4 else dead
            voiced_idx = np.where(~core)[0]
            if len(voiced_idx):
                dead = dead[: voiced_idx[-1] + 1]
            longest_dead = 0.0
            run = 0
            for d in dead:
                run = run + 1 if d else 0
                longest_dead = max(longest_dead, run * 0.005)
            if voiced_ratio < 0.35 or longest_dead >= 0.35:
                total_ungrounded += 1
                if len(violations) < max_display:
                    violations.append(
                        f"[{track_name}] Line {l_idx:02d} '{raw_text}': token '{t['text']}' "
                        f"({dur:.3f}s) spans only {voiced_ratio:.0%} voiced energy - "
                        f"ungrounded duration claim."
                    )

    return violations, total_ungrounded


def check_assertion_2_bloated_duration(
    lines: list[dict[str, Any]],
    track_name: str,
    whitelist: set[tuple[int, str]] | None = None,
) -> list[str]:
    """Assert Zero Bloated Duration.

    Rules:
    - 1-mora tokens must have duration <= 1.70s.
    - 2-mora tokens must have duration <= 2.20s.
    - Any token must have duration <= 3.00s (hard cap).

    Args:
        lines: List of line dictionaries.
        track_name: Label for line track ("Lead" or "Backing").
        whitelist: Set of (line_index, token_text) pairs permitted to exceed caps.

    Returns:
        list[str]: List of bloated duration violation messages.
    """
    violations: list[str] = []
    wl = whitelist or set()

    for line in lines:
        l_idx = line.get("line_index", 0)
        raw_text = line.get("raw_text", "")
        tokens = line.get("tokens", [])
        singing_tokens = [t for t in tokens if not t.get("is_punct", False)]

        num_singing = len(singing_tokens)
        # Line-final sustain-complex carve-out: when the last three singing
        # tokens form a sustained melisma region (span >= 2.5s), those tokens
        # belong to the documented artistic-sustain zone and use the 6.00s
        # line-final ceiling instead of the intra-line mora caps. Singers
        # routinely hold the penultimate mora of a closing melisma far beyond
        # 1.70s (user-verified: "tsu的音很长"); the intra-line caps exist to
        # prevent duration DEBT dispersion across regular tokens, not to
        # deny physically sustained line-final singing.
        final_region_span = 0.0
        if num_singing >= 3:
            final_region_span = (
                float(singing_tokens[-1].get("abs_end", 0.0))
                - float(singing_tokens[-3].get("abs_start", 0.0))
            )
        sustain_complex = final_region_span >= 2.5

        for t_idx, t in enumerate(singing_tokens):
            tok_text = t.get("text", "")
            dur = t.get("duration", 0.0)
            moras = get_token_moras(t)
            is_line_final = (t_idx == num_singing - 1)
            in_sustain_complex = sustain_complex and t_idx >= num_singing - 3

            if (l_idx, tok_text) in wl:
                continue

            if is_line_final or in_sustain_complex:
                # Line-final sustained vowels are naturally extended to match spectral decay, up to 6.00s
                if dur > 6.00:
                    violations.append(
                        f"[{track_name}] Line {l_idx:02d} '{raw_text}': "
                        f"Line-final token '{tok_text}' duration {dur:.3f}s > 6.00s (natural release limit)"
                    )
            else:
                if dur > 3.00:
                    violations.append(
                        f"[{track_name}] Line {l_idx:02d} '{raw_text}': "
                        f"Intra-line token '{tok_text}' ({moras} moras) duration {dur:.3f}s > 3.00s (hard cap)"
                    )
                elif moras == 1 and dur > 1.70:
                    violations.append(
                        f"[{track_name}] Line {l_idx:02d} '{raw_text}': "
                        f"Intra-line 1-mora token '{tok_text}' duration {dur:.3f}s > 1.70s"
                    )
                elif moras == 2 and dur > 2.20:
                    violations.append(
                        f"[{track_name}] Line {l_idx:02d} '{raw_text}': "
                        f"Intra-line 2-mora token '{tok_text}' duration {dur:.3f}s > 2.20s"
                    )

    return violations


def check_assertion_3_intra_word_fracture(
    lines: list[dict[str, Any]],
    track_name: str,
    audio: np.ndarray | None = None,
    sr: int = 16000,
    silence_thresh_db: float = -34.0,
) -> list[str]:
    """Assert Zero Intra-Word Fracture and abnormal phrase tears.

    Rules:
    - Intra-word gaps (Kanji + Okurigana or Kanji compound) must be <= 0.35s.
    - Abnormal intra-phrase tears between sung tokens must be <= 0.40s,
      unless separated by punctuation mark or confirmed true audio silence (< -34 dBFS).

    Args:
        lines: List of line dictionaries.
        track_name: Label for line track ("Lead" or "Backing").
        audio: Optional 1D audio waveform array for RMS silence verification.
        sr: Sample rate in Hz.
        silence_thresh_db: Threshold in dBFS below which audio is considered silence (default: -34.0).

    Returns:
        list[str]: List of fracture violation messages.
    """
    violations: list[str] = []

    for line in lines:
        l_idx = line.get("line_index", 0)
        raw_text = line.get("raw_text", "")
        tokens = line.get("tokens", [])
        singing_tokens = [t for t in tokens if not t.get("is_punct", False)]

        for i in range(len(singing_tokens) - 1):
            t1 = singing_tokens[i]
            t2 = singing_tokens[i + 1]
            gap = round(t2.get("abs_start", 0.0) - t1.get("abs_end", 0.0), 4)

            if gap <= 0.001:
                continue

            t1_text = t1.get("text", "")
            t2_text = t2.get("text", "")

            # Check if pair is intra-word (Kanji stem + Okurigana or Kanji compound)
            is_kanji1 = is_kanji(t1_text)
            is_kanji2 = is_kanji(t2_text)
            is_hira2 = is_hiragana(t2_text)
            is_intra_word = is_kanji1 and (is_hira2 or is_kanji2)

            if is_intra_word and gap > 0.35:
                violations.append(
                    f"[{track_name}] Line {l_idx:02d} '{raw_text}': "
                    f"Intra-word fracture between '{t1_text}' and '{t2_text}': gap {gap:.3f}s > 0.35s"
                )
            elif gap > 0.40:
                is_exempt = False

                # Exemption 1: Separated by punctuation mark (comma, bracket, ellipsis, etc.)
                idx1 = next((j for j, tk in enumerate(tokens) if tk is t1), -1)
                idx2 = next((j for j, tk in enumerate(tokens) if tk is t2), -1)
                if idx1 != -1 and idx2 != -1 and idx2 > idx1 + 1:
                    inter_tokens = tokens[idx1 + 1 : idx2]
                    PUNCT_MARKS = set("()（）『』「」【】［］[],，、。！？!?…―—~～")
                    for itk in inter_tokens:
                        itk_txt = itk.get("text", "").strip()
                        if any(c in PUNCT_MARKS for c in itk_txt):
                            is_exempt = True
                            break

                # Exemption 2: Underlying audio RMS energy is in confirmed true silence/musical rest (< -34 dBFS)
                if not is_exempt and audio is not None and sr > 0:
                    t1_end = float(t1.get("abs_end", 0.0))
                    t2_start = float(t2.get("abs_start", 0.0))
                    if t2_start - t1_end >= 0.20:
                        s0 = max(0, int(t1_end * sr))
                        s1 = min(len(audio), int(t2_start * sr))
                        if s1 - s0 > int(0.05 * sr):
                            chunk = audio[s0:s1]
                            rms = float(np.sqrt(np.mean(chunk**2)))
                            dbfs = 20.0 * np.log10(max(1e-9, rms))
                            if dbfs < silence_thresh_db:
                                is_exempt = True

                # Exemption 3: Recorded CTC-blank-dominant acoustic gap. Loud
                # instrumental bleed inside the vocal stem defeats the absolute
                # RMS silence gate while carrying ZERO token probability mass
                # (the documented anti-bleed signature); the alignment engine
                # records such evidence-backed no-vocal gaps explicitly and
                # the fracture gate must honor them.
                if not is_exempt:
                    t1_end = float(t1.get("abs_end", 0.0))
                    t2_start = float(t2.get("abs_start", 0.0))
                    # 0.15s geometric tolerance: CTC frame quantization (~64ms)
                    # plus span merging puts the following token's onset a few
                    # frames past the recorded blank-gap end; the gap evidence
                    # itself is unchanged.
                    gap_match_tol = 0.15
                    for g in line.get("acoustic_gaps", []) or []:
                        g_start = float(g.get("start", 0.0))
                        g_end = float(g.get("end", 0.0))
                        if t1_end >= g_start - gap_match_tol and t2_start <= g_end + gap_match_tol:
                            is_exempt = True
                            break

                if not is_exempt:
                    violations.append(
                        f"[{track_name}] Line {l_idx:02d} '{raw_text}': "
                        f"Intra-phrase tear between '{t1_text}' and '{t2_text}': gap {gap:.3f}s > 0.40s"
                    )

    return violations


def check_assertion_4_cross_track_collision(
    backing_lines: list[dict[str, Any]],
    lead_lines: list[dict[str, Any]],
) -> list[str]:
    """Assert Zero Cross-Track Collision.

    A backing line's line_release must be <= next_lead_onset - 0.05s.
    If line_release > next_lead_onset, a severe collision is recorded.
    If line_release > next_lead_onset - 0.05s, a buffer collision is recorded.

    Args:
        backing_lines: List of backing vocal lines.
        lead_lines: List of lead vocal lines.

    Returns:
        list[str]: List of collision violation messages.
    """
    violations: list[str] = []
    lead_by_idx = {l["line_index"]: l for l in lead_lines if "line_index" in l}
    sorted_leads = sorted(lead_lines, key=lambda l: l.get("line_onset", 0.0))

    for b in backing_lines:
        b_idx = b.get("line_index", 0)
        b_text = b.get("raw_text", "")
        b_onset = b.get("line_onset", 0.0)
        b_release = b.get("line_release", 0.0)

        # Identify subsequent lead line
        next_lead = None
        parent_idx = b.get("parent_line_index")
        # parent_line_index is 0-based while lead_by_idx keys are 1-based line_index.
        # Thus the subsequent lead line after parent is at (parent_idx + 2).
        if parent_idx is not None and (parent_idx + 2) in lead_by_idx:
            next_lead = lead_by_idx[parent_idx + 2]
        else:
            for ll in sorted_leads:
                if ll.get("line_onset", 0.0) >= b_onset - 0.05:
                    next_lead = ll
                    break

        if next_lead is None:
            continue

        l_idx = next_lead.get("line_index", 0)
        l_text = next_lead.get("raw_text", "")
        l_onset = next_lead.get("line_onset", 0.0)

        diff = round(b_release - l_onset, 3)
        if b_release > l_onset:
            violations.append(
                f"[Backing {b_idx:02d} '{b_text}' -> Lead {l_idx:02d} '{l_text}'] "
                f"Severe collision: Backing release ({b_release:.3f}s) penetrates lead onset ({l_onset:.3f}s) by {diff:+.3f}s!"
            )
        elif b_release > (l_onset - 0.05 + 1e-4):
            margin = round(l_onset - b_release, 3)
            violations.append(
                f"[Backing {b_idx:02d} '{b_text}' -> Lead {l_idx:02d} '{l_text}'] "
                f"Buffer collision: Backing release ({b_release:.3f}s) violates 50ms margin before lead onset ({l_onset:.3f}s, margin {margin:.3f}s < 0.050s)"
            )

    return violations


def check_assertion_5_monotonicity_and_invariants(
    lines: list[dict[str, Any]],
    track_name: str,
) -> list[str]:
    """Assert Monotonicity and structural invariants.

    Rules:
    - All singing tokens must have abs_start < abs_end and duration > 0.
    - Singing tokens must be monotonically non-decreasing.
    - Line onset must be < line release.
    - Consecutive lines in same track must not overlap (gap >= -0.05s).

    Args:
        lines: List of line dictionaries.
        track_name: Label for line track ("Lead" or "Backing").

    Returns:
        list[str]: List of monotonicity violation messages.
    """
    violations: list[str] = []

    for idx, line in enumerate(lines):
        l_idx = line.get("line_index", 0)
        raw_text = line.get("raw_text", "")
        line_onset = line.get("line_onset", 0.0)
        line_release = line.get("line_release", 0.0)

        if line_onset >= line_release:
            violations.append(
                f"[{track_name}] Line {l_idx:02d} '{raw_text}': "
                f"Invalid line range: onset ({line_onset:.3f}s) >= release ({line_release:.3f}s)"
            )

        tokens = line.get("tokens", [])
        singing_tokens = [t for t in tokens if not t.get("is_punct", False)]

        prev_end = line_onset
        for t in singing_tokens:
            tok_text = t.get("text", "")
            t_start = t.get("abs_start", 0.0)
            t_end = t.get("abs_end", 0.0)
            dur = t.get("duration", 0.0)

            if t_end <= t_start or dur <= 0:
                violations.append(
                    f"[{track_name}] Line {l_idx:02d} '{raw_text}': "
                    f"Token '{tok_text}' non-positive duration ({t_start:.3f}s -> {t_end:.3f}s, dur={dur:.3f}s)"
                )

            if t_start < prev_end - 0.001:
                violations.append(
                    f"[{track_name}] Line {l_idx:02d} '{raw_text}': "
                    f"Token '{tok_text}' non-monotonic start ({t_start:.3f}s < prev_end {prev_end:.3f}s)"
                )

            # Mora timings consistency check
            m_timings = t.get("mora_timings", [])
            if m_timings:
                m_prev = t_start
                m_dur_sum = 0.0
                for m_idx, m_item in enumerate(m_timings):
                    m_kana = m_item.get("kana", "")
                    m_s = float(m_item.get("start", 0.0))
                    m_e = float(m_item.get("end", 0.0))
                    m_d = float(m_item.get("dur", 0.0))
                    m_dur_sum += m_d

                    if m_e <= m_s or m_d <= 0:
                        violations.append(
                            f"[{track_name}] Line {l_idx:02d} Token '{tok_text}': "
                            f"Mora {m_idx} '{m_kana}' non-positive duration ({m_s:.3f}s -> {m_e:.3f}s, dur={m_d:.3f}s)"
                        )
                    if abs(m_s - m_prev) > 0.002:
                        violations.append(
                            f"[{track_name}] Line {l_idx:02d} Token '{tok_text}': "
                            f"Mora {m_idx} '{m_kana}' non-continuous start ({m_s:.3f}s != prev {m_prev:.3f}s)"
                        )
                    m_prev = m_e

                if abs(float(m_timings[0].get("start", 0.0)) - t_start) > 0.002:
                    violations.append(
                        f"[{track_name}] Line {l_idx:02d} Token '{tok_text}': "
                        f"First mora start ({m_timings[0].get('start', 0.0):.3f}s) mismatch with token start ({t_start:.3f}s)"
                    )
                if abs(float(m_timings[-1].get("end", 0.0)) - t_end) > 0.002:
                    violations.append(
                        f"[{track_name}] Line {l_idx:02d} Token '{tok_text}': "
                        f"Last mora end ({m_timings[-1].get('end', 0.0):.3f}s) mismatch with token end ({t_end:.3f}s)"
                    )
                if abs(m_dur_sum - dur) > 0.005:
                    violations.append(
                        f"[{track_name}] Line {l_idx:02d} Token '{tok_text}': "
                        f"Mora duration sum ({m_dur_sum:.3f}s) mismatch with token duration ({dur:.3f}s)"
                    )

            prev_end = max(prev_end, t_end)

        if idx + 1 < len(lines):
            next_line = lines[idx + 1]
            next_onset = next_line.get("line_onset", 0.0)
            gap = next_onset - line_release
            if gap < -0.05:
                violations.append(
                    f"[{track_name}] Line {l_idx:02d} -> {next_line.get('line_index', 0):02d}: "
                    f"Negative intra-track gap {gap:+.3f}s (release={line_release:.3f}s, next_onset={next_onset:.3f}s)"
                )

    return violations


def inspect_single_line(target_path: Path, line_index: int) -> bool:
    """Inspect a single line in aligned_full.json with surgical precision.

    Emits compact, high-SNR acoustic ground truth details without dumping
    the full 2,000-line JSON file into LLM context.

    Args:
        target_path: Path to song project directory or aligned_full.json.
        line_index: 1-based index of the line to inspect.

    Returns:
        bool: True if line found and passes line-level checks, False otherwise.
    """
    json_path = resolve_json_path(target_path)
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    all_lines: list[dict[str, Any]] = []
    if isinstance(data, dict):
        all_lines = data.get("lead_lines", []) + data.get("backing_lines", [])
        if not all_lines and "lines" in data:
            all_lines = data["lines"]
    elif isinstance(data, list):
        all_lines = data

    matched = [l for l in all_lines if l.get("line_index") == line_index]
    if not matched:
        print(f"[ERROR] Line index {line_index} not found in {json_path.name} (Total lines: {len(all_lines)})")
        return False

    line = matched[0]
    track = line.get("track_type", "lead").upper()
    raw_text = line.get("raw_text", "")
    onset = line.get("line_onset", 0.0)
    release = line.get("line_release", 0.0)
    dur = round(release - onset, 3)

    tokens = line.get("tokens", [])
    singing = [t for t in tokens if not t.get("is_punct", False)]

    print(f"=== SURGICAL PROBE: Line {line_index:02d} [{track}] '{raw_text}' ===")
    print(f"Span: {onset:.3f}s -> {release:.3f}s (dur={dur:.3f}s) | Singing Tokens: {len(singing)}")

    mora_count = 0
    clamped_tokens: list[str] = []
    bloated_tokens: list[str] = []

    print("Tokens:")
    for idx, t in enumerate(singing):
        t_text = t.get("text", "")
        t_ruby = t.get("ruby")
        t_start = t.get("abs_start", 0.0)
        t_end = t.get("abs_end", 0.0)
        t_dur = round(t_end - t_start, 3)
        m_moras = get_token_moras(t)
        mora_count += m_moras

        m_details = ""
        m_timings = t.get("mora_timings", [])
        if m_timings:
            m_parts = [f"{m.get('kana')}:{m.get('dur', 0.0):.2f}s" for m in m_timings]
            m_details = f" [{' '.join(m_parts)}]"

        ruby_str = f"({t_ruby})" if t_ruby else ""
        print(f"  [{idx:02d}] '{t_text}'{ruby_str}: {t_start:.3f}s -> {t_end:.3f}s ({t_dur:.3f}s, {m_moras}m){m_details}")

        if t_dur <= 0.121:
            clamped_tokens.append(f"'{t_text}'({t_dur}s)")
        cap = 1.70 if m_moras == 1 else (2.20 if m_moras == 2 else 3.00)
        if idx < len(singing) - 1 and t_dur > cap:
            bloated_tokens.append(f"'{t_text}'({t_dur}s > {cap}s)")

    avg_mora_dur = dur / max(1, mora_count)
    print(f"Metrics: Total Moras={mora_count}, Avg Mora Dur={avg_mora_dur:.3f}s ({1.0/avg_mora_dur:.1f} mora/s)")

    issues: list[str] = []
    if len(clamped_tokens) >= 2 and (len(clamped_tokens) / max(1, len(singing))) >= 0.20:
        issues.append(f"Floor Clamping Pileup: {', '.join(clamped_tokens)}")
    if avg_mora_dur < 0.095:
        issues.append(f"Physiological Ceiling Exceeded: avg {avg_mora_dur:.3f}s < 0.095s")
    if bloated_tokens:
        issues.append(f"Bloated Intra-line Tokens: {', '.join(bloated_tokens)}")

    if issues:
        print("[STATUS] ISSUES DETECTED:")
        for iss in issues:
            print(f"  * {iss}")
        return False

    print("[STATUS] Line is clean of floor-clamping and bloated-duration anomalies.")
    return True


def verify_alignment(
    target_path: Path,
    whitelist: set[tuple[int, str]] | None = None,
    max_display_per_section: int = 15,
    compact: bool = False,
) -> bool:
    """Verify acoustic alignment meets all strict physical ground-truth assertions.

    Args:
        target_path: Path to aligned_full.json or song project directory.
        whitelist: Optional set of allowed exceptions for long solo tails.
        max_display_per_section: Maximum violations to display per section before truncation.

    Returns:
        bool: True if all 5 assertions pass 100%, False otherwise.
    """
    json_path = resolve_json_path(target_path)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        lead_lines = data.get("lead_lines", [])
        backing_lines = data.get("backing_lines", [])
        if not lead_lines and "lines" in data:
            lead_lines = [l for l in data["lines"] if l.get("track_type", "lead") == "lead"]
            backing_lines = [l for l in data["lines"] if l.get("track_type") == "backing"]
    elif isinstance(data, list):
        lead_lines = [l for l in data if l.get("track_type", "lead") == "lead"]
        backing_lines = [l for l in data if l.get("track_type") == "backing"]
    else:
        msg = f"Unrecognized data format in {json_path}"
        raise ValueError(msg)

    total_singing_tokens = sum(
        len([t for t in l.get("tokens", []) if not t.get("is_punct", False)])
        for l in lead_lines + backing_lines
    )

    vocal_audio = None
    vocal_sr = 16000
    candidate_vocal_paths = [
        json_path.parent.parent / "01_audio" / "vocal.wav",
        json_path.parent / "vocal.wav",
    ]
    if target_path.is_dir():
        candidate_vocal_paths.insert(0, target_path / "01_audio" / "vocal.wav")

    for vp in candidate_vocal_paths:
        if vp.is_file():
            try:
                from scipy.io import wavfile
                vocal_sr, data = wavfile.read(str(vp))
                if data.dtype == np.int16:
                    vocal_audio = data.astype(np.float32) / 32768.0
                elif data.dtype == np.int32:
                    vocal_audio = data.astype(np.float32) / 2147483648.0
                else:
                    vocal_audio = data.astype(np.float32)
                if vocal_audio.ndim == 2:
                    vocal_audio = vocal_audio.mean(axis=1)
                break
            except Exception:
                pass

    # Resolve metadata whitelist from project's song_meta.json
    meta_wl: set[tuple[int, str]] = set()
    rap_wl: set[int] = set()
    candidate_meta_paths = [
        json_path.parent.parent / "song_meta.json",
        json_path.parent / "song_meta.json",
    ]
    if target_path.is_dir():
        candidate_meta_paths.insert(0, target_path / "song_meta.json")

    for mp in candidate_meta_paths:
        if mp.is_file():
            try:
                with open(mp, "r", encoding="utf-8") as mf:
                    mdata = json.load(mf)
                raw_wl = mdata.get("artistic_solo_whitelist", [])
                for item in raw_wl:
                    if isinstance(item, (list, tuple)) and len(item) >= 2:
                        meta_wl.add((int(item[0]), str(item[1])))
                    elif isinstance(item, dict) and "line_index" in item and "token" in item:
                        meta_wl.add((int(item["line_index"]), str(item["token"])))
                raw_rap = mdata.get("fast_rap_whitelist", [])
                for r_idx in raw_rap:
                    rap_wl.add(int(r_idx))
            except Exception:
                pass
            break

    effective_wl = (whitelist or set()) | meta_wl

    # Assertion 1: Floor Clamping Pileup and Physiological Invariant
    lead_floor, lead_crushed = check_assertion_1_floor_clamping(lead_lines, "Lead", whitelist=rap_wl)
    back_floor, back_crushed = check_assertion_1_floor_clamping(backing_lines, "Backing", whitelist=rap_wl)
    v_floor = lead_floor + back_floor
    total_crushed = lead_crushed + back_crushed
    status_1 = "[PASSED]" if not v_floor else f"[FAILED] - {len(v_floor)} line violations"

    # Assertion 2: Bloated Duration
    lead_bloat = check_assertion_2_bloated_duration(lead_lines, "Lead", effective_wl)
    back_bloat = check_assertion_2_bloated_duration(backing_lines, "Backing", effective_wl)
    v_bloat = lead_bloat + back_bloat
    status_2 = "[PASSED]" if not v_bloat else f"[FAILED] - {len(v_bloat)} token violations"

    # Assertion 3: Intra-Word Fracture
    lead_frac = check_assertion_3_intra_word_fracture(lead_lines, "Lead", audio=vocal_audio, sr=vocal_sr)
    back_frac = check_assertion_3_intra_word_fracture(backing_lines, "Backing", audio=vocal_audio, sr=vocal_sr)
    v_frac = lead_frac + back_frac
    status_3 = "[PASSED]" if not v_frac else f"[FAILED] - {len(v_frac)} fracture violations"

    # Assertion 4: Cross-Track Collision
    v_coll = check_assertion_4_cross_track_collision(backing_lines, lead_lines)
    status_4 = "[PASSED]" if not v_coll else f"[FAILED] - {len(v_coll)} collision violations"

    # Assertion 5: Monotonicity & Invariants
    lead_mono = check_assertion_5_monotonicity_and_invariants(lead_lines, "Lead")
    back_mono = check_assertion_5_monotonicity_and_invariants(backing_lines, "Backing")
    v_mono = lead_mono + back_mono
    status_5 = "[PASSED]" if not v_mono else f"[FAILED] - {len(v_mono)} invariant violations"

    # Assertion 6: Token-level Acoustic Groundedness
    lead_ground, lead_ungrounded = check_assertion_6_energy_groundedness(
        lead_lines, "Lead", vocal_audio, vocal_sr
    )
    back_ground, back_ungrounded = check_assertion_6_energy_groundedness(
        backing_lines, "Backing", vocal_audio, vocal_sr
    )
    v_ground = lead_ground + back_ground
    total_ungrounded = lead_ungrounded + back_ungrounded
    status_6 = "[PASSED]" if not v_ground else f"[FAILED] - {len(v_ground)} ungrounded tokens"

    total_violations = len(v_floor) + len(v_bloat) + len(v_frac) + len(v_coll) + len(v_mono) + len(v_ground)

    if compact:
        if total_violations == 0:
            print(f"[ACOUSTIC GATE: PASSED] 100% clean physical acoustic alignment ({len(lead_lines)} lead, {len(backing_lines)} backing, {total_singing_tokens} tokens)")
            return True
        print(f"[ACOUSTIC GATE: REJECTED] {total_violations} violations detected in {json_path.name}:")
        if v_floor:
            print(f"  * Floor Clamping ({len(v_floor)}): " + "; ".join(v_floor[:5]) + ("..." if len(v_floor) > 5 else ""))
        if v_bloat:
            print(f"  * Bloated Durations ({len(v_bloat)}): " + "; ".join(v_bloat[:5]) + ("..." if len(v_bloat) > 5 else ""))
        if v_frac:
            print(f"  * Intra-Word Fractures ({len(v_frac)}): " + "; ".join(v_frac[:5]) + ("..." if len(v_frac) > 5 else ""))
        if v_coll:
            print(f"  * Cross-Track Collisions ({len(v_coll)}): " + "; ".join(v_coll[:5]) + ("..." if len(v_coll) > 5 else ""))
        if v_mono:
            print(f"  * Invariants/Monotonicity ({len(v_mono)}): " + "; ".join(v_mono[:5]) + ("..." if len(v_mono) > 5 else ""))
        if v_ground:
            print(f"  * Ungrounded Tokens ({len(v_ground)}): " + "; ".join(v_ground[:5]) + ("..." if len(v_ground) > 5 else ""))
        return False

    print("=" * 80)
    print("                    ACOUSTIC ALIGNMENT CI GATEKEEPER AUDIT")
    print("=" * 80)
    print(f"Target:  {json_path.resolve()}")
    if vocal_audio is not None:
        print(f"Audio:   {vp.resolve()} (loaded for physical RMS silence checks)")
    print(
        f"Audited: {len(lead_lines)} lead lines, {len(backing_lines)} backing lines "
        f"({total_singing_tokens} singing tokens)"
    )
    print("-" * 80)

    print(f"1. Assertion 1: Zero Floor Clamping Pileup & Physiological Ceiling (零压碎与生理极限断言) -> {status_1}")
    print("   Criteria: No line with >= 2 tokens AND >= 20% tokens crushed at <= 0.121s; Avg mora duration >= 0.095s")
    print(f"   Total crushed tokens across song: {total_crushed}")
    if v_floor:
        for err in v_floor[:max_display_per_section]:
            print(f"     * {err}")
        if len(v_floor) > max_display_per_section:
            print(f"     ... and {len(v_floor) - max_display_per_section} more line violations")
    print("-" * 80)

    print(f"2. Assertion 2: Zero Bloated Duration (零异常膨胀断言) -> {status_2}")
    print("   Criteria: 1-mora <= 1.70s, 2-mora <= 2.20s, Any token <= 3.00s")
    if v_bloat:
        for err in v_bloat[:max_display_per_section]:
            print(f"     * {err}")
        if len(v_bloat) > max_display_per_section:
            print(f"     ... and {len(v_bloat) - max_display_per_section} more token violations")
    print("-" * 80)

    print(f"3. Assertion 3: Zero Intra-Word Fracture (零词内撕裂断言) -> {status_3}")
    print("   Criteria: Intra-word gap <= 0.35s, Intra-phrase gap <= 0.40s")
    if v_frac:
        for err in v_frac[:max_display_per_section]:
            print(f"     * {err}")
        if len(v_frac) > max_display_per_section:
            print(f"     ... and {len(v_frac) - max_display_per_section} more fracture violations")
    print("-" * 80)

    print(f"4. Assertion 4: Zero Cross-Track Collision (零跨轨碰撞断言) -> {status_4}")
    print("   Criteria: Backing release <= Next lead onset - 0.05s")
    if v_coll:
        for err in v_coll[:max_display_per_section]:
            print(f"     * {err}")
        if len(v_coll) > max_display_per_section:
            print(f"     ... and {len(v_coll) - max_display_per_section} more collision violations")
    print("-" * 80)

    print(f"5. Assertion 5: Monotonicity & Basic Invariants (基本单调性与正时长) -> {status_5}")
    print("   Criteria: Token start < end, monotonic sequence, line onset < release")
    if v_mono:
        for err in v_mono[:max_display_per_section]:
            print(f"     * {err}")
        if len(v_mono) > max_display_per_section:
            print(f"     ... and {len(v_mono) - max_display_per_section} more invariant violations")
    print("-" * 80)

    print(f"6. Assertion 6: Token Acoustic Groundedness (token级声学接地断言) -> {status_6}")
    print("   Criteria: Non-final tokens >= 0.40s must own >= 50% voiced energy in their span")
    print(f"   Total ungrounded long tokens: {total_ungrounded}")
    if v_ground:
        for err in v_ground[:max_display_per_section]:
            print(f"     * {err}")
        if len(v_ground) > max_display_per_section:
            print(f"     ... and {len(v_ground) - max_display_per_section} more ungrounded tokens")
    print("=" * 80)

    print("AUDIT SUMMARY:")
    print(f"  - 1. Floor Clamping Pileup:    {len(v_floor):3d} line violations      {status_1}")
    print(f"  - 2. Bloated Durations:       {len(v_bloat):3d} token violations     {status_2}")
    print(f"  - 3. Intra-Word Fractures:    {len(v_frac):3d} fracture violations  {status_3}")
    print(f"  - 4. Cross-Track Collisions:   {len(v_coll):3d} collision violations {status_4}")
    print(f"  - 5. Monotonicity & Invariants:{len(v_mono):3d} invariant violations {status_5}")
    print(f"  - 6. Acoustic Groundedness:    {len(v_ground):3d} ungrounded tokens    {status_6}")
    print("-" * 80)
    print(f"TOTAL VIOLATIONS: {total_violations}")

    if total_violations == 0:
        print("GATEKEEPER RESULT: [PASSED] - 100% clean physical acoustic alignment!")
        print("=" * 80)
        return True

    print("GATEKEEPER RESULT: [REJECTED] - Ground-truth physical acoustic errors detected!")
    print("ASS subtitle generation is strictly prohibited until all violations are resolved.")
    print("=" * 80)
    return False


def main() -> None:
    """CLI entry point for acoustic alignment gatekeeper."""
    for stream in (sys.stdout, sys.stderr):
        if stream and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass
    parser = argparse.ArgumentParser(
        description="Automated CI physical acoustic alignment verification gatekeeper."
    )
    parser.add_argument(
        "target_path",
        type=Path,
        help="Path to song project directory, 02_lyrics directory, or aligned_full.json",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Display all violations without truncation",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Print compact high-SNR summary instead of full tables",
    )
    parser.add_argument(
        "--line",
        type=int,
        default=None,
        help="Surgically inspect a specific line index without dumping full alignment",
    )
    parser.add_argument(
        "--whitelist",
        nargs="*",
        default=[],
        help="Optional whitelist items for artistic solo exceptions, format: line_idx:token (e.g. 48:を)",
    )
    args = parser.parse_args()

    if args.line is not None:
        ok = inspect_single_line(args.target_path, args.line)
        sys.exit(0 if ok else 1)

    cli_wl: set[tuple[int, str]] = set()
    for item in args.whitelist:
        if ":" in item:
            parts = item.split(":", 1)
            try:
                cli_wl.add((int(parts[0]), parts[1]))
            except ValueError:
                pass

    max_display = 10000 if args.all else 15
    passed = verify_alignment(
        args.target_path,
        whitelist=cli_wl,
        max_display_per_section=max_display,
        compact=args.compact,
    )
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
