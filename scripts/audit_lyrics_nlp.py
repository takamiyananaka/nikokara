#!/usr/bin/env python3
"""Surgical NLP and Furigana Quality Auditor for NicoKara song projects.

Performs offline heuristic analysis of `mono_lyrics_db.py` to identify:
1. Unannotated Kanji (Ideographs lacking furigana).
2. Spurious non-kanji annotations.
3. Common ambiguous/polyphonic Kanji readings (多音字/义训).
4. Long furigana overhangs (>3 kana) that require JLReq condensation.

Produces compact, high-SNR output to prevent LLM context flooding during
lyrics and pronunciation review.

Complies with python-specification.md (PEP 585/604, pathlib.Path, explicit utf-8, Google docstrings).
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
from typing import Any


# Common Japanese polyphonic characters / compounds with multiple valid readings
COMMON_AMBIGUOUS_READINGS: dict[str, list[str]] = {
    "明": ["あす", "あした", "みょう"],
    "日": ["ひ", "び", "にち", "か"],
    "今": ["いま", "こん"],
    "何": ["なに", "なん"],
    "行": ["い", "ゆ", "おこな"],
    "方": ["かた", "ほう"],
    "私": ["わたし", "わたくし", "あたし"],
    "空": ["そら", "ぞら"],
    "風": ["かぜ", "かざ"],
    "月": ["つき", "づき", "げつ"],
    "人": ["ひと", "びと", "にん", "じん"],
    "言": ["い", "こと"],
    "心": ["こころ", "しん"],
    "夜": ["よる", "よ"],
    "雨": ["あめ", "あま"],
    "道": ["みち", "どう"],
}

# Punctuation, brackets, and whitespace characters to exclude from printable singing length
PUNCT_CHARS: set[str] = set(
    "()（）『』「」【】［］[]{}<>《》〈〉〔〕\"'“”‘’"
    ",.，、。！？!?…―—;:-~～♪ｗ"
    " \t\r\n\u3000"
)


def is_kanji(char: str) -> bool:
    """Check if character is a CJK unified ideograph (Kanji)."""
    return bool(char and "\u4e00" <= char <= "\u9fff")


def resolve_db_path(target_path: Path) -> Path:
    """Resolve target path to mono_lyrics_db.py.

    Args:
        target_path: Song project directory, 02_lyrics directory, or file path.

    Returns:
        Path: Resolved Path to mono_lyrics_db.py.

    Raises:
        FileNotFoundError: If mono_lyrics_db.py cannot be found.
    """
    if target_path.is_file() and target_path.name == "mono_lyrics_db.py":
        return target_path.resolve()

    if target_path.is_dir():
        cand1 = target_path / "02_lyrics" / "mono_lyrics_db.py"
        if cand1.is_file():
            return cand1.resolve()
        cand2 = target_path / "mono_lyrics_db.py"
        if cand2.is_file():
            return cand2.resolve()

    msg = f"Cannot locate mono_lyrics_db.py at: {target_path}"
    raise FileNotFoundError(msg)


def load_lyrics_db(db_path: Path) -> tuple[list[Any], list[Any]]:
    """Dynamically load MONO_LYRICS and BACKING_LYRICS from python DB.

    Args:
        db_path: Path to mono_lyrics_db.py.

    Returns:
        tuple[list[Any], list[Any]]: MONO_LYRICS and BACKING_LYRICS.
    """
    spec = importlib.util.spec_from_file_location("mono_lyrics_db_audit", str(db_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load spec from {db_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    mono = getattr(module, "MONO_LYRICS", [])
    backing = getattr(module, "BACKING_LYRICS", [])
    return mono, backing


def audit_lyrics(
    db_path: Path,
    *,
    show_ambiguous: bool = True,
) -> tuple[bool, list[str], list[str]]:
    """Audit mono_lyrics_db.py for annotation completeness and quality.

    Args:
        db_path: Path to mono_lyrics_db.py.
        show_ambiguous: Whether to flag common ambiguous polyphonic Kanji.

    Returns:
        tuple[bool, list[str], list[str]]: Success boolean, list of hard errors, list of warnings/discrepancies.
    """
    mono_lyrics, backing_lyrics = load_lyrics_db(db_path)

    errors: list[str] = []
    warnings: list[str] = []

    total_kanji = 0
    total_tokens = 0

    all_lines: list[tuple[str, int, float, str, list[tuple[str, str | None]]]] = []
    for idx, item in enumerate(mono_lyrics, start=1):
        t_ref, text, tokens = item[0], item[1], item[2]
        all_lines.append(("Lead", idx, t_ref, text, tokens))

    for idx, item in enumerate(backing_lyrics, start=1):
        if len(item) == 4:
            parent_idx, t_ref, b_text, b_tokens = item
            if isinstance(parent_idx, int) and 0 <= parent_idx < len(mono_lyrics):
                parent_lead_text = str(mono_lyrics[parent_idx][1])
                lead_chars = sum(1 for c in parent_lead_text if c not in PUNCT_CHARS and not c.isspace())
                backing_chars = sum(1 for c in b_text if c not in PUNCT_CHARS and not c.isspace())
                if backing_chars >= 12 and lead_chars <= 6 and any(mark in b_text for mark in ("！", "!")):
                    warnings.append(
                        f"[Call & Response Inversion Alert] Backing Line {idx} '{b_text}' ({backing_chars} chars) "
                        f"is much longer than parent Lead Line {parent_idx + 1} '{parent_lead_text}' ({lead_chars} chars). "
                        "Check if lead/backing roles are inverted!"
                    )
            t_ref, text, tokens = t_ref, b_text, b_tokens
        else:
            t_ref, text, tokens = item[0], item[1], item[2]
        all_lines.append(("Backing", idx, t_ref, text, tokens))

    for track, line_idx, t_ref, raw_text, tokens in all_lines:
        for tok in tokens:
            char, ruby = tok[0], tok[1]
            total_tokens += 1
            if is_kanji(char):
                total_kanji += 1
                if not ruby:
                    errors.append(
                        f"[{track} Line {line_idx:02d} @ {t_ref:.2f}s] Unannotated Kanji '{char}' in '{raw_text}'"
                    )
                else:
                    if len(ruby) >= 4:
                        warnings.append(
                            f"[{track} Line {line_idx:02d}] Long ruby '{char}'({ruby}) >= 4 kana - auto-condensation active"
                        )
                    if show_ambiguous and char in COMMON_AMBIGUOUS_READINGS:
                        readings = COMMON_AMBIGUOUS_READINGS[char]
                        warnings.append(
                            f"[{track} Line {line_idx:02d}] Polyphonic check: '{char}' currently annotated as '{ruby}' (common: {', '.join(readings)})"
                        )
            else:
                # Non-kanji token (kana or punct)
                if ruby and char not in "0123456789":
                    # Non-kanji has ruby - verify if intentional ateji
                    warnings.append(
                        f"[{track} Line {line_idx:02d}] Non-kanji '{char}' has ruby annotation '{ruby}' in '{raw_text}'"
                    )

    success = len(errors) == 0
    return success, errors, warnings


def main() -> int:
    """CLI entry point for lyrics NLP auditor."""
    for stream in (sys.stdout, sys.stderr):
        if stream and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass

    parser = argparse.ArgumentParser(
        description="Surgical NLP and Furigana quality auditor for mono_lyrics_db.py."
    )
    parser.add_argument(
        "target",
        type=Path,
        help="Song project folder or path to mono_lyrics_db.py",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat polyphonic checks as warnings requiring review",
    )
    parser.add_argument(
        "--no-ambiguous",
        action="store_true",
        help="Suppress polyphonic readings reminders",
    )
    args = parser.parse_args()

    try:
        db_path = resolve_db_path(args.target)
    except FileNotFoundError as err:
        print(f"[Error] {err}", file=sys.stderr)
        return 1

    ok, errors, warnings = audit_lyrics(db_path, show_ambiguous=not args.no_ambiguous)

    if ok and not warnings:
        print(f"[NLP AUDIT: PASSED] 100% clean furigana annotations in {db_path.parent.parent.name}")
        return 0

    if errors:
        print(f"[NLP AUDIT: FAILED] {len(errors)} missing annotation error(s) in {db_path.name}:")
        for e in errors:
            print(f"  * {e}")

    if warnings:
        print(f"[NLP AUDIT: REVIEW] {len(warnings)} item(s) flagged for rapid pronunciation check:")
        for w in warnings[:12]:
            print(f"  * {w}")
        if len(warnings) > 12:
            print(f"  ... and {len(warnings) - 12} more items")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
