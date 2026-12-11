"""English phonetic G2P engine for MMS karaoke CTC alignment.

Converts English lyric tokens into acoustically grounded Latin phonetic
units suitable for the NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn
CTC model, which was trained on romanized Japanese phone sequences.

Design principles:
- Dictionary-first: CMUdict (via the `cmudict` package, MIT) provides
  ARPAbet pronunciations for ~126K words with zero runtime downloads.
- Acoustic approximation: J-pop singers realize English phones with a
  Japanese phone inventory, so ARPAbet phones are mapped to romaji-ish
  Latin units (diphthongs fused: AW->au, EY->ei, OW->ou, AY->ai, OY->oi;
  DH->d, TH->s, L->r, V->b, NG->n, ZH/CH->j/ch).
- Deterministic rule-based fallback for out-of-vocabulary words.
- Explicit per-token override stays available via the ruby field in
  mono_lyrics_db.py (data-layer escape hatch for atypical sung readings).

This module is song-agnostic public tooling and holds no per-song data.
"""

from __future__ import annotations

import re
from functools import lru_cache

try:
    import cmudict as _cmudict

    _CMU: dict[str, list[list[str]]] | None = _cmudict.dict()
except Exception:  # pragma: no cover - cmudict package missing
    _CMU = None

# ARPAbet phone -> Latin acoustic-approximation unit.
# Diphthongs are kept as single fused units; stress digits are stripped.
_ARPABET_MAP: dict[str, str] = {
    # Plosives / affricates / fricatives
    "B": "b", "CH": "ch", "D": "d", "DH": "d", "F": "f", "G": "g",
    "HH": "h", "JH": "j", "K": "k", "P": "p", "S": "s", "SH": "sh",
    "T": "t", "TH": "s", "V": "b", "Z": "z", "ZH": "j",
    # Nasals / liquids / glides (Japanese r covers English L/R)
    "M": "m", "N": "n", "NG": "n", "L": "r", "R": "r", "W": "w", "Y": "y",
    # Monophthongs
    "AA": "a", "AE": "a", "AH": "a", "AO": "o", "EH": "e", "ER": "a",
    "IH": "i", "IY": "i", "UH": "u", "UW": "u",
    # Diphthongs (fused single units)
    "AW": "au", "AY": "ai", "EY": "ei", "OW": "ou", "OY": "oi",
}

_STRESS_RE = re.compile(r"(\w+)[012]")

_ASCII_WORD_RE = re.compile(r"^[A-Za-z][A-Za-z'\-]*$")

_VOWEL_LETTERS = set("aeiouy")
_DIGRAPHS = {"sh": "sh", "ch": "ch", "th": "s", "ph": "f", "wh": "w", "ck": "k", "ng": "n", "qu": "ku"}


def is_ascii_word(text: str) -> bool:
    """Check whether a lyric token is a pure ASCII English word.

    Args:
        text: Raw token text (e.g. 'Down', "Don't", 'Go').

    Returns:
        True when the token consists solely of ASCII letters, apostrophes,
        and hyphens and starts with a letter.
    """
    return bool(_ASCII_WORD_RE.match(text.strip())) and any(c.isalpha() for c in text)


def _phones_to_units(phones: list[str]) -> list[str]:
    """Map a list of ARPAbet phones to Latin phonetic units.

    Args:
        phones: ARPAbet phones possibly carrying stress digits.

    Returns:
        List of Latin phonetic units (diphthongs fused into one unit).
    """
    units: list[str] = []
    for ph in phones:
        m = _STRESS_RE.match(ph)
        key = m.group(1) if m else ph
        unit = _ARPABET_MAP.get(key)
        if unit and units and unit == units[-1] and key in {"B", "D", "G", "K", "P", "T", "M", "N", "R", "L"}:
            # Collapse geminate consonant clusters (e.g. 'better' -> single t unit)
            continue
        if unit:
            units.append(unit)
    return units if units else ["a"]


def _rule_based_units(word: str) -> list[str]:
    """Deterministic letter-to-unit fallback for OOV words.

    Args:
        word: Lowercase ASCII word not present in CMUdict.

    Returns:
        Approximate phonetic unit list (silent final 'e' dropped).
    """
    w = word.lower().strip("' -")
    if not w:
        return ["a"]
    if w.endswith("e") and len(w) >= 3 and w[-2] not in _VOWEL_LETTERS:
        w = w[:-1]
    units: list[str] = []
    i = 0
    while i < len(w):
        two = w[i : i + 2]
        if two in _DIGRAPHS:
            units.append(_DIGRAPHS[two])
            i += 2
            continue
        c = w[i]
        if c in _VOWEL_LETTERS:
            # crude vowel/diphthong fusion for common letter pairs
            if c == "a" and i + 1 < len(w) and w[i + 1] in {"i", "y"}:
                units.append("ai"); i += 2; continue
            if c == "o" and i + 1 < len(w) and w[i + 1] == "u":
                units.append("ou"); i += 2; continue
            if c == "a" and i + 1 < len(w) and w[i + 1] == "u":
                units.append("au"); i += 2; continue
            if c == "e" and i + 1 < len(w) and w[i + 1] == "i":
                units.append("ei"); i += 2; continue
            if c == "o" and i + 1 < len(w) and w[i + 1] == "i":
                units.append("oi"); i += 2; continue
            units.append({"a": "a", "e": "e", "i": "i", "o": "o", "u": "u", "y": "i"}[c])
        elif c.isalpha():
            if units and units[-1] == c:
                i += 1
                continue
            units.append(c)
        i += 1
    return units if units else ["a"]


@lru_cache(maxsize=4096)
def english_phonetic_units(word: str) -> tuple[str, ...]:
    """Convert an English word into acoustic phonetic units for CTC.

    Args:
        word: Raw English token text (any case, may contain apostrophes).

    Returns:
        Tuple of Latin phonetic units, e.g. 'Down' -> ('d', 'au', 'n').
    """
    key = word.lower().replace("’", "'")
    if _CMU is not None:
        entry = _CMU.get(key) or _CMU.get(key.replace("'", ""))
        if entry:
            return tuple(_phones_to_units(entry[0]))
    return tuple(_rule_based_units(key))


def unit_count(word: str) -> int:
    """Return the phonetic unit count of an English word.

    Args:
        word: Raw English token text.

    Returns:
        Number of phonetic units (diphthongs count as one unit).
    """
    return len(english_phonetic_units(word))
