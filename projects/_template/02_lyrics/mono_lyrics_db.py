"""Structured token and mono-ruby review table for the song project."""
from __future__ import annotations
from typing import Any

MONO_LYRICS: list[tuple[float, str, list[tuple[str, str | None]]]] = []
BACKING_LYRICS: list[tuple[int, float, str, list[tuple[str, str | None]]]] = []
LINE_PATCHES: dict[tuple[str, int], dict[str, Any]] = {}
