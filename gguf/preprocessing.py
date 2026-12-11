"""Training-compatible text cleanup for conversion validation.

Copied from Wizard Boxer's data_utils.normalize_text. Keep the cleanup order
aligned with that training helper and the browser's src/detector.ts.
"""
from __future__ import annotations

import re
import unicodedata

ELI5_LINK_RE = re.compile(r"\[([^\]]+)\]\(_URL_\d+_\)")
ELI5_BARE_URL_RE = re.compile(r"_URL_\d+_")
DIGITS_RE = re.compile(r"\d+(?:[.,]\d+)*")
PDF_RUNON_RE = re.compile(r"([a-z])\.([A-Z][a-z])")


def normalize_text(text: str, mask_digits: bool = False) -> str:
    """Apply neutral formatting cleanup identically to human and AI text."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = ELI5_LINK_RE.sub(r"\1", text)
    text = ELI5_BARE_URL_RE.sub("", text)
    text = PDF_RUNON_RE.sub(r"\1. \2", text)
    text = text.replace("``", '"').replace("''", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    if mask_digits:
        text = DIGITS_RE.sub("0", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
