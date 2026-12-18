"""Tests for the JSON and JSONL helpers in src/utils/io.py."""

from pathlib import Path

from src.utils.io import load_jsonl, save_jsonl


def test_jsonl_round_trip_keeps_unicode_line_breaks(
    tmp_path: Path,
) -> None:
    """A string with a character splitlines() treats as a line break (U+0085) stays one record."""
    records = [
        {"response": "first\x85second third"},
        {"response": "plain"},
    ]
    path = tmp_path / "rows.jsonl"
    save_jsonl(records, path)
    assert load_jsonl(path) == records
