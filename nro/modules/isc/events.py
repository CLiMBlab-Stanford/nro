"""Fingerprint a run's events so runs with the same stimulus sequence can be paired."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class EventsIdentity:
    """The fingerprint of one events table and the onset removed before hashing."""

    fingerprint: str
    offset_seconds: float


def _rounded(value: object, resolution: Decimal) -> str:
    number = Decimal(str(float(value)))
    steps = (number / resolution).to_integral_value(rounding=ROUND_HALF_EVEN)
    return str(int(steps))


def _text(value: object) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return ""
    return str(value)


def events_identity(
    path: Path,
    *,
    stimulus_columns: Sequence[str],
    timing_resolution_seconds: float,
) -> EventsIdentity:
    """Return the shift-invariant fingerprint of a BIDS events table.

    Rows are sorted by onset, and the first onset is subtracted from every
    onset and returned as the offset. Onsets and durations are rounded to
    multiples of ``timing_resolution_seconds``. The fingerprint is the SHA-256
    digest of canonical JSON holding the resolution, the column names, and
    each row's rounded onset, rounded duration, and ``stimulus_columns``
    values. A named column absent from the table counts as empty text, as do
    ``n/a`` cells. Raise ValueError when the table lacks ``onset`` or
    ``duration``, has an onset or duration that is not a number, or has no
    rows.
    """

    if timing_resolution_seconds <= 0:
        raise ValueError("timing_resolution_seconds must be positive")
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    missing = [name for name in ("onset", "duration") if name not in table.columns]
    if missing:
        raise ValueError(f"Events table lacks {', '.join(missing)}: {path}")
    if table.empty:
        raise ValueError(f"Events table has no rows: {path}")
    try:
        onsets = [float(value) for value in table["onset"]]
        durations = [float(value) for value in table["duration"]]
    except ValueError as error:
        raise ValueError(f"Events table has a non-numeric onset or duration: {path}") from error
    columns = [str(name) for name in stimulus_columns]
    values = [
        [
            ("" if text == "n/a" else text)
            for text in (table[name].map(_text) if name in table.columns else [""] * len(table))
        ]
        for name in columns
    ]
    rows = sorted(
        (onset, duration, tuple(column[index] for column in values))
        for index, (onset, duration) in enumerate(zip(onsets, durations, strict=True))
    )
    offset = rows[0][0]
    resolution = Decimal(str(float(timing_resolution_seconds)))
    document = {
        "timing_resolution_seconds": str(resolution),
        "columns": ["onset", "duration", *columns],
        "rows": [
            [_rounded(onset - offset, resolution), _rounded(duration, resolution), *labels]
            for onset, duration, labels in rows
        ],
    }
    canonical = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return EventsIdentity(
        fingerprint=f"sha256:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}",
        offset_seconds=float(offset),
    )
