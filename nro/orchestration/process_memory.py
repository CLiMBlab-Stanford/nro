"""Report this process's memory for scheduler diagnostics."""

from __future__ import annotations

from pathlib import Path


def memory_summary() -> str:
    """Return the current and peak resident set size, or an empty string.

    The values come from ``/proc/self/status``, so this reports nothing on
    systems without procfs.
    """
    try:
        lines = Path("/proc/self/status").read_text().splitlines()
    except OSError:
        return ""
    fields = {}
    for line in lines:
        key, _, value = line.partition(":")
        if key in {"VmRSS", "VmHWM"}:
            fields[key] = int(value.split()[0]) / (1024 * 1024)
    if "VmRSS" not in fields:
        return ""
    return f"RSS {fields['VmRSS']:.2f} GB, peak {fields.get('VmHWM', fields['VmRSS']):.2f} GB"
