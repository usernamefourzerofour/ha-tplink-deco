"""Filter, page and summarize the text of a Deco system log."""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
import re
from typing import Any
from typing import NamedTuple

from .syslog_forwarder import SEVERITIES
from .syslog_forwarder import STOK_PATTERN
from .syslog_forwarder import _parse_deco_line

DEFAULT_LOG_LINES = 200
DEFAULT_TOP_MESSAGES = 20
# Severities up to and including warning.
PROBLEM_SEVERITY = SEVERITIES["warning"]

SEVERITY_NAMES = (
    "emergency",
    "alert",
    "critical",
    "error",
    "warning",
    "notice",
    "info",
    "debug",
)

# Matches a whole or partial MAC address of at least two bytes.
_MAC_SEARCH = re.compile(r"[0-9a-f]{2}(?:[:-][0-9a-f]{2})+", re.IGNORECASE)
# What varies between otherwise equal messages, most specific first.
_VARIABLE_PARTS = (
    (re.compile(r"\b[0-9a-f]{2}(?:[:-][0-9a-f]{2}){5}\b", re.IGNORECASE), "<mac>"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"), "<ip>"),
    (re.compile(r"\b0x[0-9a-f]+\b", re.IGNORECASE), "<hex>"),
    (re.compile(r"\d+"), "<n>"),
)


def search_needles(search: str) -> set[str]:
    """Return the texts to look for, with a MAC address in both notations."""
    needle = search.strip().casefold()
    if _MAC_SEARCH.fullmatch(needle):
        return {needle.replace("-", ":"), needle.replace(":", "-")}
    return {needle}


def redact(line: str) -> str:
    """Hide the session token, which gives access to the router's admin pages."""
    return STOK_PATTERN.sub("stok=REDACTED", line)


def page_bounds(total: int, limit: int, offset: int) -> tuple[int, int, int | None]:
    """Return first, stop and next offset for a page counted from the newest item."""
    stop = max(0, total - offset)
    first = max(0, stop - limit)
    return first, stop, total - first if first else None


class LogLine(NamedTuple):
    """A log line. The parsed fields are None without a Deco header."""

    text: str
    time: datetime | None
    severity: int | None
    process: str | None
    message: str | None


@dataclass(frozen=True, kw_only=True)
class LogFilter:
    """Which lines of a log to use."""

    contains: str | None = None
    start: datetime | None = None
    end: datetime | None = None

    def lines(self, text: str) -> Iterator[LogLine]:
        """Yield the matching lines.

        For the time window, a line without a timestamp takes the time of the
        nearest timestamped line before it.
        """
        needles = search_needles(self.contains or "")
        time = None
        for raw in text.splitlines():
            if not raw:
                continue
            line = LogLine(raw, None, None, None, None)
            if (parsed := _parse_deco_line(raw)) is not None:
                header, message = parsed
                time = header.timestamp
                line = LogLine(raw, time, header.pri % 8, header.app, message)
            if self._in_window(time):
                folded = raw.casefold()
                if any(needle in folded for needle in needles):
                    yield line

    def _in_window(self, time: datetime | None) -> bool:
        if self.start is None and self.end is None:
            return True
        return (
            time is not None
            and (self.start is None or time >= self.start)
            and (self.end is None or time <= self.end)
        )


def _count_lines(text: str) -> int:
    return sum(bool(line) for line in text.splitlines())


def select_log_lines(
    text: str,
    log_filter: LogFilter,
    limit: int = DEFAULT_LOG_LINES,
    offset: int = 0,
) -> dict[str, Any]:
    """Return the newest matching lines, oldest first, skipping offset of them."""
    matches = [line.text for line in log_filter.lines(text)]
    first, stop, next_offset = page_bounds(len(matches), limit, offset)
    return {
        "lines_in_log": _count_lines(text),
        "matching_lines": len(matches),
        "returned_lines": stop - first,
        "next_offset": next_offset,
        "lines": [redact(line) for line in matches[first:stop]],
    }


@dataclass
class _MessageGroup:
    count: int
    first: datetime
    last: datetime
    example: str


def _message_pattern(message: str) -> str:
    for pattern, placeholder in _VARIABLE_PARTS:
        message = pattern.sub(placeholder, message)
    return message


def summarize_log(
    text: str, log_filter: LogFilter, top: int = DEFAULT_TOP_MESSAGES
) -> dict[str, Any]:
    """Count the matching lines per severity, process and kind of message."""
    severities: Counter[int] = Counter()
    processes: Counter[str] = Counter()
    groups: dict[tuple[int, str, str], _MessageGroup] = {}
    matching = 0
    first = last = None
    for line in log_filter.lines(text):
        matching += 1
        if line.time is None:
            continue
        first = line.time if first is None else min(first, line.time)
        last = line.time if last is None else max(last, line.time)
        severities[line.severity] += 1
        processes[line.process] += 1
        message = redact(line.message)
        key = (line.severity, line.process, _message_pattern(message))
        if (group := groups.get(key)) is None:
            groups[key] = _MessageGroup(1, line.time, line.time, message)
        else:
            group.count += 1
            group.first = min(group.first, line.time)
            group.last = max(group.last, line.time)
            group.example = message

    ranked = sorted(groups.items(), key=lambda item: -item[1].count)

    def shape(items: list) -> list[dict[str, Any]]:
        return [
            {
                "count": group.count,
                "severity": SEVERITY_NAMES[severity],
                "process": process,
                "message": pattern,
                "latest_example": group.example,
                "first": group.first.isoformat(),
                "last": group.last.isoformat(),
            }
            for (severity, process, pattern), group in items[:top]
        ]

    return {
        "lines_in_log": _count_lines(text),
        "matching_lines": matching,
        "lines_without_timestamp": matching - severities.total(),
        "oldest": first.isoformat() if first else None,
        "newest": last.isoformat() if last else None,
        "by_severity": {
            SEVERITY_NAMES[severity]: count
            for severity, count in sorted(severities.items())
        },
        "by_process": dict(processes.most_common(top)),
        "different_messages": len(groups),
        "top_problems": shape(
            [item for item in ranked if item[0][0] <= PROBLEM_SEVERITY]
        ),
        "top_other_messages": shape(
            [item for item in ranked if item[0][0] > PROBLEM_SEVERITY]
        ),
    }
