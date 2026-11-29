"""Tolerant telemetry parsing.

The wire format is inconsistent: numeric fields arrive as JSON strings *or*
numbers depending on the uploader, and the ``-9999`` family means "absent".
This module coerces every numeric field through a tolerant funnel and rejects
frames missing the mandatory fields.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

from .geo import normalize_lon
from .models import Frame

# Any value at or below this is treated as the "-9999 family" absent sentinel
# (seen in the wild as "-9999.0"). No legitimate radiosonde field - altitude,
# temperature, velocity, pressure, lat/lon - reaches this magnitude, so the
# single threshold is safe across all fields.
SENTINEL_THRESHOLD = -9990.0

# Serials are untrusted (anyone can upload to SondeHub) and flow into ntfy
# headers (the track-action URL), URLs and corpus filenames. Every real
# radiosonde serial fits this charset (S1234567, D21012345, IMET54-55067143,
# MRZ-5667-39155); anything else - separators like ``;``/``,``/``/``,
# whitespace, control characters, non-ASCII - is rejected at the door, which is
# the single gate that keeps header/action injection and path traversal out.
SERIAL_RE = re.compile(r"[A-Za-z0-9._-]{1,48}")

# Plausible radiosonde altitude envelope (m AMSL). Below the Dead Sea shore or
# above any balloon's reach is a corrupt fix; letting one through would seed
# the tracker's max altitude and can force a false burst.
ALT_MIN_M = -500.0
ALT_MAX_M = 60_000.0

# Free-text descriptor fields (type/subtype) end up in notification titles.
_TEXT_MAX = 32
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


class FrameError(ValueError):
    """Raised when a frame cannot be parsed into a usable :class:`Frame`."""


def coerce_float(value: object) -> float | None:
    """float() funnel for both ``"44.2"`` and ``44.2``; sentinel/unparseable → None."""
    if value is None:
        return None
    if isinstance(value, bool):  # bool is an int subclass; never a telemetry number
        return None
    try:
        f = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):  # Overflow: a 400-digit JSON int
        return None
    if f != f or f in (float("inf"), float("-inf")):  # NaN / inf
        return None
    if f <= SENTINEL_THRESHOLD:
        return None
    return f


def coerce_int(value: object) -> int | None:
    """Coerce to int via the float funnel (handles ``"123"``, ``123.0``)."""
    f = coerce_float(value)
    if f is None:
        return None
    return int(f)


def parse_datetime(value: object) -> datetime | None:
    """Parse the sonde ``datetime`` (UTC, ISO-8601, possibly with ``Z`` and
    microseconds). Returns a tz-aware UTC datetime or None."""
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if not isinstance(value, str):
        return None
    s = value.strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        # OverflowError: an offset pushing year 1 / 9999 out of range
        # ("0001-01-01T00:00:00+01:00") - must not escape a non-raising parse
        return dt.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        return None


def parse_frame(msg: dict) -> Frame:
    """Parse one raw telemetry dict into a validated :class:`Frame`.

    Raises :class:`FrameError` if any mandatory field is missing/invalid
    (the spec's "reliably present" set). Optional fields become None on absence or
    sentinel.
    """
    if not isinstance(msg, dict):
        raise FrameError("frame is not an object")
    serial = msg.get("serial")
    if not isinstance(serial, str) or not serial.strip():
        raise FrameError("missing/invalid serial")
    serial = serial.strip()
    if not SERIAL_RE.fullmatch(serial):
        raise FrameError(f"invalid serial {serial[:64]!r}")

    lat = coerce_float(msg.get("lat"))
    lon = coerce_float(msg.get("lon"))
    alt = coerce_float(msg.get("alt"))
    if lat is None or lon is None or alt is None:
        raise FrameError(f"missing lat/lon/alt for {serial}")
    if not (-90.0 <= lat <= 90.0):
        raise FrameError(f"lat out of range: {lat}")
    if not (-180.0 <= lon <= 360.0):   # 0-360 longitudes normalise below
        raise FrameError(f"lon out of range: {lon}")
    if not (ALT_MIN_M <= alt <= ALT_MAX_M):
        raise FrameError(f"alt out of range for {serial}: {alt}")
    lon = normalize_lon(lon)

    dt = parse_datetime(msg.get("datetime"))
    if dt is None:
        raise FrameError(f"missing/invalid datetime for {serial}")

    return Frame(
        serial=serial,
        lat=lat,
        lon=lon,
        alt=alt,
        t=dt.timestamp(),
        dt=dt,
        frame=coerce_int(msg.get("frame")),
        type=_label(msg.get("type")),
        subtype=_label(msg.get("subtype")),
        manufacturer=_str(msg.get("manufacturer")),
        software_name=_str(msg.get("software_name")),
        uploader_callsign=_str(msg.get("uploader_callsign")),
        vel_v=coerce_float(msg.get("vel_v")),
        vel_h=coerce_float(msg.get("vel_h")),
        heading=coerce_float(msg.get("heading")),
        temp=coerce_float(msg.get("temp")),
        humidity=coerce_float(msg.get("humidity")),
        pressure=coerce_float(msg.get("pressure")),
        sats=coerce_float(msg.get("sats")),
        batt=coerce_float(msg.get("batt")),
        burst_timer=coerce_float(msg.get("burst_timer")),
        frequency=coerce_float(msg.get("frequency")),
    )


def try_parse_frame(msg: object) -> Frame | None:
    """Non-raising variant for stream ingest - returns None on bad frames.

    The stream is untrusted, so "non-raising" is a hard guarantee: anything a
    hostile or corrupt frame can provoke in the coercion funnel (type errors,
    overflows) maps to None rather than escaping into the consumer loop."""
    try:
        return parse_frame(msg)  # type: ignore[arg-type]
    except (FrameError, TypeError, ValueError, OverflowError, AttributeError):
        return None


def _label(value: object) -> str | None:
    """A short descriptor (sonde type/subtype) that ends up in alert titles:
    control characters stripped, capped at ``_TEXT_MAX`` chars."""
    s = _str(value)
    if s is None:
        return None
    s = _CONTROL_RE.sub("", s).strip()[:_TEXT_MAX].strip()
    return s or None


def _str(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip()
        return s or None
    return str(value)
