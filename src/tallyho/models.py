"""Service-side data contracts, plus re-exports of the engine's.

The prediction engine (and its types: Frame, Prediction, FlightState, ...)
lives in the standalone ``windfall`` package; app modules keep importing them
from here so the service code reads the same as before the split. Only the
alerting/subscriber types are tally-ho's own.
"""

from __future__ import annotations

import enum
import re
import urllib.parse
from dataclasses import dataclass
from datetime import datetime

from windfall.models import (  # noqa: F401  (re-exported for app modules)
    EARTH_RADIUS_M,
    DescentSample,
    FlightState,
    Frame,
    Landing,
    Prediction,
    PredictionSource,
    TrackPoint,
    WindBin,
    launch_day_of,
)

__all__ = [
    "EARTH_RADIUS_M", "DescentSample", "FlightState", "Frame", "Landing",
    "Prediction", "PredictionSource", "TrackPoint", "WindBin", "launch_day_of",
    "AlertType", "Subscriber", "NTFY_TOPIC_RE", "ntfy_origin", "ntfy_server_error",
    "ALERT_KINDS", "QUIET_TIME_RE",
]

# ntfy's own topic rule. Anything else (``/``, ``?``, ``..``) would address a
# different path on the server - with the bearer token attached.
NTFY_TOPIC_RE = re.compile(r"[-_A-Za-z0-9]{1,64}")


def ntfy_server_error(url: str) -> str | None:
    """Why ``url`` can't be an ntfy server base URL, or None if it can: http(s)
    only (urllib would happily POST to file:// or ftp://), a host, no embedded
    credentials, no query/fragment. A path prefix is fine (ntfy behind a
    reverse proxy at /ntfy)."""
    try:
        u = urllib.parse.urlsplit(url.strip())
        u.port   # raises ValueError on a non-numeric port
    except ValueError:
        return "not a valid URL"
    if u.scheme not in ("http", "https"):
        return "must start with http:// or https://"
    if not u.hostname:
        return "is missing a host name"
    if u.username or u.password:
        return "must not embed a username/password - save a token instead"
    if u.query or u.fragment:
        return "must not have a ?query or #fragment"
    return None


def ntfy_origin(url: str | None) -> str | None:
    """Canonical ``scheme://host[:port]`` of an ntfy server URL (lowercased,
    default ports dropped), or None if it isn't a valid server URL. A saved
    token is bound to one origin and is only ever sent there."""
    if not url or ntfy_server_error(url) is not None:
        return None
    u = urllib.parse.urlsplit(url.strip())
    host = u.hostname.lower()
    if ":" in host:          # IPv6 literal
        host = f"[{host}]"
    port = u.port
    if port is None or (u.scheme, port) in (("http", 80), ("https", 443)):
        return f"{u.scheme}://{host}"
    return f"{u.scheme}://{host}:{port}"


class AlertType(str, enum.Enum):
    """Notification lifecycle."""

    INBOUND = "INBOUND"
    UPDATE = "UPDATE"
    LEFT_AREA = "LEFT_AREA"   # an INBOUND flight's landing moved out of the circle
    LANDED = "LANDED"
    OUTLOOK = "OUTLOOK"   # future-launch outlook; serial is synthetic (site@HH:MM)
    AIRBORNE = "AIRBORNE"  # a launch the outlook warned about is now in the air


# Per-location alert preferences: which kinds of push a watched location
# wants. "inbound" gates INBOUND; "update" gates UPDATE + LEFT_AREA; "landed"
# gates LANDED; "outlook" gates the outlook digest + AIRBORNE follow-ups.
ALERT_KINDS: tuple[str, ...] = ("outlook", "inbound", "update", "landed")

# Quiet-hours bounds: 24 h "HH:MM", interpreted in the display timezone.
QUIET_TIME_RE = re.compile(r"([01]\d|2[0-3]):[0-5]\d")


@dataclass(slots=True)
class Subscriber:
    """A friend who wants alerts."""

    name: str
    lat: float
    lon: float
    radius_km: float
    ntfy_server: str
    ntfy_topic: str
    ntfy_token_ref: str | None = None   # name of a saved ntfy token, not the token
    units: str = "metric"               # alert display units: "metric" (km/m) or "imperial" (mi/ft)
    active: bool = True
    id: int | None = None
    created_at: datetime | None = None
    # which alert kinds to push (subset of ALERT_KINDS; default all)
    alert_types: tuple[str, ...] = ALERT_KINDS
    # quiet hours ("HH:MM" in the display tz, may wrap midnight): every push
    # inside the window is capped at priority 2 (silent). None = no quiet hours.
    quiet_start: str | None = None
    quiet_end: str | None = None
    # outlook alert threshold for this location (0-1); None = the global
    # outlook.notify_probability
    outlook_min_p: float | None = None

    def wants(self, kind: str) -> bool:
        """Whether this location wants pushes of ``kind`` (see ALERT_KINDS)."""
        return kind in self.alert_types

    @property
    def notify_enabled(self) -> bool:
        """Whether this watched location pushes ntfy alerts.

        A blank ``ntfy_topic`` means *watch only*: the location still widens the
        capture ROI and shows on the map (so its sondes are tracked/predicted),
        but no ntfy notification is ever sent - letting you run without ntfy
        configured at all."""
        return bool(self.ntfy_topic and self.ntfy_topic.strip())
