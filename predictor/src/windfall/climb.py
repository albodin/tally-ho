"""How fast a balloon climbs at each altitude.

A sounding balloon does not rise at one rate: it slows through the upper
troposphere and speeds up in the stratosphere, by 15-20% each way, and the
shape is a property of the launch site's balloon and fill - much the same
flight after flight. A pre-burst prediction that holds the rate seen so far
constant to burst mis-times every layer above it; in jet-stream winds that
alone is ~6 km of landing error early in a climb, and 10-20 minutes of ETA.

The tracker leaves a *mark* ``[alt, t]`` each time a climbing sonde crosses
into the next kilometre; marks give band-by-band climb rates. Climatology
turns past flights' marks into a typical rate profile
(:class:`ClimbProfile`), which the predictor scales to how this flight is
climbing relative to it.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

BAND_M = 1000.0
_RATE_MIN, _RATE_MAX = 0.5, 15.0      # m/s: outside this a "rate" is a gap or a glitch
_MAX_MARK_GAP_M = 2.5 * BAND_M        # marks further apart straddle a reception gap


def record_mark(marks: list, alt: float, t: float) -> bool:
    """Append ``[alt, t]`` if the climb has entered a new band since the last
    mark. Marks only ever go up; call while the flight is ascending."""
    if marks:
        last_alt, last_t = marks[-1]
        if t <= last_t or int(alt // BAND_M) <= int(last_alt // BAND_M):
            return False
    marks.append([round(float(alt), 1), round(float(t), 1)])
    return True


def band_rates(marks) -> dict[int, float]:
    """``{band index: mean climb rate m/s}`` between consecutive marks (band
    k spans k..k+1 km), skipping pairs that straddle a gap or imply an
    impossible rate."""
    out: dict[int, float] = {}
    for (a0, t0), (a1, t1) in zip(marks, marks[1:]):
        dt, dz = t1 - t0, a1 - a0
        if dt <= 0.0 or dz <= 0.0 or dz > _MAX_MARK_GAP_M:
            continue
        rate = dz / dt
        if _RATE_MIN <= rate <= _RATE_MAX:
            out[int((0.5 * (a0 + a1)) // BAND_M)] = rate
    return out


def rate_between(marks, lo: float, hi: float) -> float | None:
    """Mean climb rate over the marks inside ``[lo, hi]`` (needs at least a
    kilometre of them), or None."""
    inside = [m for m in marks if lo <= m[0] <= hi]
    if len(inside) < 2:
        return None
    dz = inside[-1][0] - inside[0][0]
    dt = inside[-1][1] - inside[0][1]
    if dz < BAND_M * 0.9 or dt <= 0.0:
        return None
    rate = dz / dt
    return rate if _RATE_MIN <= rate <= _RATE_MAX else None


@dataclass(frozen=True, slots=True)
class ClimbProfile:
    """A site's (or sonde family's) typical climb rate by altitude."""

    alts: tuple[float, ...]        # band centres, ascending
    rates: tuple[float, ...]       # m/s
    n: int                         # flights behind it
    scope: str                     # "site" | "subtype" | "type"

    def rate(self, alt: float) -> float:
        """Typical rate at ``alt`` (held flat beyond either end)."""
        alts, rates = self.alts, self.rates
        if alt <= alts[0]:
            return rates[0]
        if alt >= alts[-1]:
            return rates[-1]
        i = bisect.bisect_right(alts, alt)
        f = (alt - alts[i - 1]) / (alts[i] - alts[i - 1])
        return rates[i - 1] + f * (rates[i] - rates[i - 1])

    def mean_rate(self, lo: float, hi: float) -> float:
        """Rate a climb from ``lo`` to ``hi`` averages at (distance over time)."""
        if hi <= lo:
            return self.rate(lo)
        steps = max(1, int((hi - lo) / 250.0))
        dz = (hi - lo) / steps
        t = sum(dz / self.rate(lo + (i + 0.5) * dz) for i in range(steps))
        return (hi - lo) / t


def typical_profile(histories: list, scope: str, min_samples: int) -> ClimbProfile | None:
    """The median band rate across past flights' marks, for every band at
    least ``min_samples`` of them climbed through. None when no band has that
    many. Gaps between covered bands are bridged by the interpolation in
    :meth:`ClimbProfile.rate`."""
    by_band: dict[int, list[float]] = {}
    flights = 0
    for marks in histories:
        rates = band_rates(marks or [])
        if rates:
            flights += 1
        for k, r in rates.items():
            by_band.setdefault(k, []).append(r)
    bands = sorted(k for k, v in by_band.items() if len(v) >= min_samples)
    if len(bands) < 3:
        return None
    med = []
    for k in bands:
        v = sorted(by_band[k])
        med.append(v[len(v) // 2])
    return ClimbProfile(alts=tuple((k + 0.5) * BAND_M for k in bands),
                        rates=tuple(med), n=flights, scope=scope)
