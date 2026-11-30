"""Learned priors from this receiver's own flight history.

Launch sites are highly consistent - same balloon batch, same fill, same
payload, twice daily - so the median *observed* burst altitude of past flights
launched nearby beats the static per-type table substantially (burst altitude
is the dominant pre-burst error after wind). Likewise the median fitted
ballistic constant of past descents of the same sonde family beats the generic
``default_b``.

The same history gives the family's density exponent - how its fall speed
actually scales with air density, which constant drag gets wrong by enough to
put a high-altitude landing prediction 10+ km long.

"Family" is as narrow as the history allows: flights launched from the same
site, else the same sonde variant, else the same type. Two sites flying the
"same" sonde type can rig it so differently (a bare balloon remnant at one, a
working parachute at the other) that one falls at several times the speed of
the other; pooled by type, each got a chute that fit neither.

All queries are tiny SQLite scans, cached briefly so the per-sweep predictor
doesn't hammer the store.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Protocol

from .climb import ClimbProfile, typical_profile


class ClimatologyStore(Protocol):
    """What climatology needs from a flight-history store (duck-typed)."""

    def site_burst_alts(self, lat: float, lon: float, *, box_deg: float,
                        sonde_type: str | None) -> list[float]: ...
    def type_descent_bs(self, family: str) -> list[float]: ...
    # Optional (probed with getattr): burst altitudes of a family's (or one
    # variant's) recent flights, whatever their launch site.
    def type_burst_alts(self, family: str, *, subtype: str | None = None) -> list[float]: ...
    # Optional (probed with getattr): density exponents of finished descents.
    def type_descent_alphas(self, family: str) -> list[float]: ...
    # Optional: (descent_b, descent_alpha | None) pairs, newest first, narrowed
    # to a variant and/or a launch-site box - what :meth:`Climatology.chute`
    # prefers over the two per-type lists above.
    def chute_history(self, family: str, *, subtype: str | None = None,
                      lat: float | None = None, lon: float | None = None,
                      box_deg: float = 0.5) -> list[tuple[float, float | None]]: ...
    # Optional: past flights' climb marks ([[alt, t], ...] each, see
    # windfall.climb), narrowed the same way.
    def climb_history(self, family: str, *, subtype: str | None = None,
                      lat: float | None = None, lon: float | None = None,
                      box_deg: float = 0.5) -> list[list]: ...


@dataclass(frozen=True, slots=True)
class ChutePrior:
    """What past flights say about a chute before this one has shown anything:
    the ballistic constant ``b`` (fall speed at rho = 1 kg/m3) and density
    exponent ``alpha`` they centred on, how far flights scatter around each,
    and how the two move together."""

    b: float
    b_sigma: float                 # 1-sigma spread of ln b
    alpha: float | None            # None: too few exponents on record
    alpha_sigma: float | None
    # Correlation of ln b with alpha across flights. Strongly negative where a
    # parachute sometimes fails to open (a streaming chute falls fast AND its
    # speed scales less with density); ignoring it shrinks every such flight
    # toward a typical chute it is visibly not.
    corr: float
    n: int
    scope: str                     # "site" | "subtype" | "type"


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    return s[len(s) // 2]


def _quantile(sorted_vals: list[float], q: float) -> float:
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])


def _robust_sigma(vals: list[float]) -> float:
    """1-sigma spread from the interquartile range - a handful of odd flights
    (a half-burst balloon, a chute that never opened) must not blow it up."""
    s = sorted(vals)
    return (_quantile(s, 0.75) - _quantile(s, 0.25)) / 1.349


class Climatology:
    def __init__(
        self,
        store: ClimatologyStore,
        min_samples: int = 3,
        ttl_seconds: float = 3600.0,
        site_box_deg: float = 0.5,
    ):
        self.store = store
        self.min_samples = min_samples
        self.ttl = ttl_seconds
        self.site_box_deg = site_box_deg
        self._cache: dict[tuple, tuple] = {}  # key -> (at, value)

    def _cached(self, key: tuple, compute):
        hit = self._cache.get(key)
        now = time.monotonic()
        if hit is not None and now - hit[0] < self.ttl:
            return hit[1]
        value = compute()
        if len(self._cache) > 512:
            self._cache.clear()
        self._cache[key] = (now, value)
        return value

    def burst_alt(self, lat: float | None, lon: float | None,
                  sonde_type: str | None = None,
                  subtype: str | None = None, *,
                  site_only: bool = False) -> float | None:
        """Median observed burst altitude of past flights launched near
        (lat, lon); with too few of those, of past flights of the same variant,
        then of the same type, wherever they launched - a receiver's own
        record of a type beats any static table. None below ``min_samples``
        at every level. ``site_only`` stops at the site's own flights, for a
        caller holding something better than a cross-site median to fall back
        on (the outlook's per-site registry entry)."""
        fam = _family(sonde_type)
        site = None if lat is None or lon is None else (round(lat, 1), round(lon, 1))
        key = ("burst", site, fam, subtype, site_only)

        def compute() -> float | None:
            if site is not None:
                alts = self.store.site_burst_alts(
                    lat, lon, box_deg=self.site_box_deg, sonde_type=sonde_type)
                if len(alts) >= self.min_samples:
                    return _median(alts)
            fetch = getattr(self.store, "type_burst_alts", None)
            if site_only or fam is None or fetch is None:
                return None
            for sub in ((subtype, None) if subtype else (None,)):
                alts = fetch(fam, subtype=sub)
                if len(alts) >= self.min_samples:
                    return _median(alts)
            return None

        return self._cached(key, compute)

    def descent_b(self, sonde_type: str | None) -> float | None:
        """Median fitted ballistic constant of past flights of this sonde
        family, or None below ``min_samples``."""
        fam = _family(sonde_type)
        if fam is None:
            return None

        def compute() -> float | None:
            bs = self.store.type_descent_bs(fam)
            if len(bs) < self.min_samples:
                return None
            return _median(bs)

        return self._cached(("b", fam), compute)

    def descent_b_spread(self, sonde_type: str | None) -> float | None:
        """How far a flight's ballistic constant typically sits from the family
        median, as a 1-sigma spread of ln(b); None below ``min_samples``."""
        fam = _family(sonde_type)
        if fam is None:
            return None

        def compute() -> float | None:
            bs = [b for b in self.store.type_descent_bs(fam) if b > 0]
            if len(bs) < self.min_samples:
                return None
            return max(_B_SPREAD_FLOOR, _robust_sigma([math.log(b) for b in bs]))

        return self._cached(("b_sd", fam), compute)

    def descent_exponent(self, sonde_type: str | None) -> tuple[float, float] | None:
        """``(median, 1-sigma spread)`` of the density exponents past descents
        of this sonde family followed (see :mod:`windfall.descent`), or None
        below ``min_samples`` - or with a store that doesn't record them."""
        fam = _family(sonde_type)
        fetch = getattr(self.store, "type_descent_alphas", None)
        if fam is None or fetch is None:
            return None

        def compute() -> tuple[float, float] | None:
            alphas = fetch(fam)
            if len(alphas) < self.min_samples:
                return None
            return (_median(alphas), max(_ALPHA_SPREAD_FLOOR, _robust_sigma(alphas)))

        return self._cached(("alpha", fam), compute)


    def chute(self, sonde_type: str | None, subtype: str | None = None,
              lat: float | None = None, lon: float | None = None,
              scope: str = "site") -> ChutePrior | None:
        """The learned chute for a flight, from the narrowest history with
        ``min_samples`` finished flights: its launch site (when ``lat``/``lon``
        - the launch position - are known), else its variant, else its type.
        ``scope`` caps how narrow to go ("site", "subtype" or "type"). None
        when even the type has too little history."""
        fam = _family(sonde_type)
        if fam is None:
            return None
        tries: list[tuple[str, dict]] = []
        if scope == "site" and lat is not None and lon is not None:
            tries.append(("site", {"lat": lat, "lon": lon,
                                   "box_deg": self.site_box_deg}))
        if scope in ("site", "subtype") and subtype:
            tries.append(("subtype", {"subtype": subtype}))
        tries.append(("type", {}))
        key = ("chute", fam, scope, subtype if len(tries) > 1 else None,
               None if tries[0][0] != "site" else (round(lat, 1), round(lon, 1)))

        def compute() -> ChutePrior | None:
            fetch = getattr(self.store, "chute_history", None)
            for name, kw in tries:
                if fetch is not None:
                    rows = fetch(fam, **kw)
                elif name == "type":       # a store with only the per-type lists
                    rows = [(b, None) for b in self.store.type_descent_bs(fam)]
                    alphas = getattr(self.store, "type_descent_alphas", None)
                    if alphas is not None:
                        rows += [(None, a) for a in alphas(fam)]
                else:
                    continue
                prior = _chute_prior(rows, name, self.min_samples)
                if prior is not None:
                    return prior
            return None

        return self._cached(key, compute)


    def climb_profile(self, lat: float | None, lon: float | None,
                      sonde_type: str | None,
                      subtype: str | None = None) -> ClimbProfile | None:
        """How fast balloons like this one climb at each altitude: the median
        of past flights launched from the same site, else of the same variant,
        else of the same type (see :mod:`windfall.climb`). None without a
        store that keeps climb marks, or with too few flights on record."""
        fam = _family(sonde_type)
        fetch = getattr(self.store, "climb_history", None)
        if fam is None or fetch is None:
            return None
        tries: list[tuple[str, dict]] = []
        if lat is not None and lon is not None:
            tries.append(("site", {"lat": lat, "lon": lon,
                                   "box_deg": self.site_box_deg}))
        if subtype:
            tries.append(("subtype", {"subtype": subtype}))
        tries.append(("type", {}))
        key = ("climb", fam, subtype,
               None if tries[0][0] != "site" else (round(lat, 1), round(lon, 1)))
        need = max(self.min_samples, _CLIMB_MIN_FLIGHTS)

        def compute() -> ClimbProfile | None:
            for name, kw in tries:
                prof = typical_profile(fetch(fam, **kw), name, need)
                if prof is not None:
                    return prof
            return None

        return self._cached(key, compute)


# A rate profile is a curve, not one number: ask for a few more flights.
_CLIMB_MIN_FLIGHTS = 5
# Never claim a family is tighter than this, however alike a few flights look.
_B_SPREAD_FLOOR = 0.15        # ln(b)
_ALPHA_SPREAD_FLOOR = 0.05
# A correlation needs more flights than a median does, and is shrunk toward
# zero until there are many: at the minimum it counts for under half.
_CORR_MIN_PAIRS = 8
_CORR_SHRINK_N = 10.0
_CORR_LIMIT = 0.95


def _ranks(vals: list[float]) -> list[float]:
    order = sorted(range(len(vals)), key=vals.__getitem__)
    ranks = [0.0] * len(vals)
    for r, i in enumerate(order):
        ranks[i] = float(r)
    return ranks


def _rank_corr(xs: list[float], ys: list[float]) -> float:
    """Spearman correlation - one failed chute among sixty must not set it."""
    rx, ry = _ranks(xs), _ranks(ys)
    n = len(rx)
    mx, my = sum(rx) / n, sum(ry) / n
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx <= 0.0 or syy <= 0.0:
        return 0.0
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / math.sqrt(sxx * syy)


def _chute_prior(rows: list[tuple[float | None, float | None]], scope: str,
                 min_samples: int) -> ChutePrior | None:
    bs = [b for b, _ in rows if b is not None and b > 0]
    if len(bs) < min_samples:
        return None
    alphas = [a for _, a in rows if a is not None]
    alpha = alpha_sd = None
    if len(alphas) >= min_samples:
        alpha = _median(alphas)
        alpha_sd = max(_ALPHA_SPREAD_FLOOR, _robust_sigma(alphas))
    pairs = [(math.log(b), a) for b, a in rows
             if b is not None and b > 0 and a is not None]
    corr = 0.0
    if len(pairs) >= _CORR_MIN_PAIRS:
        r = _rank_corr([p[0] for p in pairs], [p[1] for p in pairs])
        r *= len(pairs) / (len(pairs) + _CORR_SHRINK_N)
        corr = max(-_CORR_LIMIT, min(_CORR_LIMIT, r))
    return ChutePrior(
        b=_median(bs),
        b_sigma=max(_B_SPREAD_FLOOR, _robust_sigma([math.log(b) for b in bs])),
        alpha=alpha, alpha_sigma=alpha_sd, corr=corr, n=len(bs), scope=scope)


def _family(sonde_type: str | None) -> str | None:
    """Sonde family key: 'RS41-SGP' and 'RS41-SG' share chute behaviour."""
    if not sonde_type:
        return None
    return sonde_type.upper().split("-")[0]
