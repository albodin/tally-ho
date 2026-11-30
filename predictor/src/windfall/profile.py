"""Binned wind + density profile for one flight.

The ascent track *is* the wind: each consecutive-frame segment yields a
``(wind_u, wind_v)`` sample at ``alt_mid``. We vector-average samples into 150 m
altitude bins (locked) and store measured density in the same structure. The
profile is the single ``(u, v)(alt)`` / ``rho(alt)`` input to the descent
integrator - whether it was filled from ascent (primary) or GFS (fallback),
the integrator is identical.

Each bin also remembers *where and when* its samples were taken, so the
measured→GFS blend (:func:`blended_wind_fn`) can decay trust in the measured
column as the descending payload drifts away from it or the sample ages.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, replace
from typing import Callable, Iterable

import numpy as np

from .atmosphere import isa_density, measured_density
from .config import ProfileConfig
from .geo import _R_KM, haversine_km, normalize_lon
from .kinematics import segment
from .models import Frame, WindBin

# 4-D wind field: (lat_deg, lon_deg, alt_m, sim_seconds) -> (u, v) m/s
WindFieldFn = Callable[[float, float, float, float], "tuple[float, float] | None"]


class FlightProfile:
    """Altitude-binned wind/density profile with edge-fill policy."""

    def __init__(self, bin_size_m: float = 150.0, gap_fill_m: float = 600.0):
        self.bin_size_m = bin_size_m
        # interior altitude gaps wider than this are filled from GFS (when
        # available) instead of linearly interpolating across the hole
        self.gap_fill_m = gap_fill_m
        self._bins: dict[int, WindBin] = {}
        # Optional GFS wind filler, used ABOVE/BELOW the sampled range and for
        # wide interior gaps. Signature: (alt_m) -> (u, v) | None.
        self.gfs_fill: Callable[[float], tuple[float, float] | None] | None = None
        self._sorted_index: list[int] | None = None  # cache of sampled bin idxs
        self._rho_index: list[int] | None = None     # ...of bins carrying rho
        self._rho_alts: list[float] | None = None    # bin centres parallel to it

    # ---- construction -----------------------------------------------------
    def _idx(self, alt: float) -> int:
        return int(alt // self.bin_size_m)

    def add_sample(
        self,
        alt: float,
        u: float,
        v: float,
        rho: float | None = None,
        lat: float | None = None,
        lon: float | None = None,
        t: float | None = None,
        weight_cap: int | None = None,
    ) -> None:
        """Vector-average a wind sample (and optional density / position / time
        metadata) into its bin.

        ``weight_cap`` bounds the *effective* weight of what the bin already
        holds: the existing average counts as at most that many samples, so a
        stream of fresh samples (live descent refresh) quickly
        dominates a stale ascent average instead of drowning in its count."""
        idx = self._idx(alt)
        b = self._bins.get(idx)
        if b is None:
            center = (idx + 0.5) * self.bin_size_m
            self._bins[idx] = WindBin(alt=center, u=u, v=v, rho=rho, n=1,
                                      lat=lat, lon=lon, t=t)
            self._sorted_index = None
            self._rho_index = None
            return
        n = b.n if weight_cap is None else min(b.n, weight_cap)
        b.u = (b.u * n + u) / (n + 1)
        b.v = (b.v * n + v) / (n + 1)
        if rho is not None:
            if b.rho is None:
                b.rho = rho
                self._rho_index = None
            else:
                # density bins also scalar-average over contributing samples
                b.rho = (b.rho * n + rho) / (n + 1)
        if lat is not None:
            b.lat = lat if b.lat is None else b.lat + (lat - b.lat) / (n + 1)
        if lon is not None:
            if b.lon is None:
                b.lon = lon
            else:
                delta = (lon - b.lon + 180.0) % 360.0 - 180.0
                b.lon = normalize_lon(b.lon + delta / (n + 1))
        if t is not None:
            b.t = t if b.t is None else b.t + (t - b.t) / (n + 1)
        b.n += 1

    def copy(self) -> "FlightProfile":
        """An independent copy for cross-thread snapshots (see
        ``Flight.snapshot``). Bins must be copied - :meth:`add_sample` mutates
        them in place - but ``gfs_fill`` is shared: it is only ever assigned,
        never mutated. Index caches start empty and rebuild lazily. Far cheaper
        than ``copy.deepcopy``, which recurses into every bin's fields."""
        out = FlightProfile(bin_size_m=self.bin_size_m, gap_fill_m=self.gap_fill_m)
        out._bins = {i: replace(b) for i, b in self._bins.items()}
        out.gfs_fill = self.gfs_fill
        return out

    # ---- queries ----------------------------------------------------------
    def is_empty(self) -> bool:
        return not self._bins

    @property
    def n_bins(self) -> int:
        """Number of sampled altitude bins."""
        return len(self._bins)

    def alt_range(self) -> tuple[float, float] | None:
        if not self._bins:
            return None
        idxs = self._index()
        return (idxs[0] * self.bin_size_m, (idxs[-1] + 1) * self.bin_size_m)

    def _index(self) -> list[int]:
        if self._sorted_index is None:
            self._sorted_index = sorted(self._bins)
        return self._sorted_index

    def bin_near(self, alt: float) -> WindBin | None:
        """The sampled bin whose centre is nearest ``alt`` (None when empty)."""
        idxs = self._index()
        if not idxs:
            return None
        pos = bisect.bisect_left(idxs, self._idx(alt))
        best: WindBin | None = None
        for cand in idxs[max(0, pos - 1):pos + 1]:
            b = self._bins[cand]
            if best is None or abs(b.alt - alt) < abs(best.alt - alt):
                best = b
        return best

    def wind(self, alt: float) -> tuple[float, float]:
        """Wind ``(u, v)`` at altitude. Inside the sampled range, linearly
        interpolate between the centres of the surrounding sampled bins (the
        half-bins past the end centres clamp). Interior gaps wider than
        ``gap_fill_m`` and altitudes outside the range fill from GFS if
        configured, else clamp/lerp."""
        if not self._bins:
            if self.gfs_fill is not None:
                filled = self.gfs_fill(alt)
                if filled is not None:
                    return filled
            return (0.0, 0.0)
        idxs = self._index()
        lo, hi = idxs[0], idxs[-1]
        idx = self._idx(alt)
        if idx < lo or idx > hi:
            if self.gfs_fill is not None:
                filled = self.gfs_fill(alt)
                if filled is not None:
                    return filled
            edge = self._bins[lo] if idx < lo else self._bins[hi]
            return (edge.u, edge.v)
        # rightmost sampled bin at-or-below alt's bin, then pick the neighbour
        # on alt's side of that bin centre
        pos = bisect.bisect_right(idxs, idx) - 1
        below = self._bins[idxs[pos]]
        if alt < below.alt:
            if pos == 0:
                return (below.u, below.v)
            return self._lerp_or_fill(self._bins[idxs[pos - 1]], below, alt)
        if pos + 1 >= len(idxs):
            return (below.u, below.v)
        return self._lerp_or_fill(below, self._bins[idxs[pos + 1]], alt)

    def _lerp_or_fill(self, a: WindBin, b: WindBin, alt: float) -> tuple[float, float]:
        if (b.alt - a.alt) > self.gap_fill_m and self.gfs_fill is not None:
            filled = self.gfs_fill(alt)
            if filled is not None:
                return filled
        return self._lerp(a, b, alt)

    @staticmethod
    def _lerp(a: WindBin, b: WindBin, alt: float) -> tuple[float, float]:
        span = b.alt - a.alt
        t = 0.0 if span <= 0 else min(1.0, max(0.0, (alt - a.alt) / span))
        return (a.u + t * (b.u - a.u), a.v + t * (b.v - a.v))

    def _rho_idx(self) -> tuple[list[int], list[float]]:
        if self._rho_index is None:
            self._rho_index = sorted(
                i for i, b in self._bins.items() if b.rho is not None and b.rho > 0.0)
            self._rho_alts = [self._bins[i].alt for i in self._rho_index]
        return self._rho_index, self._rho_alts  # type: ignore[return-value]

    def density(self, alt: float) -> float:
        """Air density at altitude. Inside the measured-rho range, log-linear
        interpolation between bin centres (density is exponential-ish in
        altitude). Outside it, ISA *scaled to match the nearest measured edge*,
        so the handoff is continuous instead of stepping onto raw ISA exactly
        where the descent is fastest."""
        idxs, alts = self._rho_idx()
        if not idxs:
            return isa_density(alt)
        lo_b = self._bins[idxs[0]]
        hi_b = self._bins[idxs[-1]]
        if alt <= lo_b.alt:
            return isa_density(alt) * (lo_b.rho / isa_density(lo_b.alt))
        if alt >= hi_b.alt:
            return isa_density(alt) * (hi_b.rho / isa_density(hi_b.alt))
        pos = bisect.bisect_right(alts, alt)
        a = self._bins[idxs[pos - 1]]
        b = self._bins[idxs[pos]]
        span = b.alt - a.alt
        t = 0.0 if span <= 0 else (alt - a.alt) / span
        return a.rho * (b.rho / a.rho) ** t

    def measured_fraction(self, alt_from: float, alt_to: float) -> float:
        """Fraction of the altitude interval [alt_to, alt_from] (a descent from
        ``alt_from`` down to ``alt_to``) covered by the measured sampled range.
        Drives the uncertainty radius."""
        rng = self.alt_range()
        span = alt_from - alt_to
        if rng is None or span <= 0:
            return 0.0
        lo = max(alt_to, rng[0])
        hi = min(alt_from, rng[1])
        return max(0.0, min(1.0, (hi - lo) / span))

    # ---- persistence ------------------------------------------------------
    def to_json(self) -> dict:
        return {
            "bin_size_m": self.bin_size_m,
            "gap_fill_m": self.gap_fill_m,
            "bins": [b.to_json() for _, b in sorted(self._bins.items())],
        }

    @classmethod
    def from_json(cls, d: dict, gap_fill_m: float | None = None) -> "FlightProfile":
        """Rebuild a saved profile. ``gap_fill_m`` is configuration, not data:
        pass the live value (saved profiles predate it being stored, and a
        retuned setting should apply to restored flights too); absent, the
        stored value, else the constructor default."""
        if gap_fill_m is None:
            gap_fill_m = d.get("gap_fill_m")
        p = (cls(bin_size_m=d.get("bin_size_m", 150.0)) if gap_fill_m is None
             else cls(bin_size_m=d.get("bin_size_m", 150.0), gap_fill_m=gap_fill_m))
        for raw in d.get("bins", []):
            b = WindBin.from_json(raw)
            p._bins[p._idx(b.alt)] = b
        p._sorted_index = None
        p._rho_index = None
        return p


@dataclass(slots=True)
class WindResidualStats:
    """Per-flight forecast error, measured from the ascent measured-minus-model
    residual Δ(z) = measured − model at each sampled bin's own place/time.

    This is a free, same-day, same-airmass measurement of how wrong the model
    winds are for *this* flight - the ensemble sizes its wind spread from it
    instead of a corpus-average constant, so a calm well-forecast day gets
    a tight radius and a high-disagreement day a wide one."""

    n_bins: int
    sigma_mps: float        # de-biased per-component RMS residual (random error)
    bias_u: float           # mean Δu (systematic eastward error), m/s
    bias_v: float           # mean Δv (systematic northward error), m/s
    bias_pc_mps: float      # per-component RMS of the bias vector
    corr_len_m: float       # vertical correlation length of the residual


# Model wind at an absolute time: (lat_deg, lon_deg, alt_m, epoch_s) -> (u, v)
ModelAtFn = Callable[[float, float, float, float], "tuple[float, float] | None"]


def ascent_residuals(
    profile: FlightProfile,
    field: WindFieldFn,
    t0_epoch: float | None = None,
    model_at: ModelAtFn | None = None,
    cache: dict | None = None,
) -> dict[int, tuple[float, float]]:
    """Measured-minus-model wind ``{bin index: (du, dv)}`` for every sampled bin
    that carries a position, with the model sampled at the bin's own place
    *and time*.

    ``model_at`` samples the model at an absolute time. Without it ``field``
    (anchored at ``t0_epoch``) is asked at the bin's negative sim-time, which
    a forecast-pair field clamps to its earliest hour - up to an hour or two
    of model tendency then leaks into the "error".

    ``cache`` (``{index: (n, u, du, dv)}``, owned by the caller, one per flight)
    makes repeat calls free: a bin is only re-sampled once it has gained
    samples, so a prediction every few seconds costs a handful of model
    lookups, not the whole column."""
    out: dict[int, tuple[float, float]] = {}
    for idx in profile._index():
        b = profile._bins[idx]
        if b.lat is None or b.lon is None:
            continue
        if cache is not None:
            hit = cache.get(idx)
            if hit is not None and hit[0] == b.n and hit[1] == b.u:
                out[idx] = (hit[2], hit[3])
                continue
        if model_at is not None and b.t is not None:
            m = model_at(b.lat, b.lon, b.alt, b.t)
        else:
            sim_t = (b.t - t0_epoch) if (t0_epoch is not None and b.t is not None) else 0.0
            m = field(b.lat, b.lon, b.alt, sim_t)
        if m is None:
            continue
        du, dv = b.u - m[0], b.v - m[1]
        out[idx] = (du, dv)
        if cache is not None:
            cache[idx] = (b.n, b.u, du, dv)
    return out


def wind_residual_stats(
    profile: FlightProfile,
    field: WindFieldFn,
    t0_epoch: float | None = None,
    min_bins: int = 8,
    default_corr_len_m: float = 1500.0,
    residuals: dict[int, tuple[float, float]] | None = None,
) -> WindResidualStats | None:
    """Measured-minus-model wind statistics over the sampled ascent column.

    Samples the model ``field`` at each measured bin's own (lat, lon, alt, t) and
    reduces the residual to a bias, a de-biased scatter, and a vertical
    correlation length. ``residuals`` (from :func:`ascent_residuals`) skips the
    sampling when the caller already holds them. Returns None when fewer than
    ``min_bins`` bins carry both a measured vector and a model sample (then the
    caller keeps the global ensemble constants)."""
    if residuals is None:
        residuals = ascent_residuals(profile, field, t0_epoch)
    items: list[tuple[float, float, float]] = [
        (profile._bins[idx].alt, d[0], d[1]) for idx, d in sorted(residuals.items())]
    n = len(items)
    if n < min_bins:
        return None
    du = [x[1] for x in items]
    dv = [x[2] for x in items]
    bias_u = sum(du) / n
    bias_v = sum(dv) / n
    ru = [x - bias_u for x in du]
    rv = [x - bias_v for x in dv]
    var = sum(a * a + c * c for a, c in zip(ru, rv)) / (2 * n)
    sigma = math.sqrt(max(var, 0.0))
    bias_pc = math.sqrt((bias_u * bias_u + bias_v * bias_v) / 2.0)
    # vertical correlation length from the lag-1 autocorrelation of the
    # altitude-sorted residual series (dalt = median bin spacing)
    corr_len = default_corr_len_m
    if n >= 3 and sigma > 1e-6:
        num = sum(ru[i] * ru[i + 1] + rv[i] * rv[i + 1] for i in range(n - 1))
        den = sum(ru[i] * ru[i] + rv[i] * rv[i] for i in range(n - 1))
        if den > 0:
            lag1 = num / den
            alts = [x[0] for x in items]
            dalts = sorted(alts[i + 1] - alts[i] for i in range(n - 1))
            dalt = dalts[len(dalts) // 2]
            if 0.05 < lag1 < 0.995 and dalt > 0:
                corr_len = min(6000.0, max(200.0, -dalt / math.log(lag1)))
    return WindResidualStats(n_bins=n, sigma_mps=sigma, bias_u=bias_u, bias_v=bias_v,
                             bias_pc_mps=bias_pc, corr_len_m=corr_len)


def _haversine_np(lat1, lon1, lat2, lon2):
    """Vectorised great-circle distance (km), matching :func:`geo.haversine_km`
    (same ``_lon_delta`` wrap and earth radius)."""
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians((lon2 - lon1 + 180.0) % 360.0 - 180.0)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * _R_KM * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def blended_wind_fn(
    profile: FlightProfile,
    gfs_fn: WindFieldFn,
    cfg: ProfileConfig,
    t0_epoch: float | None = None,
    ground_fn: Callable[[float, float], float] | None = None,
) -> WindFieldFn:
    """Blend the measured ascent column with a 4-D GFS field.

    Inside the measured range the weight on the measured wind decays
    exponentially with (a) the horizontal distance between the integrator's
    current position and where that altitude was actually sampled, and (b) the
    age of the sample at integration time. Altitudes falling in a wide
    unsampled hole, or outside the measured range entirely, use pure GFS.
    Below ``gfs_blend_min_agl_m`` above ground (when a ground model is wired)
    the measured column is ignored outright: boundary-layer winds at the
    landing zone are terrain-local, not what the launch site measured.
    """
    rng = profile.alt_range()
    d0 = max(cfg.gfs_blend_distance_km, 1e-6)
    a0 = max(cfg.gfs_blend_age_s, 1e-6)

    def wind(lat: float, lon: float, alt: float, sim_t: float):
        g = gfs_fn(lat, lon, alt, sim_t)
        if rng is None or not (rng[0] <= alt < rng[1]):
            return g if g is not None else profile.wind(alt)
        mu, mv = profile.wind(alt)
        if g is None:
            return (mu, mv)
        if ground_fn is not None and cfg.gfs_blend_min_agl_m > 0.0 \
                and (alt - ground_fn(lat, lon)) < cfg.gfs_blend_min_agl_m:
            return g
        b = profile.bin_near(alt)
        w = 1.0
        if b is not None:
            if abs(b.alt - alt) > cfg.interior_gap_fill_m:
                return g  # unsampled hole → trust GFS outright
            arg = 0.0
            if b.lat is not None and b.lon is not None:
                arg += haversine_km(lat, lon, b.lat, b.lon) / d0
            if t0_epoch is not None and b.t is not None:
                arg += max(0.0, (t0_epoch + sim_t) - b.t) / a0
            w = math.exp(-arg)
        gu, gv = g
        return (w * mu + (1.0 - w) * gu, w * mv + (1.0 - w) * gv)

    # ---- batched twin of wind() for the vectorised ensemble (GFS path) ----
    # Same result as calling wind() per member; the branches become masks, and
    # the (u, v) pairs ride ONE complex array (u + jv) - at ensemble sizes the
    # cost is numpy call dispatch, not flops, and complex halves the calls.
    # Prereqs (measured column on a grid, sampled-bin arrays) are built lazily on
    # the first .batch call, so the scalar path pays nothing.
    _prep: dict = {}
    gfs_batch = getattr(gfs_fn, "batch", None)
    gfs_batch_c = getattr(gfs_fn, "batch_c", None)

    def _prepare() -> dict:
        if _prep:
            return _prep
        top = (rng[1] if rng is not None else 32_000.0) + 20.0
        mg = np.arange(0.0, top, 10.0)
        mc = np.empty(mg.size, dtype=np.complex128)
        for i, z in enumerate(mg):
            u, v = profile.wind(float(z))
            mc[i] = complex(u, v)
        idxs = profile._index()

        def col(attr):
            return np.array([
                getattr(profile._bins[i], attr)
                if getattr(profile._bins[i], attr) is not None else np.nan
                for i in idxs], dtype=float) if idxs else np.zeros(0)

        blat, blon, bt = col("lat"), col("lon"), col("t")
        has_pos = ~(np.isnan(blat) | np.isnan(blon))
        # NaN-free bin arrays: bins without a position get a dummy (masked via
        # has_pos below); bins without a time get +inf so max(0, T - t) == 0 -
        # exactly the scalar's "no age term".
        blat = np.where(has_pos, blat, 0.0)
        blon = np.where(has_pos, blon, 0.0)
        bt = np.where(np.isnan(bt), np.inf, bt)
        balt = (np.array([profile._bins[i].alt for i in idxs], dtype=float)
                if idxs else np.zeros(0))
        _prep.update(mg=mg, mc=mc, balt=balt, blat=blat, blon=blon, bt=bt,
                     has_pos=has_pos, all_pos=bool(has_pos.all()))
        if balt.size:
            # Fine-grid tables for the shared fast path: everything that depends
            # only on altitude (nearest bin, gap/range mask, bin place/time) is
            # precomputed per 10 m row, so a step is an index plus gathers
            # instead of searchsorted + argmin arithmetic. Quantising member
            # altitude to the row centre moves hole/range boundaries by <= 5 m -
            # noise against the 150 m bins, and the exact (shared=False) path
            # keeps the un-quantised logic.
            pos = np.minimum(np.searchsorted(balt, mg), balt.size - 1)
            posm = np.maximum(pos - 1, 0)
            near = np.where(np.abs(balt[posm] - mg) < np.abs(balt[pos] - mg), posm, pos)
            _prep.update(
                ok_g=((mg >= rng[0]) & (mg < rng[1])
                      & (np.abs(balt[near] - mg) <= cfg.interior_gap_fill_m)),
                brad_g=np.radians(blat)[near], blon_g=blon[near],
                cosb_g=np.cos(np.radians(blat))[near], bt_g=bt[near],
                has_pos_g=has_pos[near],
            )
        return _prep

    def batch_c(lats, lons, alts, sim_t: float = 0.0, shared: bool = False,
                grounds=None):
        # shared=True: sample the GFS column once at the member
        # centroid instead of per ~5 km bucket - see CubePairWind.batch_c - and
        # take the fine-grid fast path below. Only the model sampling is shared;
        # the blend weight stays per-member (each member's distance/age to the
        # ascent bin genuinely differs). ``grounds`` (optional, per-member
        # elevations the caller already has) replaces the per-member ground_fn
        # loop for the AGL floor; the exact path ignores it and re-queries, so
        # shared=False stays bit-comparable to the scalar.
        lats = np.asarray(lats, dtype=float)
        lons = np.asarray(lons, dtype=float)
        alts = np.asarray(alts, dtype=float)
        n = alts.shape[0]
        if gfs_batch_c is not None:
            gc = gfs_batch_c(lats, lons, alts, sim_t, shared=shared)
        elif gfs_batch is not None:
            gu, gv = (gfs_batch(lats, lons, alts, sim_t, shared=True) if shared
                      else gfs_batch(lats, lons, alts, sim_t))
            gc = gu + 1j * gv
        else:
            gc = np.empty(n, dtype=np.complex128)
            for i in range(n):
                g = gfs_fn(float(lats[i]), float(lons[i]), float(alts[i]), sim_t)
                if g is None:
                    g = profile.wind(float(alts[i]))
                gc[i] = complex(g[0], g[1])
        if rng is None:
            return gc
        c = _prepare()
        if c["balt"].size == 0:
            return gc
        min_agl = cfg.gfs_blend_min_agl_m

        if shared:
            # ---- fast path: per-member work is an index, gathers, and the
            # weight arithmetic; no searchsorted, no ground_fn loop ----
            gi = (alts * 0.1 + 0.5).astype(np.intp)
            np.minimum(gi, c["mg"].size - 1, out=gi)
            np.maximum(gi, 0, out=gi)
            blend_ok = c["ok_g"][gi]
            if not blend_ok.any():
                return gc
            if grounds is not None:
                if min_agl > 0.0:
                    blend_ok = blend_ok & ((alts - grounds) >= min_agl)
            elif ground_fn is not None and min_agl > 0.0:
                low = blend_ok & (alts < 9_000.0 + min_agl)
                if low.any():
                    grd = np.zeros(n)
                    for i in np.nonzero(low)[0]:
                        grd[i] = ground_fn(float(lats[i]), float(lons[i]))
                    blend_ok &= ~(low & ((alts - grd) < min_agl))
            # equirectangular distance: error <1% even at 100 km, invisible
            # through exp(-d/60km); the exact path keeps true haversine
            p1 = np.radians(lats)
            dphi = c["brad_g"][gi] - p1
            dlam = np.radians((lons - c["blon_g"][gi] + 180.0) % 360.0 - 180.0)
            arg = np.sqrt(dphi * dphi + (c["cosb_g"][gi] * dlam) ** 2) * (_R_KM / d0)
            if not c["all_pos"]:
                arg = np.where(c["has_pos_g"][gi], arg, 0.0)
            if t0_epoch is not None:
                arg += np.maximum(0.0, (t0_epoch + sim_t) - c["bt_g"][gi]) * (1.0 / a0)
            np.negative(arg, out=arg)
            w = np.exp(arg, out=arg)
            # measured wind snapped to the member's 10 m row (<= 5 m of the
            # true altitude, an order below the 150 m bins feeding the column)
            mcw = c["mc"][gi]
            return np.where(blend_ok, w * mcw + (1.0 - w) * gc, gc)

        balt = c["balt"]
        blend_ok = (alts >= rng[0]) & (alts < rng[1])
        if not blend_ok.any():
            return gc
        # AGL floor: only members within min_agl of any Earth terrain can trip it
        if ground_fn is not None and min_agl > 0.0:
            low = blend_ok & (alts < 9_000.0 + min_agl)
            if low.any():
                grd = np.zeros(n)
                for i in np.nonzero(low)[0]:
                    grd[i] = ground_fn(float(lats[i]), float(lons[i]))
                blend_ok &= ~(low & ((alts - grd) < min_agl))
        # nearest sampled bin by altitude (== scalar bin_near); wide alt gap = hole
        pos = np.clip(np.searchsorted(balt, alts), 0, balt.size - 1)
        posm = np.clip(pos - 1, 0, balt.size - 1)
        nearest = np.where(np.abs(balt[posm] - alts) < np.abs(balt[pos] - alts), posm, pos)
        blend_ok &= np.abs(balt[nearest] - alts) <= cfg.interior_gap_fill_m
        # weight = exp(-(distance/d0 + age/a0)) from the sampled bin's place/time
        arg = _haversine_np(lats, lons, c["blat"][nearest], c["blon"][nearest]) * (1.0 / d0)
        if not c["all_pos"]:
            arg = np.where(c["has_pos"][nearest], arg, 0.0)
        if t0_epoch is not None:
            arg += np.maximum(0.0, (t0_epoch + sim_t) - c["bt"][nearest]) * (1.0 / a0)
        w = np.exp(-arg)
        mcw = np.interp(alts, c["mg"], c["mc"])
        return np.where(blend_ok, w * mcw + (1.0 - w) * gc, gc)

    def batch(lats, lons, alts, sim_t: float = 0.0, shared: bool = False,
              grounds=None):
        out = batch_c(lats, lons, alts, sim_t, shared=shared, grounds=grounds)
        return out.real, out.imag

    wind.batch = batch
    wind.batch_c = batch_c
    return wind


def plausible_segment(seg, cfg: ProfileConfig) -> bool:
    """Plausibility gate against GPS glitches before binning."""
    if seg is None or seg.dt < cfg.min_dt_seconds:
        return False
    if seg.horizontal_speed > cfg.max_horizontal_mps:
        return False
    if abs(seg.vertical_rate) > cfg.max_alt_step_mps:
        return False
    return True


def update_profile_from_pair(
    profile: FlightProfile, a: Frame, b: Frame, cfg: ProfileConfig,
    weight_cap: int | None = None,
) -> bool:
    """Add the wind/density sample from consecutive ascent frames (a, b) to the
    profile if it passes the plausibility gate. Returns True if added."""
    seg = segment(a, b)
    if not plausible_segment(seg, cfg):
        return False
    # Density from the *upper* frame's P/T (associated with alt_mid is fine -
    # density varies slowly with altitude across one 150 m bin).
    rho = None
    if b.pressure is not None and b.temp is not None:
        rho = measured_density(b.pressure, b.temp, alt_m=b.alt)
    lon_mid = normalize_lon(a.lon + ((b.lon - a.lon + 180.0) % 360.0 - 180.0) / 2.0)
    profile.add_sample(seg.alt_mid, seg.wind_u, seg.wind_v, rho,
                       lat=(a.lat + b.lat) / 2.0, lon=lon_mid, t=(a.t + b.t) / 2.0,
                       weight_cap=weight_cap)
    return True


def build_ascent_profile(
    frames: Iterable[Frame], cfg: ProfileConfig | None = None
) -> FlightProfile:
    """Build a profile from an ordered sequence of ascent frames."""
    cfg = cfg or ProfileConfig()
    profile = FlightProfile(bin_size_m=cfg.bin_size_m, gap_fill_m=cfg.interior_gap_fill_m)
    prev: Frame | None = None
    for f in frames:
        if prev is not None:
            update_profile_from_pair(profile, prev, f, cfg)
        prev = f
    return profile


def _model_batch_c(gfs_fn: WindFieldFn, profile: FlightProfile, lats, lons, alts,
                   sim_t: float, shared: bool):
    """The raw model field for a batch of members as one complex u + jv array,
    through whichever batch protocol the field offers (scalar loop otherwise)."""
    batch_c = getattr(gfs_fn, "batch_c", None)
    if batch_c is not None:
        return batch_c(lats, lons, alts, sim_t, shared=shared)
    batch = getattr(gfs_fn, "batch", None)
    if batch is not None:
        gu, gv = (batch(lats, lons, alts, sim_t, shared=True) if shared
                  else batch(lats, lons, alts, sim_t))
        return gu + 1j * gv
    gc = np.empty(alts.shape[0], dtype=np.complex128)
    for i in range(alts.shape[0]):
        g = gfs_fn(float(lats[i]), float(lons[i]), float(alts[i]), sim_t)
        if g is None:
            g = profile.wind(float(alts[i]))
        gc[i] = complex(g[0], g[1])
    return gc


_MAX_TERRAIN_M = 8900.0      # nothing on Earth stands higher


def bias_corrected_wind_fn(
    profile: FlightProfile,
    gfs_fn: WindFieldFn,
    cfg: ProfileConfig,
    t0_epoch: float | None = None,
    ground_fn: Callable[[float, float], float] | None = None,
    residuals: dict[int, tuple[float, float]] | None = None,
) -> WindFieldFn:
    """The bias formulation: ``wind = model + w·(measured - model at the
    place/time the layer was sampled)``.

    Unlike :func:`blended_wind_fn` (which *replaces* model wind with the
    measured value as w→1), this keeps the model field's own spatial and
    temporal structure and only shifts it by the measured-minus-model offset
    Δ(z) the sonde observed on the way up. That offset is a property of the
    forecast, not of the launch site, so it stays worth applying far further
    than the measured wind itself: on real descents the best weight on Δ was
    still ~0.5 at 100-200 km and two hours' separation,
    where the blend's weight has decayed to a few percent - and applying it
    cut the wind part of the landing error by ~18% from above 10 km.

    ``w = bias_weight · exp(-(distance/bias_distance_km + age/bias_age_s))``,
    tapering below ``gfs_blend_min_agl_m`` above ground to ``bias_floor_weight``
    of itself at the surface: boundary-layer flow is terrain-local, but the
    offset still carries some signal there (the blend cuts off outright).
    Δ(z) interpolates between sampled bins; a hole wider than
    ``interior_gap_fill_m`` and anything outside the measured range get the
    model unshifted. ``residuals`` (:func:`ascent_residuals`) supplies Δ per
    bin when the caller already holds it.

    Carries the ``.batch`` / ``.batch_c`` protocol the vectorised ensemble
    consumes, like the blend."""
    rng = profile.alt_range()
    d0 = max(cfg.bias_distance_km, 1e-6)
    a0 = max(cfg.bias_age_s, 1e-6)
    w0 = min(max(cfg.bias_weight, 0.0), 1.0)
    min_agl = max(0.0, cfg.gfs_blend_min_agl_m)
    floor_w = min(max(cfg.bias_floor_weight, 0.0), 1.0)
    gap = cfg.interior_gap_fill_m
    if residuals is None:
        residuals = ascent_residuals(profile, gfs_fn, t0_epoch)
    # altitude-sorted bins that carry a residual (and so a position)
    idxs = [i for i in profile._index() if i in residuals]
    bins = [profile._bins[i] for i in idxs]
    balt = [b.alt for b in bins]
    n_b = len(bins)

    def _delta(alt: float):
        """``(du, dv, nearest bin)`` at ``alt``, or None in a hole / off the
        ends of what was sampled."""
        pos = bisect.bisect_left(balt, alt)
        lo = max(0, pos - 1)
        hi = min(n_b - 1, pos)
        near = lo if abs(balt[lo] - alt) <= abs(balt[hi] - alt) else hi
        if abs(balt[near] - alt) > gap:
            return None
        if hi == lo or balt[hi] - balt[lo] > gap:
            d = residuals[idxs[near]]
            return d[0], d[1], bins[near]
        f = min(1.0, max(0.0, (alt - balt[lo]) / (balt[hi] - balt[lo])))
        a, b = residuals[idxs[lo]], residuals[idxs[hi]]
        return a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), bins[near]

    def wind(lat: float, lon: float, alt: float, sim_t: float):
        g = gfs_fn(lat, lon, alt, sim_t)
        if g is None:
            return profile.wind(alt)
        if n_b == 0 or rng is None or not (rng[0] <= alt < rng[1]):
            return g
        d = _delta(alt)
        if d is None:
            return g
        du, dv, b = d
        arg = haversine_km(lat, lon, b.lat, b.lon) / d0
        if t0_epoch is not None and b.t is not None:
            arg += max(0.0, (t0_epoch + sim_t) - b.t) / a0
        w = w0 * math.exp(-arg)
        # the taper only exists within min_agl of the ground: above the
        # highest terrain plus that, skip the elevation lookup altogether
        if (ground_fn is not None and min_agl > 0.0 and floor_w < 1.0
                and alt < _MAX_TERRAIN_M + min_agl):
            agl = alt - ground_fn(lat, lon)
            if agl < min_agl:
                w *= floor_w + (1.0 - floor_w) * max(0.0, agl) / min_agl
        return (g[0] + w * du, g[1] + w * dv)

    # ---- batched twin for the vectorised ensemble --------------------------
    # Everything that depends only on altitude - Δ, the hole/range mask, the
    # sampled bin's place and time - is tabulated per 10 m row on first use, so
    # a step is an index plus gathers. Quantising member altitude to the row
    # centre moves a hole boundary by <= 5 m, noise against the 150 m bins.
    _prep: dict = {}

    def _prepare() -> dict:
        if _prep:
            return _prep
        top = (rng[1] if rng is not None else 0.0) + 20.0
        mg = np.arange(0.0, top, 10.0)
        dc = np.zeros(mg.size, dtype=np.complex128)
        ok = np.zeros(mg.size, dtype=bool)
        near = np.zeros(mg.size, dtype=np.intp)
        if n_b and rng is not None:
            for i, z in enumerate(mg):
                z = float(z)
                if not (rng[0] <= z < rng[1]):
                    continue
                d = _delta(z)
                if d is None:
                    continue
                dc[i] = complex(d[0], d[1])
                ok[i] = True
                near[i] = bisect.bisect_left(balt, d[2].alt)
        blat = np.array([b.lat for b in bins], dtype=float)
        blon = np.array([b.lon for b in bins], dtype=float)
        bt = np.array([b.t if b.t is not None else np.inf for b in bins], dtype=float)
        _prep.update(
            mg=mg, dc=dc, ok=ok,
            brad=np.radians(blat)[near] if n_b else np.zeros(mg.size),
            blon=blon[near] if n_b else np.zeros(mg.size),
            cosb=np.cos(np.radians(blat))[near] if n_b else np.ones(mg.size),
            bt=bt[near] if n_b else np.full(mg.size, np.inf),
        )
        return _prep

    def batch_c(lats, lons, alts, sim_t: float = 0.0, shared: bool = False,
                grounds=None):
        lats = np.asarray(lats, dtype=float)
        lons = np.asarray(lons, dtype=float)
        alts = np.asarray(alts, dtype=float)
        gc = _model_batch_c(gfs_fn, profile, lats, lons, alts, sim_t, shared)
        if n_b == 0 or rng is None:
            return gc
        c = _prepare()
        gi = (alts * 0.1 + 0.5).astype(np.intp)
        np.minimum(gi, c["mg"].size - 1, out=gi)
        np.maximum(gi, 0, out=gi)
        ok = c["ok"][gi] & (alts >= rng[0]) & (alts < rng[1])
        if not ok.any():
            return gc
        # equirectangular distance: <1% off even at 100 km, invisible through
        # exp(-d/250 km)
        dphi = c["brad"][gi] - np.radians(lats)
        dlam = np.radians((lons - c["blon"][gi] + 180.0) % 360.0 - 180.0)
        arg = np.sqrt(dphi * dphi + (c["cosb"][gi] * dlam) ** 2) * (_R_KM / d0)
        if t0_epoch is not None:
            arg += np.maximum(0.0, (t0_epoch + sim_t) - c["bt"][gi]) * (1.0 / a0)
        w = w0 * np.exp(-arg)
        if min_agl > 0.0 and floor_w < 1.0 and (grounds is not None or ground_fn is not None):
            if grounds is not None:
                agl = alts - grounds
            else:
                # only members within min_agl of any Earth terrain can be tapered
                agl = np.full(alts.shape[0], np.inf)
                for i in np.nonzero(ok & (alts < 9_000.0 + min_agl))[0]:
                    agl[i] = alts[i] - ground_fn(float(lats[i]), float(lons[i]))
            w = w * (floor_w + (1.0 - floor_w) * np.clip(agl / min_agl, 0.0, 1.0))
        return np.where(ok, gc + w * c["dc"][gi], gc)

    def batch(lats, lons, alts, sim_t: float = 0.0, shared: bool = False,
              grounds=None):
        out = batch_c(lats, lons, alts, sim_t, shared=shared, grounds=grounds)
        return out.real, out.imag

    wind.batch = batch
    wind.batch_c = batch_c
    return wind
