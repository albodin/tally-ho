"""Descent-rate model.

Fall speed is modelled as a power law of air density,
``v(rho) = b · rho^(-alpha)``, where ``b`` is the payload's ballistic constant
(its fall speed at ``rho = 1 kg/m^3``, roughly 2 km altitude) and ``alpha``
the density exponent.

A rigid body with constant drag gives ``alpha = 0.5`` - the textbook parachute.
Real radiosondes do not fall that way: measured on real descents, the
exponent that carries a flight from where it is to the ground has a median
near 0.4, ranges 0.2-0.6 flight to flight, and differs by sonde family and
rigging (about 0.33 to 0.50). Balloon remnants,
line and a small chute shed drag as the air thickens, so a sonde falls *slower*
aloft than its low-altitude ballistic constant implies. Pinning ``alpha`` at
0.5 made the constant fitted at 25-30 km some 40% too small for the lower
atmosphere: time-to-ground over-predicted by 45-60%, landings 10-20 km long.
So ``alpha`` is a parameter: a learned per-family prior, refined per flight
(see ``Predictor._descent_model``).

We estimate ``b`` by fitting observed ``(v_obs, rho)`` descent samples:

* **Exclude the post-burst transient** (chute deployment / tumbling): drop the
  first ~45 s / ~1 km of descent.
* **Reject outliers** (single glitch frames) via a median/MAD gate.
* **Weight recent samples** more (exponential half-life).
* **Clamp ``b``** to physically sane bounds.

When too few samples exist, fall back to the single-point shortcut
``v(rho) = v_obs(now) · (rho(now)/rho)^alpha`` - algebraically the same model
seeded from one point.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import DescentConfig
from .models import DescentSample


# Bounds on any density exponent we will believe: 0 is a fall speed that
# ignores density altogether (a balloon that only half burst does this), and
# nothing observed falls steeper than ~0.65.
ALPHA_MIN = 0.0
ALPHA_MAX = 0.7


@dataclass(slots=True)
class DescentModel:
    b: float                 # ballistic constant: fall speed at rho = 1 kg/m^3
    residual_mps: float      # RMS fit residual, m/s (0.0 for shortcut)
    n_points: int            # samples used (1 for shortcut, 0 for a pure prior)
    clamped: bool = False    # whether b hit a clamp bound
    alpha: float = 0.5       # density exponent: v = b * rho^-alpha
    # 1-sigma uncertainty of ``alpha`` (0 = treated as exact). The ensemble
    # samples it - from high altitude it, not ``b``, is what spreads the ETA.
    alpha_sigma: float = 0.0
    # Density at which the model is pinned to an *observed* fall speed. The
    # exponent is uncertain but the current speed is measured, so a perturbed
    # exponent must pivot about this density, not about rho = 1. None for a
    # prior-only model (nothing observed; ``b`` itself is the anchor).
    rho_anchor: float | None = None
    # This flight's own exponent - the slope of ln v on ln rho over the samples
    # so far - and the ln-density span it was measured over (None/0 while the
    # span is too short to mean anything).
    slope: float | None = None
    slope_span: float = 0.0
    # Relative (ln) spread of ``b`` that is NOT fit noise: how much of the
    # estimate still rests on the family prior, times the family's own
    # chute-to-chute scatter. Dominant right after burst, gone once the fit has
    # its own points. None = unknown (the ensemble's configured floors apply).
    b_sigma_rel: float | None = None

    def v_t(self, rho: float) -> float:
        """Terminal descent speed at density ``rho`` (m/s, positive down)."""
        if rho <= 0.0:
            return 0.0
        return self.b * rho ** -self.alpha


def shortcut_descent(v_obs: float, rho_now: float, cfg: DescentConfig,
                     alpha: float | None = None) -> DescentModel:
    """Single-point model seeded from the current observed descent."""
    alpha = cfg.density_exponent if alpha is None else alpha
    b = v_obs * rho_now ** alpha
    clamped = not (cfg.b_min <= b <= cfg.b_max)
    b = min(max(b, cfg.b_min), cfg.b_max)
    return DescentModel(b=b, residual_mps=0.0, n_points=1, clamped=clamped,
                        alpha=alpha, rho_anchor=rho_now)


def fit_descent(
    samples: list[DescentSample],
    cfg: DescentConfig,
    burst_t: float | None = None,
    burst_alt: float | None = None,
    alpha: float | None = None,
) -> DescentModel | None:
    """Robust, recency-weighted fit of ``b`` at density exponent ``alpha``
    (default ``cfg.density_exponent``).

    ``burst_t``/``burst_alt`` anchor the transient exclusion on the *actual*
    burst when known. Without them the anchor falls back to the oldest sample
    present - fine live, but after a daemon restart mid-descent (persisted
    samples reloaded, or none at all) the fallback would re-discard another
    ~45 s / ~1 km of perfectly good post-restart data as "transient".

    Returns None if, after excluding the transient, there are too few usable
    samples - the caller should fall back to :func:`shortcut_descent`.
    """
    if not samples:
        return None
    alpha = cfg.density_exponent if alpha is None else alpha
    kept = _exclude_transient(samples, cfg, burst_t=burst_t, burst_alt=burst_alt)
    if len(kept) < cfg.min_fit_points:
        return None

    rho = np.array([s.rho for s in kept], dtype=float)
    v = np.array([s.v_obs for s in kept], dtype=float)
    t = np.array([s.t for s in kept], dtype=float)
    valid = (rho > 0) & (v > 0)
    rho, v, t = rho[valid], v[valid], t[valid]
    if len(rho) < cfg.min_fit_points:
        return None

    b_i = v * rho ** alpha            # per-point ballistic constant

    # Regime change: the descent sometimes changes character
    # mid-fall - balloon remnants detach, or the chute finally inflates around
    # 5-10 km where the air thickens. When the recent per-point constants step
    # away from the older ones, reset: keep only post-change samples, so the
    # fit converges on the new chute instead of averaging two regimes. This
    # runs BEFORE outlier rejection: while the new regime is still the minority
    # of samples, the MAD gate would reject exactly those fresh points.
    start = _regime_change_start(b_i, cfg)
    if start > 0:
        b_i, t, rho, v = b_i[start:], t[start:], rho[start:], v[start:]

    # MAD outlier rejection (glitch frames).
    med = np.median(b_i)
    mad = np.median(np.abs(b_i - med)) or 1e-9
    inliers = np.abs(b_i - med) <= 3.5 * 1.4826 * mad
    b_i, t, rho, v = b_i[inliers], t[inliers], rho[inliers], v[inliers]
    if len(b_i) < cfg.min_fit_points:
        return None

    # Recency weighting (exponential half-life on age relative to newest sample).
    age = t.max() - t
    w = 0.5 ** (age / max(cfg.recency_halflife_s, 1e-6))
    b = float(np.sum(w * b_i) / np.sum(w))

    clamped = not (cfg.b_min <= b <= cfg.b_max)
    b = min(max(b, cfg.b_min), cfg.b_max)

    # Residual of the (clamped) model against the kept samples.
    pred_v = b * rho ** -alpha
    resid = float(np.sqrt(np.average((v - pred_v) ** 2, weights=w)))
    slope, span = _log_slope(rho, v)
    # Where the fit is pinned: the (recency-weighted, log-mean) density of the
    # samples that made b - not the newest sample's. b is an average over the
    # last couple of minutes, and re-expressing it at another exponent must
    # pivot about where that average sits or the model drifts off the data.
    rho_anchor = float(np.exp(np.sum(w * np.log(rho)) / np.sum(w)))
    return DescentModel(b=b, residual_mps=resid, n_points=int(len(b_i)),
                        clamped=clamped, alpha=alpha, rho_anchor=rho_anchor,
                        slope=slope, slope_span=span)


# The flight's own exponent needs a real spread of densities under it: over a
# short span the slope of ln v on ln rho is all chute-oscillation noise.
_SLOPE_MIN_SPAN = 0.7        # ln-density (a factor of 2 in rho, ~5 km of fall)
_SLOPE_MIN_POINTS = 40


def _log_slope(rho: np.ndarray, v: np.ndarray) -> tuple[float | None, float]:
    """``(exponent, ln-density span)`` of the samples: minus the least-squares
    slope of ln v on ln rho. ``(None, span)`` when too few points or too short
    a span to mean anything."""
    if len(rho) < _SLOPE_MIN_POINTS:
        return None, 0.0
    x = np.log(rho)
    span = float(x.max() - x.min())
    if span < _SLOPE_MIN_SPAN:
        return None, span
    xm = x - x.mean()
    sxx = float(np.sum(xm * xm))
    if sxx <= 0.0:
        return None, span
    y = np.log(v)
    slope = -float(np.sum(xm * (y - y.mean())) / sxx)
    return slope, span


# A finished flight's exponent feeds the per-family prior only when it was
# watched through most of the column - a short piece of the fall says little
# about the whole.
_EXPONENT_MIN_SPAN = 1.5     # ln-density (a factor of ~4.5 in rho)
_EXPONENT_MIN_POINTS = 60


def descent_exponent(
    samples: list[DescentSample],
    cfg: DescentConfig,
    burst_t: float | None = None,
    burst_alt: float | None = None,
) -> float | None:
    """The density exponent a *finished* descent actually followed (clamped to
    the believable range), for the per-family climatology. None when the
    flight was not observed over enough of the column to say."""
    if not samples:
        return None
    kept = _exclude_transient(samples, cfg, burst_t=burst_t, burst_alt=burst_alt)
    if len(kept) < _EXPONENT_MIN_POINTS:
        return None
    rho = np.array([s.rho for s in kept], dtype=float)
    v = np.array([s.v_obs for s in kept], dtype=float)
    valid = (rho > 0) & (v > 0)
    rho, v = rho[valid], v[valid]
    if len(rho) < _EXPONENT_MIN_POINTS:
        return None
    x = np.log(rho)
    if float(x.max() - x.min()) < _EXPONENT_MIN_SPAN:
        return None
    slope, _ = _log_slope(rho, v)
    if slope is None:
        return None
    return min(max(slope, ALPHA_MIN), ALPHA_MAX)


def _regime_change_start(b_i: np.ndarray, cfg: DescentConfig) -> int:
    """Index of the first sample of the *current* regime, or 0 when the
    series is consistent. Recent window vs the rest, then walk back from the
    end to find where the new regime began."""
    k = max(cfg.min_fit_points, cfg.regime_recent_points)
    if cfg.regime_change_rel <= 0 or len(b_i) < 2 * k:
        return 0
    recent = float(np.median(b_i[-k:]))
    older = float(np.median(b_i[:-k]))
    if older <= 0 or abs(recent - older) / older <= cfg.regime_change_rel:
        return 0
    tol = cfg.regime_change_rel / 2.0
    start = len(b_i) - 1
    while start > 0 and abs(float(b_i[start - 1]) - recent) / recent <= tol:
        start -= 1
    # never reset to fewer points than the detection window itself
    return min(start, len(b_i) - k)


def _exclude_transient(
    samples: list[DescentSample],
    cfg: DescentConfig,
    burst_t: float | None = None,
    burst_alt: float | None = None,
) -> list[DescentSample]:
    """Drop the post-burst transient: first ``transient_seconds`` and first
    ``transient_drop_m`` of descent, measured from the burst
    anchors when given, else from the samples themselves."""
    t0 = burst_t if burst_t is not None else min(s.t for s in samples)
    alt_top = burst_alt if burst_alt is not None else max(s.alt for s in samples)
    return [
        s for s in samples
        if (s.t - t0) >= cfg.transient_seconds and (alt_top - s.alt) >= cfg.transient_drop_m
    ]
