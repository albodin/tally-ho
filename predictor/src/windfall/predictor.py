"""The production predictor.

`Predictor.predict` is the single function that turns a flight's current state +
measured profile + descent samples into a landing :class:`Prediction`. The
replay harness drives *this exact function* - there is no offline /
online fork - so tuning numbers transfer directly to production.

Wind source selection:
* measured ascent profile when present → ``source = measured``;
* otherwise GFS, if a GFS wind source is wired → ``source = gfs``;
* GFS also fills above/below the measured range and wide interior gaps as an
  edge policy;
* when the GFS source can serve a full 4-D field, the integrator samples it at
  its *current position and time* each step, shifted by what the ascent
  measured the model to be off by (``profile.correction_mode = "bias"``; the
  older ``"blend"`` replaces model with measured wind near the ascent column).

Fall speed is ``b · rho^-alpha`` (see :mod:`windfall.descent`): ``b`` fitted to
the descent so far, ``alpha`` from the family's learned prior, the family's
usual ``b`` and the flight's own slope (``Predictor._descent_model``).

When the Monte Carlo ensemble is enabled, the landing
point is the ensemble mean and the uncertainty radius is the empirical member
spread; the heuristic linear radius remains as the fallback. Ensembles refresh
at most every ``ensemble.min_interval_seconds`` of sonde time per flight - in
between, the cached mean-offset/radius rides on the per-frame deterministic
prediction, keeping the hot path cheap.
"""

from __future__ import annotations

import inspect
import logging
import math
import random
import threading
import zlib
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

from .climatology import Climatology
from .climb import rate_between
from .config import Config
from .descent import (ALPHA_MAX, ALPHA_MIN, DescentModel, fit_descent,
                      shortcut_descent)
from .ensemble import _mean_point, _quantile, ensemble_descent, ensemble_preburst
from .ensemble_vec import ensemble_descent_vec, ensemble_preburst_vec, preburst_landings_vec
from .geo import haversine_km, normalize_lon
from .integrator import (WindFn, ascent_reaches_burst, integrate_ascent,
                         integrate_descent)
from .models import PRED_PREBURST, FlightState, Prediction, PredictionSource
from .profile import (FlightProfile, ascent_residuals, bias_corrected_wind_fn,
                      blended_wind_fn, wind_residual_stats)
from .tracker import Flight
from .uncertainty import uncertainty_radius_km

log = logging.getLogger(__name__)

GroundFn = Callable[[float, float], float]

# Per-flight slope witness (see Predictor._refine_exponent): measurement noise
# of the slope per unit of ln-density span, and the range a slope is believed
# over before it is combined with the prior.
_SLOPE_NOISE = 0.15
_SLOPE_LO, _SLOPE_HI = -0.2, 0.9


class _ModelClock:
    """Model wind at an absolute time - ``(lat, lon, alt, epoch) -> (u, v)`` -
    through the forecast pair bracketing *that* time. A prediction's own field
    is one pair anchored at the prediction time and clamps outside it, so
    asking it about a layer the sonde crossed an hour or two ago answers with
    the wrong hour's winds; this fetches the right pair, one per hour touched."""

    def __init__(self, source: "GFSWindSource"):
        self._source = source
        self._fields: dict[int, WindFn | None] = {}

    def __call__(self, lat: float, lon: float, alt: float, epoch: float):
        hour = int(epoch // 3600)
        if hour not in self._fields:
            self._fields[hour] = self._source.wind_field(
                lat, lon, datetime.fromtimestamp(hour * 3600, timezone.utc))
        field = self._fields[hour]
        return None if field is None else field(lat, lon, alt, epoch - hour * 3600.0)


def _subtype_arg(climatology, flight) -> tuple:
    """``(subtype,)`` for a climatology whose ``burst_alt`` takes one, ``()``
    for a duck-typed older one."""
    try:
        params = inspect.signature(climatology.burst_alt).parameters
    except (TypeError, ValueError):
        return ()
    return (getattr(flight, "subtype", None),) if "subtype" in params else ()


# A balloon climbing this far off its site's usual pace is a different kind of
# flight (underfilled, leaking, iced): the profile's shape still helps, but
# don't let one stretch of climb scale it beyond reason.
_CLIMB_RATIO_LO, _CLIMB_RATIO_HI = 0.6, 1.6


def climb_shape(prof, ascent_rate: float, *, alt: float | None = None,
                marks=None, window_m: float = 5000.0,
                power: float = 0.5) -> tuple[list, list]:
    """A :class:`~windfall.climb.ClimbProfile` as the ``rate_shape`` multiplier
    table on a nominal ``ascent_rate``.

    The profile says how the rate changes with altitude; the flight says how
    fast *this* balloon is (its fill). The flight's pace over the last
    ``window_m`` of climb (from its ``marks``; ``ascent_rate`` itself when it
    hasn't climbed a kilometre of them yet), relative to the profile over the
    same stretch, scales the whole profile - by that ratio to ``power``,
    because a short stretch of climb is as much thermals and turbulence as
    fill. With no altitude (a launch that hasn't happened) the profile is
    flown as learned."""
    ratio = 1.0
    if alt is not None and power > 0.0:
        lo = alt - max(window_m, 0.0)
        seen = rate_between(marks, lo, alt) if marks else None
        if seen is not None:
            inside = [m[0] for m in marks if lo <= m[0] <= alt]
            typical = prof.mean_rate(inside[0], inside[-1])
        else:
            seen, typical = ascent_rate, prof.rate(alt)
        if typical > 0.0 and seen > 0.0:
            ratio = min(max(seen / typical, _CLIMB_RATIO_LO), _CLIMB_RATIO_HI) ** power
    return list(prof.alts), [r * ratio / ascent_rate for r in prof.rates]


def _maybe(obj, name: str, *args):
    """Call an optional method (older/duck-typed climatologies lack the newer
    accessors); None when absent."""
    fn = getattr(obj, name, None)
    return fn(*args) if fn is not None else None


class GFSWindSource:
    """Interface for a GFS wind source (implemented in :mod:`windfall.gfs`)."""

    def profile_at(self, lat: float, lon: float, when: datetime) -> Optional[FlightProfile]:
        raise NotImplementedError

    def wind_filler(self, lat: float, lon: float, when: datetime):
        """Return an ``(alt) -> (u, v) | None`` callable for edge-fill, or None."""
        return None

    def wind_field(self, lat: float, lon: float, when: datetime) -> WindFn | None:
        """Return a 4-D wind field ``(lat_deg, lon_deg, alt_m, sim_seconds) ->
        (u, v)`` anchored at ``when`` (sim time 0), or None when unavailable."""
        return None


class Predictor:
    def __init__(
        self,
        cfg: Config,
        ground_fn: GroundFn | None = None,
        gfs_source: GFSWindSource | None = None,
        climatology: Climatology | None = None,
    ):
        self.cfg = cfg
        self.ground_fn = ground_fn or (lambda lat, lon: 0.0)
        self.gfs_source = gfs_source
        self.climatology = climatology
        # (serial, kind) -> (sonde_t, dlat, dlon, radius_km) of the last ensemble.
        # Locked: the host app runs predictions on a pool of worker threads
        # (one flight per thread at a time, but different flights concurrently),
        # and the eviction loop is not safe under concurrent mutation.
        self._ens_cache: dict[tuple[str, str], tuple[float, float, float, float]] = {}
        self._ens_lock = threading.Lock()
        # (serial, launch_day) -> per-bin measured-minus-model cache (see
        # profile.ascent_residuals). One dict per flight; a flight's predictions
        # are serialized by the host, so only the outer map needs the lock.
        self._resid_cache: dict[tuple, dict] = {}
        self._resid_lock = threading.Lock()

    def predict_for_flight(self, flight: Flight, now: datetime | None = None) -> Prediction | None:
        """State-dispatching entry point: a descent prediction once burst has
        been detected, otherwise the informational pre-burst estimate while the
        sonde is still going up. This is what the live app calls so *every* sonde
        aloft gets a current landing prediction + path."""
        if flight.state == FlightState.DESCENT:
            return self.predict(flight, now=now)
        if flight.state in (FlightState.ASCENT, FlightState.FLOAT):
            if not self.cfg.predict.preburst_enabled:
                return None
            return self.predict_preburst(flight, now=now)
        return None

    def predict(
        self, flight: Flight, now: datetime | None = None, capture_path: bool = True
    ) -> Prediction | None:
        """Predict the landing for ``flight`` from its current state, or None if
        there is not enough information this cycle."""
        if flight.last_lat is None or flight.last_lon is None or flight.last_alt is None:
            return None
        when = flight.last_seen or now

        descent = self._descent_model(flight)
        if descent is None:
            return None

        profile, source = self._wind_profile(flight, when)
        if profile is None:
            return None
        wind_fn, raw_field = self._wind_fn(flight, profile, source, when)
        stats = self._residual_stats(flight, profile, source, raw_field)

        landing = integrate_descent(
            lat=flight.last_lat,
            lon=flight.last_lon,
            alt=flight.last_alt,
            t0=when,
            profile=profile,
            descent=descent,
            ground_fn=self.ground_fn,
            cfg=self.cfg.integrator,
            capture_path=capture_path,
            path_max_points=self.cfg.predict.path_max_points,
            wind_fn=wind_fn,
        )
        if not landing.ok:
            log.debug("integrator failed for %s: %s", flight.serial, landing.reason)
            return None

        land_lat, land_lon = landing.lat, landing.lon
        radius: float | None = None
        if self._ensemble_on(self.cfg.ensemble.n_members):
            ens_fn = (ensemble_descent_vec if self.cfg.ensemble.vectorized
                      else ensemble_descent)
            off = self._ensemble_offset(
                "descent", flight, landing.lat, landing.lon,
                lambda rng: ens_fn(
                    lat=flight.last_lat, lon=flight.last_lon, alt=flight.last_alt,
                    t0=when, profile=profile, descent=descent,
                    ground_fn=self.ground_fn, cfg=self.cfg,
                    wind_fn=wind_fn, rng=rng,
                    measured_range=(profile.alt_range()
                                    if source == PredictionSource.MEASURED else None),
                    stats=stats, center=self._center(landing),
                ),
            )
            if off is not None:
                dlat, dlon, r = off
                land_lat += dlat
                land_lon = normalize_lon(land_lon + dlon)
                radius = round(max(self.cfg.uncertainty.base_km,
                                   r * self.cfg.uncertainty.radius_scale), 2)
        if radius is None:
            # GFS-sourced winds are not "measured from this flight" - they fall
            # in the extrapolated bucket of the uncertainty model.
            measured_fraction = (
                0.0 if source == PredictionSource.GFS else landing.measured_fraction)
            radius = uncertainty_radius_km(
                sim_seconds=landing.sim_seconds,
                measured_fraction=measured_fraction,
                fit_residual_mps=descent.residual_mps,
                cfg=self.cfg.uncertainty,
            )
        path = landing.path
        if path and (land_lat != landing.lat or land_lon != landing.lon):
            path[-1] = (land_lat, land_lon, path[-1][2])
        return Prediction(
            serial=flight.serial,
            launch_day=flight.launch_day,
            predicted_at=now or when,
            land_lat=land_lat,
            land_lon=land_lon,
            land_eta=landing.eta,
            source=source,
            uncertainty_radius_km=radius,
            alt_at_pred=flight.last_alt,
            path=path,
        )

    def predict_preburst(self, flight: Flight, now: datetime | None = None) -> Prediction | None:
        """Pre-burst landing estimate: estimate the burst altitude
        (site climatology beats the type table), integrate the ascent up to burst
        advected by GFS (or measured) winds, then descend on a learned-or-default
        chute. Informational only - alerts stay gated on DESCENT."""
        if flight.state not in (FlightState.ASCENT, FlightState.FLOAT):
            return None
        if flight.last_lat is None or flight.last_lon is None or flight.last_alt is None:
            return None
        when = flight.last_seen or now
        if when is None:
            return None

        from .gfs import estimate_burst_alt  # local import avoids a cycle

        profile, source = self._wind_profile(flight, when)
        # Pre-burst can also use the measured ascent column (clamped above range).
        if profile is None or profile.is_empty():
            if not self.cfg.predict.use_measured_winds or flight.profile.is_empty():
                return None
            profile, source = flight.profile, PredictionSource.MEASURED
        wind_fn, raw_field = self._wind_fn(flight, profile, source, when)
        stats = self._residual_stats(flight, profile, source, raw_field)

        site_burst = None
        if self.climatology is not None:
            site_burst = self.climatology.burst_alt(
                flight.launch_lat if flight.launch_lat is not None else flight.last_lat,
                flight.launch_lon if flight.launch_lon is not None else flight.last_lon,
                flight.type, *_subtype_arg(self.climatology, flight),
            )
        who = self._chute_of(flight)
        descent = self._prior_descent(*who)
        default_b = descent.b
        b_rel = self._prior_b_spread(*who)

        burst_alt = estimate_burst_alt(
            current_alt=flight.last_alt,
            ascent_rate=flight.last_vrate,
            burst_timer=getattr(flight.prev_frame, "burst_timer", None),
            sonde_type=flight.type,
            site_burst_alt=site_burst,
            cfg=self.cfg,
        )
        if not self._preburst_winds_known(profile, source, wind_fn, burst_alt):
            return None
        ascent_rate = (
            flight.robust_ascent_rate()
            or (flight.last_vrate if (flight.last_vrate and flight.last_vrate > 0) else None)
            or 5.0
        )
        rate_shape = self._climb_shape(flight, ascent_rate)
        if not ascent_reaches_burst(flight.last_alt, burst_alt, ascent_rate,
                                    self.cfg.integrator):
            # Not climbing like a released balloon (pad GPS noise, a stalled
            # floater): the ascent would run out its budget mid-climb and the
            # stop point would masquerade as the burst - publish nothing.
            log.debug("%s: ascent rate %.2f m/s can't reach burst at %.0f m; "
                      "no pre-burst estimate", flight.serial, ascent_rate, burst_alt)
            return None
        ascent_path: list = []
        b_lat, b_lon, t_ascent = integrate_ascent(
            lat=flight.last_lat, lon=flight.last_lon, alt=flight.last_alt,
            burst_alt=burst_alt, ascent_rate=ascent_rate, profile=profile,
            cfg=self.cfg.integrator,
            path_out=ascent_path,
            path_max_points=max(8, self.cfg.predict.path_max_points // 2),
            wind_fn=wind_fn, rate_shape=rate_shape,
        )
        landing = integrate_descent(
            lat=b_lat, lon=b_lon, alt=burst_alt,
            t0=when + timedelta(seconds=t_ascent),
            profile=profile, descent=descent, ground_fn=self.ground_fn,
            cfg=self.cfg.integrator,
            capture_path=True,
            path_max_points=self.cfg.predict.path_max_points,
            wind_fn=wind_fn, t_offset_s=t_ascent,
        )
        if not landing.ok:
            return None

        land_lat, land_lon = landing.lat, landing.lon
        radius: float | None = None
        if self._ensemble_on(self.cfg.ensemble.n_members_preburst):
            pre_fn = (ensemble_preburst_vec if self.cfg.ensemble.vectorized
                      else ensemble_preburst)
            off = self._ensemble_offset(
                "preburst", flight, landing.lat, landing.lon,
                lambda rng: pre_fn(
                    lat=flight.last_lat, lon=flight.last_lon, alt=flight.last_alt,
                    t0=when, burst_alt=burst_alt, ascent_rate=ascent_rate,
                    default_b=default_b, profile=profile,
                    ground_fn=self.ground_fn, cfg=self.cfg,
                    wind_fn=wind_fn, rng=rng,
                    measured_range=(profile.alt_range()
                                    if source == PredictionSource.MEASURED else None),
                    stats=stats,
                    alpha=descent.alpha, alpha_sigma=descent.alpha_sigma,
                    b_sigma_rel=b_rel, center=self._center(landing),
                    rate_shape=rate_shape,
                ),
            )
            if off is not None:
                dlat, dlon, r = off
                land_lat += dlat
                land_lon = normalize_lon(land_lon + dlon)
                radius = round(max(self.cfg.uncertainty.base_km,
                                   r * self.cfg.uncertainty.radius_scale), 2)
        if radius is None:
            radius = uncertainty_radius_km(
                sim_seconds=landing.sim_seconds + t_ascent,
                measured_fraction=0.0,   # pre-burst column is essentially all modelled
                fit_residual_mps=2.0,    # no descent observed yet → inflate
                cfg=self.cfg.uncertainty,
            )
        # Full predicted track: the rising leg up to burst, then the descent.
        path = ascent_path + (landing.path or [])
        if path and (land_lat != landing.lat or land_lon != landing.lon):
            path[-1] = (land_lat, land_lon, path[-1][2])
        return Prediction(
            serial=flight.serial, launch_day=flight.launch_day,
            predicted_at=now or when, land_lat=land_lat, land_lon=land_lon,
            land_eta=landing.eta, source=source, uncertainty_radius_km=radius,
            alt_at_pred=flight.last_alt,
            burst_lat=b_lat, burst_lon=b_lon, burst_alt=burst_alt,
            path=path, kind=PRED_PREBURST,
        )

    # ---- internals --------------------------------------------------------
    def _climb_shape(self, flight: Flight,
                     ascent_rate: float) -> tuple[list, list] | None:
        """The rest of this climb as ``(alts, factors)`` on ``ascent_rate``
        (see :func:`integrate_ascent`): the launch site's learned rate profile,
        scaled by how this balloon has been climbing against it. None - a
        constant rate - when disabled or nothing has been learned."""
        pc = self.cfg.predict
        clim = self.climatology
        if not pc.climb_profile or clim is None or ascent_rate <= 0.0:
            return None
        prof = _maybe(clim, "climb_profile", getattr(flight, "launch_lat", None),
                      getattr(flight, "launch_lon", None), flight.type,
                      getattr(flight, "subtype", None))
        if prof is None:
            return None
        return climb_shape(prof, ascent_rate, alt=flight.last_alt,
                           marks=getattr(flight, "climb_marks", None),
                           window_m=pc.climb_window_m, power=pc.climb_ratio_power)

    def _preburst_winds_known(
        self,
        profile: FlightProfile,
        source: PredictionSource,
        wind_fn: WindFn | None,
        burst_alt: float,
    ) -> bool:
        """Whether the wind column the flight will traverse is known well enough
        to publish a pre-burst estimate. With neither a GFS field nor edge-fill,
        winds above the measured range clamp to the topmost sample - a 30 km
        column extrapolated from one boundary-layer wind lands 100+ km wrong, so
        we publish nothing instead."""
        if source == PredictionSource.GFS:
            return True            # the whole column is model winds already
        if wind_fn is not None:
            return True            # 4-D GFS field sampled along the trajectory
        rng = profile.alt_range()
        if rng is None:
            return False
        if profile.gfs_fill is not None:
            # probe just above the measured range: does edge-fill actually have
            # data (a downloaded cycle), or is the filler wired but dry?
            if profile.gfs_fill(rng[1] + profile.bin_size_m) is not None:
                return True
        covered = (rng[1] - rng[0]) / max(burst_alt - rng[0], 1.0)
        return covered >= self.cfg.predict.preburst_min_coverage

    def _descent_prior(
        self, sonde_type: str | None, subtype: str | None = None,
        lat: float | None = None, lon: float | None = None,
    ) -> tuple[float, float, float | None, float | None, float]:
        """What is known about this chute before the flight says anything:
        ``(alpha, alpha sigma, b, ln-b sigma, corr)``. ``lat``/``lon`` are the
        *launch* position - with ``subtype`` they pick whose history counts
        (see :meth:`Climatology.chute`). The exponent falls back to the
        configured default; ``b`` and its spread are None until the receiver
        has seen enough finished flights; ``corr`` is how ln b and alpha move
        together across them (0 when unknown or disabled)."""
        dc = self.cfg.descent
        alpha, alpha_sd = dc.density_exponent, max(0.0, dc.density_exponent_sigma)
        b0 = b_sd = None
        corr = 0.0
        clim = self.climatology
        if clim is None:
            return alpha, alpha_sd, b0, b_sd, corr
        chute_fn = getattr(clim, "chute", None)
        if chute_fn is not None:
            chute = chute_fn(sonde_type, subtype, lat, lon, scope=dc.chute_scope)
            if chute is not None:
                b0, b_sd = chute.b, chute.b_sigma
                if chute.alpha is not None and alpha_sd > 0.0:
                    alpha, alpha_sd = chute.alpha, chute.alpha_sigma
                    if dc.chute_correlation:
                        corr = chute.corr
        else:           # a duck-typed climatology with only the per-type calls
            b0 = clim.descent_b(sonde_type)
            if b0 is not None:
                b_sd = _maybe(clim, "descent_b_spread", sonde_type)
            learned = _maybe(clim, "descent_exponent", sonde_type)
            if learned is not None and alpha_sd > 0.0:
                alpha, alpha_sd = learned
        return alpha, alpha_sd, b0, b_sd, corr

    @staticmethod
    def _chute_of(flight: Flight) -> tuple:
        """The arguments identifying a flight's chute history."""
        return (flight.type, getattr(flight, "subtype", None),
                getattr(flight, "launch_lat", None), getattr(flight, "launch_lon", None))

    def _prior_descent(self, sonde_type: str | None, subtype: str | None = None,
                       lat: float | None = None, lon: float | None = None) -> DescentModel:
        """The chute to assume when nothing has been measured: the learned
        ballistic constant and exponent, else the configured defaults.
        Used for the whole of a pre-burst estimate, and for the first seconds
        after burst before any descent sample exists."""
        alpha, alpha_sd, b0, b_sd, _ = self._descent_prior(sonde_type, subtype, lat, lon)
        return DescentModel(b=b0 if b0 is not None else self.cfg.descent.default_b,
                            residual_mps=0.0, n_points=0,
                            alpha=alpha, alpha_sigma=alpha_sd, b_sigma_rel=b_sd)

    def _prior_b_spread(self, sonde_type: str | None, subtype: str | None = None,
                        lat: float | None = None, lon: float | None = None) -> float:
        """Relative spread of an *assumed* chute's ballistic constant: the
        family's own flight-to-flight scatter once learned (never tighter than
        the configured ``b_sigma_rel_preburst`` - a few alike flights are not
        proof), else that default. Real families scatter 40-65%, and at the
        fixed 30% the pre-burst ring covered under half the landings."""
        floor = self.cfg.ensemble.b_sigma_rel_preburst
        _, _, _, b_sd, _ = self._descent_prior(sonde_type, subtype, lat, lon)
        return max(floor, b_sd) if b_sd is not None else floor

    def _descent_model(self, flight: Flight) -> DescentModel | None:
        who = self._chute_of(flight)
        alpha0, alpha_sd, b0, b_sd, corr = self._descent_prior(*who)
        if not flight.descent_samples:
            # Burst just called, nothing measured yet: fly the family's chute
            # from here rather than publish nothing (or, as before, a fit to
            # the one sample straddling the burst).
            return self._prior_descent(*who) if (
                flight.state == FlightState.DESCENT) else None
        model = fit_descent(flight.descent_samples, self.cfg.descent,
                            burst_t=flight.burst_t, burst_alt=flight.burst_alt,
                            alpha=alpha0)
        if model is None:
            last = flight.descent_samples[-1]
            model = shortcut_descent(last.v_obs, last.rho, self.cfg.descent,
                                     alpha=alpha0)
        model = self._shrink_b(model, b0, b_sd)
        return self._refine_exponent(model, alpha_sd, b0, b_sd, corr)

    def _shrink_b(self, model: DescentModel, mu0: float | None,
                  mu0_sd: float | None = None) -> DescentModel:
        """Shrink the fitted B toward the per-family climatology prior as
        pseudo-counts, so the just-after-burst prediction (a handful of noisy
        points) leans on the learned prior and the deep-descent fit stands on its
        own. No-op without a climatology prior for this family, or when
        ``prior_strength`` is 0.

        Whatever share of the estimate is still the prior carries the prior's
        uncertainty with it: the family's chute-to-chute spread ``mu0_sd``,
        scaled by that share, rides along as ``b_sigma_rel`` so the ring just
        after burst is as wide as the family really scatters."""
        n0 = self.cfg.descent.prior_strength
        if mu0 is None or n0 <= 0.0:
            return model
        n_eff = max(0, model.n_points)
        share = n0 / (n0 + n_eff)
        b = share * mu0 + (1.0 - share) * model.b
        b = min(max(b, self.cfg.descent.b_min), self.cfg.descent.b_max)
        return replace(model, b=b,
                       b_sigma_rel=share * mu0_sd if mu0_sd else model.b_sigma_rel)

    def _refine_exponent(
        self,
        model: DescentModel,
        alpha_sd: float,
        b0: float | None,
        b_sd: float | None,
        corr: float = 0.0,
    ) -> DescentModel:
        """Settle this flight's density exponent from everything that bears on
        it, and re-express the fit at that exponent.

        The fit pins the model to the fall speed observed *now*; what remains
        unknown is how that speed scales down the rest of the column. Two
        witnesses, combined by precision:

        * the family's chutes: ``alpha0 ± alpha_sd``, a typical ballistic
          constant ``b0`` (ln-spread ``b_sd``) and the correlation ``corr``
          between the two. The speed seen now ties this flight's ``ln b`` and
          ``alpha`` to one line (``ln v = ln b - alpha ln rho``); conditioning
          the family's joint spread on that line gives the exponent. A strong
          witness aloft (the lever arm is ln rho), silent near the ground
          where ``b`` is being measured directly. With ``corr = 0`` this is
          two independent priors; a family whose fast chutes also scale less
          with density (``corr < 0``) instead lets a fast flight stay fast;
        * the flight's own slope so far, trusted loosely
          (``exponent_slope_sigma``): the past only weakly predicts the rest.

        The posterior spread rides along as ``alpha_sigma`` for the ensemble.
        A zero ``alpha_sd`` pins the exponent - the old fixed-exponent model.
        """
        if alpha_sd <= 0.0 or model.rho_anchor is None or model.rho_anchor <= 0.0:
            return model
        alpha0 = model.alpha
        lever = math.log(model.rho_anchor)       # < 0 aloft, ~0 near rho = 1
        mean, var = alpha0, alpha_sd ** 2
        if b0 is not None and b_sd and abs(lever) > 0.05 and model.b > 0.0:
            cov = corr * b_sd * alpha_sd
            # variance of the family's ln-speed at this density, and how the
            # exponent co-varies with it
            s = b_sd ** 2 - 2.0 * lever * cov + (lever * alpha_sd) ** 2
            g = cov - lever * alpha_sd ** 2
            if s > 0.0:
                mean = alpha0 + g * math.log(model.b / b0) / s
                var = max(1e-6, var - g * g / s)
        num, den = mean / var, 1.0 / var
        slope_sd = self.cfg.descent.exponent_slope_sigma
        if model.slope is not None and slope_sd > 0.0 and model.slope_span > 0.0:
            # the slope's own noise shrinks with the density span under it
            w = 1.0 / (slope_sd ** 2 + (_SLOPE_NOISE / model.slope_span) ** 2)
            num += w * min(max(model.slope, _SLOPE_LO), _SLOPE_HI)
            den += w
        alpha = min(max(num / den, ALPHA_MIN), ALPHA_MAX)
        b = model.b * model.rho_anchor ** (alpha - alpha0)
        dc = self.cfg.descent
        clamped = model.clamped or not (dc.b_min <= b <= dc.b_max)
        b = min(max(b, dc.b_min), dc.b_max)
        return replace(model, b=b, alpha=alpha, alpha_sigma=den ** -0.5,
                       clamped=clamped)

    def _wind_profile(
        self, flight: Flight, when: datetime | None
    ) -> tuple[FlightProfile | None, PredictionSource]:
        if self.cfg.predict.use_measured_winds and not flight.profile.is_empty():
            # Measured profile; wire GFS edge-fill above/below sampled range.
            if self.gfs_source is not None and when is not None:
                flight.profile.gfs_fill = self.gfs_source.wind_filler(
                    flight.last_lat, flight.last_lon, when
                )
            return flight.profile, PredictionSource.MEASURED
        if self.gfs_source is not None and when is not None:
            gfs_profile = self.gfs_source.profile_at(flight.last_lat, flight.last_lon, when)
            if gfs_profile is not None and not gfs_profile.is_empty():
                return gfs_profile, PredictionSource.GFS
        return None, PredictionSource.MEASURED

    def _wind_fn(
        self,
        flight: Flight,
        profile: FlightProfile,
        source: PredictionSource,
        when: datetime | None,
    ) -> tuple[WindFn | None, WindFn | None]:
        """The integrator's 4-D wind callable *and* the raw (unblended) model
        field it was built from. The raw field is what :meth:`_residual_stats`
        measures the ascent residual against; it is None when no model
        source is wired."""
        if self.gfs_source is None or when is None:
            return None, None
        field = self.gfs_source.wind_field(flight.last_lat, flight.last_lon, when)
        if field is None:
            return None, None
        if source == PredictionSource.GFS:
            return field, field
        if not self.cfg.profile.gfs_blend_enabled:
            return None, field
        if self.cfg.profile.correction_mode == "bias":
            return bias_corrected_wind_fn(
                profile, field, self.cfg.profile, t0_epoch=flight.last_t,
                ground_fn=self.ground_fn,
                residuals=self._ascent_residuals(flight, profile, field)), field
        return blended_wind_fn(profile, field, self.cfg.profile,
                               t0_epoch=flight.last_t, ground_fn=self.ground_fn), field

    def _ascent_residuals(self, flight: Flight, profile: FlightProfile,
                          field: WindFn) -> dict[int, tuple[float, float]]:
        """This flight's measured-minus-model wind per sampled bin, each
        sampled from the model at the bin's own place and time. Cached per
        flight: only bins that gained samples since the last prediction are
        looked up again."""
        key = (flight.serial, flight.launch_day)
        with self._resid_lock:
            cache = self._resid_cache.get(key)
            if cache is None:
                while len(self._resid_cache) >= 256:
                    self._resid_cache.pop(next(iter(self._resid_cache)))
                cache = self._resid_cache[key] = {}
        model_at = _ModelClock(self.gfs_source) if self.gfs_source is not None else None
        return ascent_residuals(profile, field, t0_epoch=flight.last_t,
                                model_at=model_at, cache=cache)

    def _residual_stats(
        self,
        flight: Flight,
        profile: FlightProfile,
        source: PredictionSource,
        raw_field: WindFn | None,
    ):
        """Measure this flight's ascent measured-minus-model wind residual,
        used to size the ensemble spread. Only meaningful for the measured path
        with a model field to compare against; None otherwise (the ensemble then
        keeps the global sigma constants)."""
        ec = self.cfg.ensemble
        if (not ec.wind_stats_enabled or raw_field is None
                or source != PredictionSource.MEASURED or profile.is_empty()):
            return None
        return wind_residual_stats(
            profile, raw_field, t0_epoch=flight.last_t,
            min_bins=ec.wind_stats_min_bins,
            residuals=self._ascent_residuals(flight, profile, raw_field))

    def _center(self, landing) -> tuple[float, float] | None:
        """Where the ensemble's ring is centred: on the deterministic track's
        landing (the published point) unless configured to publish the member
        mean, which centres on itself."""
        if self.cfg.ensemble.point_estimate == "mean":
            return None
        return (landing.lat, landing.lon)

    def _ensemble_on(self, n_members: int) -> bool:
        return self.cfg.ensemble.enabled and n_members >= 2

    def _seed(self, flight: Flight) -> int:
        if self.cfg.ensemble.seed is not None:
            return self.cfg.ensemble.seed
        # stable per flight → successive predictions move smoothly, not jitter
        return zlib.crc32(flight.serial.encode())

    def _ensemble_offset(
        self,
        kind: str,
        flight: Flight,
        det_lat: float,
        det_lon: float,
        run,
    ) -> tuple[float, float, float] | None:
        """Run (or reuse) the ensemble and express it as an offset from the
        deterministic landing + a radius. The offset/radius is cached per flight
        and refreshed at most every ``ensemble.min_interval_seconds`` of sonde
        time, so per-frame predictions stay cheap between refreshes."""
        key = (flight.serial, kind)
        t_now = flight.last_t if flight.last_t is not None else 0.0
        with self._ens_lock:
            cached = self._ens_cache.get(key)
        if cached is not None and abs(t_now - cached[0]) < self.cfg.ensemble.min_interval_seconds:
            return cached[1], cached[2], cached[3]
        ens = run(random.Random(self._seed(flight)))
        if ens is None:
            # keep riding a stale offset rather than snapping back to nothing
            return (cached[1], cached[2], cached[3]) if cached else None
        dlat = ens.lat - det_lat
        dlon = (ens.lon - det_lon + 180.0) % 360.0 - 180.0
        with self._ens_lock:
            # evict oldest entries rather than clear(): a full clear would force
            # a synchronized ensemble recompute across every active flight at once
            while len(self._ens_cache) > 512:
                self._ens_cache.pop(next(iter(self._ens_cache)))
            self._ens_cache[key] = (t_now, dlat, dlon, ens.radius_km)
        return dlat, dlon, ens.radius_km


@dataclass(slots=True)
class LaunchPrediction:
    """Full-flight prediction of a *hypothetical* ground launch (the future
    outlook), including the raw ensemble member landings so callers can score
    "fraction of members inside a circle" against arbitrary points - the
    mean + radius alone can't answer that."""

    launch_lat: float
    launch_lon: float
    launch_time: datetime
    land_lat: float                       # ensemble mean when enough members landed
    land_lon: float
    land_eta: datetime
    radius_km: float                      # quantile member spread (radius_scale applied)
    n_members: int                        # members that landed
    n_requested: int                      # probability denominator
    burst_lat: float
    burst_lon: float
    burst_alt: float
    path: list                            # [(lat, lon, alt), ...] ascent + descent
    members: list                         # [(lat, lon), ...] raw member landings


def predict_launch(
    *,
    lat: float,
    lon: float,
    alt: float,
    launch_time: datetime,
    cfg: Config,
    ground_fn: GroundFn,
    wind_fn: WindFn | None,
    profile: FlightProfile,
    ascent_rate: float = 5.0,
    burst_alt: float = 30_000.0,
    descent_b: float | None = None,
    n_members: int | None = None,
    seed: int | None = None,
    descent_alpha: float | None = None,
    descent_alpha_sigma: float | None = None,
    descent_b_sigma_rel: float | None = None,
    climb_profile=None,
) -> LaunchPrediction | None:
    """Fly a hypothetical launch from ground at ``launch_time``:
    :func:`predict_preburst`'s ascent + burst + descent, minus the live-flight
    state. ``wind_fn`` must be a 4-D field anchored at ``launch_time`` (sim
    time 0), e.g. ``HerbieGFSSource.outlook_field``; ``profile`` supplies the
    density column (and winds where the field is unavailable). Returns None
    when neither the deterministic flight nor enough ensemble members produce
    a landing. ``climb_profile`` (a :class:`~windfall.climb.ClimbProfile`,
    the site's learned climb) replaces the constant ``ascent_rate``."""
    if profile is None or profile.is_empty():
        return None
    if burst_alt <= alt + 500.0:
        return None
    rate_shape = None
    if climb_profile is not None and cfg.predict.climb_profile:
        # the site's own typical pace, not the registry's single figure
        ascent_rate = climb_profile.mean_rate(alt, burst_alt)
        rate_shape = climb_shape(climb_profile, ascent_rate)
    b = descent_b if descent_b is not None else cfg.descent.default_b
    alpha = descent_alpha if descent_alpha is not None else cfg.descent.density_exponent
    alpha_sd = (descent_alpha_sigma if descent_alpha_sigma is not None
                else max(0.0, cfg.descent.density_exponent_sigma))
    ascent_path: list = []
    b_lat, b_lon, t_ascent = integrate_ascent(
        lat=lat, lon=lon, alt=alt, burst_alt=burst_alt,
        ascent_rate=ascent_rate, profile=profile, cfg=cfg.integrator,
        path_out=ascent_path,
        path_max_points=max(8, cfg.predict.path_max_points // 2),
        wind_fn=wind_fn, rate_shape=rate_shape,
    )
    descent = DescentModel(b=b, residual_mps=0.0, n_points=0, alpha=alpha,
                           alpha_sigma=alpha_sd)
    landing = integrate_descent(
        lat=b_lat, lon=b_lon, alt=burst_alt,
        t0=launch_time + timedelta(seconds=t_ascent),
        profile=profile, descent=descent, ground_fn=ground_fn,
        cfg=cfg.integrator, capture_path=True,
        path_max_points=cfg.predict.path_max_points,
        wind_fn=wind_fn, t_offset_s=t_ascent,
    )

    n = n_members if n_members is not None else cfg.ensemble.n_members_preburst
    members: list[tuple[float, float]] = []
    etas: list[datetime] = []
    n_req = 0
    if cfg.ensemble.enabled and n >= 2:
        landings, n_req = preburst_landings_vec(
            lat=lat, lon=lon, alt=alt, t0=launch_time, burst_alt=burst_alt,
            ascent_rate=ascent_rate, default_b=b, profile=profile,
            ground_fn=ground_fn, cfg=cfg, wind_fn=wind_fn,
            rng=random.Random(seed), n=n,
            alpha=alpha, alpha_sigma=alpha_sd,
            b_sigma_rel=descent_b_sigma_rel, rate_shape=rate_shape,
        )
        members = [(la, lo) for la, lo, _ in landings]
        etas = sorted(eta for _, _, eta in landings)

    enough = n_req > 0 and len(members) >= max(3, n_req // 4)
    if enough:
        if landing.ok and cfg.ensemble.point_estimate != "mean":
            land_lat, land_lon = landing.lat, landing.lon
        else:
            land_lat, land_lon = _mean_point(members)
        dists = sorted(haversine_km(land_lat, land_lon, la, lo) for la, lo in members)
        radius = round(max(cfg.uncertainty.base_km,
                           _quantile(dists, cfg.ensemble.quantile)
                           * cfg.uncertainty.radius_scale), 2)
        eta = landing.eta if landing.ok else etas[len(etas) // 2]
    elif landing.ok:
        land_lat, land_lon = landing.lat, landing.lon
        radius = uncertainty_radius_km(
            sim_seconds=landing.sim_seconds + t_ascent,
            measured_fraction=0.0,   # the whole column is model winds
            fit_residual_mps=2.0,    # no descent observed → inflate
            cfg=cfg.uncertainty,
        )
        eta = landing.eta
    else:
        return None

    path = ascent_path + (landing.path or []) if landing.ok else ascent_path
    if landing.ok and path and (land_lat != path[-1][0] or land_lon != path[-1][1]):
        path[-1] = (land_lat, land_lon, path[-1][2])
    return LaunchPrediction(
        launch_lat=lat, launch_lon=lon, launch_time=launch_time,
        land_lat=land_lat, land_lon=land_lon, land_eta=eta,
        radius_km=radius, n_members=len(members), n_requested=n_req,
        burst_lat=b_lat, burst_lon=b_lon, burst_alt=burst_alt,
        path=path, members=members,
    )
