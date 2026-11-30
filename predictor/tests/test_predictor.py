"""End-to-end predictor + replay accuracy tests.

The synthetic flight is generated with the same physics the predictor assumes,
so replaying it through the production predictor must recover the true landing
to within integrator discretisation - this is the core accuracy validation."""

import math

import pytest

from windfall.config import Config
from windfall.geo import haversine_km
from windfall.replay import aggregate, replay_messages
from windfall.uncertainty import uncertainty_radius_km
from windfall.config import UncertaintyConfig
from tests.conftest import simulate_flight


@pytest.fixture(scope="module")
def replayed():
    """One full replay shared by the read-only accuracy assertions below -
    replaying ~2000 descent frames through the ensemble predictor is the
    expensive part, and these tests only inspect its records."""
    f = simulate_flight()
    return f, replay_messages(f.frames)


def test_replay_recovers_landing(replayed):
    flight, res = replayed
    assert res.n_predictions > 20
    # final prediction (near ground) is highly accurate
    assert res.final_error_km < 1.0
    # predicted landing close to true landing
    err = haversine_km(res.truth_lat, res.truth_lon, flight.land_lat, flight.land_lon)
    assert err < 1.0


def test_replay_handles_stringified_wire(flight_stringified):
    res = replay_messages(flight_stringified.frames)
    assert res.n_predictions > 20
    assert res.final_error_km < 1.5


def test_error_converges_during_descent(replayed):
    _, res = replayed
    # error from the highest-altitude prediction vs the lowest
    high = [r for r in res.records if r.alt_at_pred > 15000]
    low = [r for r in res.records if r.alt_at_pred < 3000]
    assert high and low
    mean_high = sum(r.error_km for r in high) / len(high)
    mean_low = sum(r.error_km for r in low) / len(low)
    assert mean_low <= mean_high + 0.5   # tightens (or holds) as it descends


def test_uncertainty_shrinks_as_it_descends(replayed):
    _, res = replayed
    radii = [r.uncertainty_km for r in res.records]
    # earliest (high) prediction has a larger radius than the last (near ground)
    assert radii[0] > radii[-1]
    assert radii[-1] >= 0.0


def test_uncertainty_model_monotonic():
    cfg = UncertaintyConfig()
    far = uncertainty_radius_km(sim_seconds=3600, measured_fraction=0.5,
                                fit_residual_mps=1.0, cfg=cfg)
    near = uncertainty_radius_km(sim_seconds=120, measured_fraction=1.0,
                                 fit_residual_mps=0.1, cfg=cfg)
    assert far > near
    # more unmeasured column → larger radius
    measured = uncertainty_radius_km(sim_seconds=1800, measured_fraction=1.0,
                                     fit_residual_mps=0, cfg=cfg)
    extrap = uncertainty_radius_km(sim_seconds=1800, measured_fraction=0.0,
                                   fit_residual_mps=0, cfg=cfg)
    assert extrap > measured


def test_calibration_on_synthetic_fleet():
    # A small fleet of varied flights; on clean synthetic data the reported
    # radius should comfortably contain the (small) true error.
    results = []
    for i, (blat, blon, burst) in enumerate([
        (45.0, 7.0, 30000), (46.0, 8.0, 28000), (44.0, 6.5, 32000),
        (47.0, 9.0, 26000), (45.5, 7.5, 31000),
    ]):
        f = simulate_flight(serial=f"FLEET{i}", launch_lat=blat, launch_lon=blon,
                            burst_alt=burst)
        results.append(replay_messages(f.frames))
    metrics = aggregate(results)
    assert metrics.n_flights == 5
    assert metrics.mean_final_error_km < 1.5
    # radius should contain the error for the vast majority of predictions
    assert metrics.calibration_rate > 0.9


def test_radius_scale_multiplies_published_radius():
    """`uncertainty.radius_scale` is the knob the backtest's measured r-scale
    feeds (e.g. 1.39 on the 2026-06-10 corpus); it must scale the published
    radius linearly."""
    cfg = UncertaintyConfig()
    base = uncertainty_radius_km(sim_seconds=1800, measured_fraction=0.5,
                                 fit_residual_mps=1.0, cfg=cfg)
    cfg.radius_scale = 1.39
    scaled = uncertainty_radius_km(sim_seconds=1800, measured_fraction=0.5,
                                   fit_residual_mps=1.0, cfg=cfg)
    assert scaled == pytest.approx(base * 1.39, abs=0.01)


def test_shrink_b_toward_climatology_prior():
    """The fitted B shrinks toward the per-family climatology prior as
    pseudo-counts - prior-dominated when few points, fit-dominated when many,
    and a no-op without a prior / with prior_strength 0."""
    from windfall.descent import DescentModel
    from windfall.predictor import Predictor

    cfg = Config()
    cfg.descent.prior_strength = 6.0
    p = Predictor(cfg)

    # few points → prior dominates: (6*8 + 4*5)/(6+4) = 6.8
    few = p._shrink_b(DescentModel(b=5.0, residual_mps=0.3, n_points=4), 8.0)
    assert few.b == pytest.approx(6.8)
    # many points → fit dominates
    many = p._shrink_b(DescentModel(b=5.0, residual_mps=0.3, n_points=100), 8.0)
    assert many.b == pytest.approx((6 * 8 + 100 * 5) / 106)
    # no prior for the family / prior_strength 0 → unchanged
    m = DescentModel(b=5.0, residual_mps=0.3, n_points=4)
    assert p._shrink_b(m, None).b == 5.0
    cfg0 = Config()
    cfg0.descent.prior_strength = 0.0
    assert Predictor(cfg0)._shrink_b(m, 8.0).b == 5.0


class _StubClim:
    """A climatology that has learned a family's chute: median b, its ln
    spread, and the density exponent (median, spread)."""

    def __init__(self, b=None, b_sd=None, exponent=None):
        self._b, self._b_sd, self._exp = b, b_sd, exponent

    def descent_b(self, sonde_type):
        return self._b

    def descent_b_spread(self, sonde_type):
        return self._b_sd

    def descent_exponent(self, sonde_type):
        return self._exp

    def burst_alt(self, lat, lon, sonde_type=None):
        return None


def _falling(alpha_true, b_true, alt_top=30000.0, alt_now=24000.0):
    """A flight in DESCENT whose samples follow v = b·rho^-alpha exactly."""
    from datetime import date

    from windfall.atmosphere import isa_density
    from windfall.models import DescentSample, FlightState
    from windfall.tracker import Flight

    fl = Flight(serial="S1", launch_day=date(2026, 11, 29), type="RS41",
                state=FlightState.DESCENT)
    fl.burst_alt, fl.burst_t = alt_top, 0.0
    alt, t = alt_top, 0.0
    while alt > alt_now:
        rho = isa_density(alt)
        v = b_true * rho ** -alpha_true
        fl.descent_samples.append(DescentSample(t=t, alt=alt, v_obs=v, rho=rho))
        alt -= v
        t += 1.0
    return fl


def test_descent_model_uses_the_learned_family_exponent():
    """With a family prior the model is fitted at the family's exponent, and a
    flight that follows it extrapolates to the right low-altitude speed - where
    the fixed 0.5 read ~40% slow from 24 km."""
    from windfall.predictor import Predictor

    fl = _falling(alpha_true=0.33, b_true=11.0)
    cfg = Config()
    cfg.descent.exponent_slope_sigma = 0.0      # isolate the family prior
    learned = Predictor(cfg, climatology=_StubClim(exponent=(0.33, 0.1)))
    m = learned._descent_model(fl)
    assert m.alpha == pytest.approx(0.33)
    assert m.v_t(1.0) == pytest.approx(11.0, rel=0.02)
    assert m.alpha_sigma > 0.0

    old = Config()
    old.descent.density_exponent = 0.5
    old.descent.density_exponent_sigma = 0.0    # the pre-exponent engine
    m_old = Predictor(old)._descent_model(fl)
    assert m_old.alpha == 0.5 and m_old.alpha_sigma == 0.0
    assert m_old.v_t(1.0) < 0.65 * 11.0


def test_descent_model_keeps_the_observed_speed_whatever_the_exponent():
    """Refining the exponent re-expresses the fit about where its samples
    sit, so the fall speed the sonde has now stays put (to within the lag of
    a two-minute average) while the extrapolation below it improves."""
    from windfall.predictor import Predictor

    fl = _falling(alpha_true=0.5, b_true=6.0, alt_now=16000.0)
    rho_now, v_now = fl.descent_samples[-1].rho, fl.descent_samples[-1].v_obs
    cfg = Config()                                # prior 0.4, flight follows 0.5
    m = Predictor(cfg)._descent_model(fl)
    assert m.v_t(rho_now) == pytest.approx(v_now, rel=0.04)
    # the flight's own slope pulls the exponent off the prior, toward 0.5
    assert cfg.descent.density_exponent < m.alpha <= 0.5
    # pinned exponent (no refinement): the same fit, just less right below
    pinned = Config()
    pinned.descent.density_exponent_sigma = 0.0
    m_pin = Predictor(pinned)._descent_model(fl)
    assert m_pin.alpha == pinned.descent.density_exponent
    assert abs(m.v_t(1.0) - 6.0) < abs(m_pin.v_t(1.0) - 6.0)


def test_family_b_prior_bends_the_exponent_aloft():
    """Falling far slower aloft than the family's usual chute explains: to end
    near the family's b from here, the exponent must be shallower - and the
    model says so, instead of extrapolating a tiny b to the ground."""
    from windfall.predictor import Predictor

    fl = _falling(alpha_true=0.2, b_true=11.0)    # half-burst: slow aloft
    cfg = Config()
    cfg.descent.exponent_slope_sigma = 0.0
    plain = Predictor(cfg, climatology=_StubClim(exponent=(0.4, 0.13)))
    informed = Predictor(cfg, climatology=_StubClim(b=11.0, b_sd=0.3,
                                                    exponent=(0.4, 0.13)))
    m_plain = plain._descent_model(fl)
    m_inf = informed._descent_model(fl)
    assert m_plain.alpha == pytest.approx(0.4)
    assert m_inf.alpha < 0.3
    # ...which lands the low-altitude speed far closer to the truth
    assert abs(m_inf.v_t(1.0) - 11.0) < 0.5 * abs(m_plain.v_t(1.0) - 11.0)
    # near the ground the b prior has no lever and the exponent is the prior's
    low = _falling(alpha_true=0.2, b_true=11.0, alt_top=30000.0, alt_now=1500.0)
    cfg2 = Config()
    cfg2.descent.exponent_slope_sigma = 0.0
    cfg2.descent.prior_strength = 0.0
    m_low = Predictor(cfg2, climatology=_StubClim(b=11.0, b_sd=0.3,
                                                  exponent=(0.4, 0.13)))._descent_model(low)
    assert m_low.alpha == pytest.approx(0.4, abs=0.03)


def test_descent_model_at_burst_flies_the_prior_chute():
    """Burst called but no descent sample yet: predict on the family's chute
    rather than nothing - and never on a fit to the frame straddling the burst."""
    from datetime import date

    from windfall.models import FlightState
    from windfall.predictor import Predictor
    from windfall.tracker import Flight

    fl = Flight(serial="S1", launch_day=date(2026, 11, 29), type="RS41",
                state=FlightState.DESCENT)
    cfg = Config()
    m = Predictor(cfg, climatology=_StubClim(b=11.0, exponent=(0.33, 0.1)))._descent_model(fl)
    assert (m.b, m.alpha, m.n_points) == (11.0, 0.33, 0)
    m0 = Predictor(cfg)._descent_model(fl)
    assert (m0.b, m0.alpha) == (cfg.descent.default_b, cfg.descent.density_exponent)
    # not descending and nothing measured: still no model
    fl.state = FlightState.ASCENT
    assert Predictor(cfg)._descent_model(fl) is None


# ---- wind correction wiring -------------------------------------------------

class _HourlySource:
    """A model whose eastward wind steps up every hour: 10 m/s in the hour the
    sonde climbed, +5 per hour after. Each field it hands out is one hour's
    winds, like a forecast pair clamped at its ends."""

    def __init__(self):
        self.asked: list = []

    def wind_field(self, lat, lon, when):
        self.asked.append(when)
        u = 10.0 + 5.0 * (int(when.timestamp()) // 3600 - self.hour0)

        def field(lat, lon, alt, sim_t=0.0):
            return (u, 0.0)

        return field

    def wind_filler(self, lat, lon, when):
        return None

    def profile_at(self, lat, lon, when):
        return None


def _climbed_flight(n_bins=30):
    """A flight whose ascent measured 13 m/s east at every level, an hour
    before the prediction is made."""
    from datetime import date, datetime, timedelta, timezone

    from windfall.models import FlightState
    from windfall.tracker import Flight

    t_asc = datetime(2026, 11, 29, 12, 10, tzinfo=timezone.utc)
    fl = Flight(serial="W1", launch_day=date(2026, 11, 29), type="RS41",
                state=FlightState.DESCENT)
    for k in range(n_bins):
        fl.profile.add_sample(5_025.0 + 150.0 * k, 13.0, 0.0, lat=45.0, lon=7.0,
                              t=t_asc.timestamp() + 10.0 * k)
    now = t_asc + timedelta(hours=1, minutes=20)
    fl.last_lat, fl.last_lon, fl.last_alt = 45.0, 7.0, 9_000.0
    fl.last_seen, fl.last_t = now, now.timestamp()
    return fl, t_asc


def test_bias_correction_measures_the_model_at_the_ascents_own_hour():
    """The offset the ascent observed is measured against the model of the hour
    it flew in - not the prediction-time field, whose winds are an hour on."""
    from windfall.models import PredictionSource
    from windfall.predictor import Predictor

    fl, t_asc = _climbed_flight()
    src = _HourlySource()
    src.hour0 = int(t_asc.timestamp()) // 3600
    cfg = Config()
    cfg.profile.bias_weight = 1.0
    cfg.profile.bias_age_s = 1e12
    p = Predictor(cfg, gfs_source=src)
    wind_fn, raw = p._wind_fn(fl, fl.profile, PredictionSource.MEASURED, fl.last_seen)
    # model then: 10; measured 13 -> offset +3. Model now: 15 -> corrected 18.
    assert raw(45.0, 7.0, 6_000.0, 0.0)[0] == 15.0
    assert wind_fn(45.0, 7.0, 6_000.0, 0.0)[0] == pytest.approx(18.0, abs=0.01)
    stats = p._residual_stats(fl, fl.profile, PredictionSource.MEASURED, raw)
    assert stats.bias_u == pytest.approx(3.0)
    # the batch protocol the vectorised ensemble needs is there
    assert hasattr(wind_fn, "batch_c")


def test_ascent_residuals_are_cached_per_flight():
    """A descending sonde is re-predicted every few seconds; the ascent column
    does not change, so neither do its offsets - no model lookups to repeat."""
    from windfall.models import PredictionSource
    from windfall.predictor import Predictor

    fl, t_asc = _climbed_flight()
    src = _HourlySource()
    src.hour0 = int(t_asc.timestamp()) // 3600
    p = Predictor(Config(), gfs_source=src)
    p._wind_fn(fl, fl.profile, PredictionSource.MEASURED, fl.last_seen)
    first = len(src.asked)
    assert first >= 2                      # the prediction's field + the ascent hour
    for _ in range(3):
        p._wind_fn(fl, fl.profile, PredictionSource.MEASURED, fl.last_seen)
    # only the prediction-time field is fetched again, never the ascent hour
    assert len(src.asked) == first + 3
    assert all(w == fl.last_seen for w in src.asked[first:])


def test_blend_mode_still_selectable():
    from windfall.models import PredictionSource
    from windfall.predictor import Predictor

    fl, t_asc = _climbed_flight()
    src = _HourlySource()
    src.hour0 = int(t_asc.timestamp()) // 3600
    cfg = Config()
    cfg.profile.correction_mode = "blend"
    wind_fn, _ = Predictor(cfg, gfs_source=src)._wind_fn(
        fl, fl.profile, PredictionSource.MEASURED, fl.last_seen)
    # the blend replaces model with measured (decayed by age): between the two
    u = wind_fn(45.0, 7.0, 6_000.0, 0.0)[0]
    assert 13.0 < u < 15.0


def test_preburst_chute_spread_comes_from_the_family_once_learned():
    """An assumed chute's spread is the family's own scatter when known, never
    tighter than the configured default."""
    from windfall.predictor import Predictor

    cfg = Config()
    floor = cfg.ensemble.b_sigma_rel_preburst
    assert Predictor(cfg)._prior_b_spread("RS41") == floor
    wide = Predictor(cfg, climatology=_StubClim(b=11.0, b_sd=0.55))
    assert wide._prior_b_spread("RS41") == 0.55
    tight = Predictor(cfg, climatology=_StubClim(b=11.0, b_sd=0.16))
    assert tight._prior_b_spread("RS41") == floor


def test_prior_borne_chute_spread_fades_as_the_fit_takes_over():
    """Right after burst the ballistic constant is mostly the family prior, so
    the ensemble must spread it as widely as the family scatters; a hundred
    fit points later the prior's share - and its spread - are gone."""
    from windfall.descent import DescentModel
    from windfall.ensemble import _b_sigma_rel
    from windfall.predictor import Predictor

    cfg = Config()
    cfg.descent.prior_strength = 6.0             # the optional pseudo-count shrink
    p = Predictor(cfg, climatology=_StubClim(b=11.0, b_sd=0.5, exponent=(0.33, 0.1)))
    prior = p._prior_descent("RS41")
    assert prior.b_sigma_rel == 0.5
    assert _b_sigma_rel(prior, cfg) == 0.5       # wider than the 0.30 default
    one = p._shrink_b(DescentModel(b=9.0, residual_mps=0.0, n_points=1), 11.0, 0.5)
    assert one.b_sigma_rel == pytest.approx(0.5 * 6 / 7)
    assert _b_sigma_rel(one, cfg) == pytest.approx(0.5 * 6 / 7)
    many = p._shrink_b(DescentModel(b=9.0, residual_mps=0.2, n_points=200), 11.0, 0.5)
    assert many.b_sigma_rel == pytest.approx(0.5 * 6 / 206)
    assert _b_sigma_rel(many, cfg) == cfg.ensemble.b_sigma_rel_fit
    # nothing learned: the configured floors, exactly as before
    bare = Predictor(cfg)._prior_descent("RS41")
    assert bare.b_sigma_rel is None
    assert _b_sigma_rel(bare, cfg) == cfg.ensemble.b_sigma_rel_preburst


# ---- whose chute, and how its two numbers move together ------------------------

class _ChuteClim:
    """A climatology with the scoped chute prior: records what it was asked."""

    def __init__(self, by_scope):
        self.by_scope = by_scope
        self.asked = []

    def chute(self, sonde_type, subtype=None, lat=None, lon=None, scope="site"):
        self.asked.append((sonde_type, subtype, lat, lon, scope))
        if scope == "site" and lat is not None and "site" in self.by_scope:
            return self.by_scope["site"]
        if scope in ("site", "subtype") and subtype and "subtype" in self.by_scope:
            return self.by_scope["subtype"]
        return self.by_scope.get("type")

    def burst_alt(self, lat, lon, sonde_type=None, subtype=None, *, site_only=False):
        return None


def _chute(b, b_sd, alpha, alpha_sd, corr=0.0, scope="site"):
    from windfall.climatology import ChutePrior

    return ChutePrior(b=b, b_sigma=b_sd, alpha=alpha, alpha_sigma=alpha_sd,
                      corr=corr, n=40, scope=scope)


def test_descent_prior_is_asked_for_this_flights_site_and_variant():
    """A flight's chute comes from its own launch site (then variant, then
    type) - two sites flying one type must not share a prior."""
    from windfall.predictor import Predictor

    clim = _ChuteClim({"site": _chute(4.5, 0.6, 0.46, 0.12, corr=-0.8),
                       "type": _chute(12.5, 0.4, 0.37, 0.10, scope="type")})
    cfg = Config()
    p = Predictor(cfg, climatology=clim)
    fl = _falling(alpha_true=0.46, b_true=4.5)
    fl.subtype, fl.launch_lat, fl.launch_lon = "RS41-NG", 48.0, 11.0
    assert p._descent_prior(*p._chute_of(fl)) == (0.46, 0.12, 4.5, 0.6, -0.8)
    assert clim.asked[-1] == ("RS41", "RS41-NG", 48.0, 11.0, "site")
    prior = p._prior_descent(*p._chute_of(fl))
    assert prior.b == 4.5 and prior.alpha == 0.46 and prior.b_sigma_rel == 0.6
    # first heard mid-air: no site, so the type's pooled chute
    fl.launch_lat = fl.launch_lon = None
    fl.subtype = None
    assert p._descent_prior(*p._chute_of(fl))[2] == 12.5

    cfg.descent.chute_scope = "type"
    cfg.descent.chute_correlation = False
    fl.subtype, fl.launch_lat, fl.launch_lon = "RS41-NG", 48.0, 11.0
    assert p._descent_prior(*p._chute_of(fl)) == (0.37, 0.10, 12.5, 0.4, 0.0)
    assert clim.asked[-1][-1] == "type"


def test_refine_exponent_without_correlation_is_two_independent_priors():
    """corr = 0 must reproduce the precision-weighted combination of the
    family exponent with the exponent its typical b implies."""
    from windfall.descent import DescentModel
    from windfall.predictor import Predictor

    cfg = Config()
    cfg.descent.exponent_slope_sigma = 0.0
    p = Predictor(cfg)
    rho = 0.05
    m = DescentModel(b=8.0, residual_mps=0.3, n_points=60, alpha=0.40, rho_anchor=rho)
    a0, a_sd, b0, b_sd = 0.40, 0.10, 12.0, 0.30
    out = p._refine_exponent(m, a_sd, b0, b_sd, 0.0)
    lever = math.log(rho)
    w_a, w_b = 1.0 / a_sd ** 2, (lever / b_sd) ** 2
    expect = (w_a * a0 + w_b * (a0 + math.log(b0 / m.b) / lever)) / (w_a + w_b)
    assert out.alpha == pytest.approx(expect)
    assert out.alpha_sigma == pytest.approx((w_a + w_b) ** -0.5)
    # the speed seen now is untouched by the re-expression
    assert out.b * rho ** -out.alpha == pytest.approx(m.b * rho ** -m.alpha)


def test_refine_exponent_lets_a_failed_chute_stay_fast():
    """Where fast chutes also scale less with density (corr < 0), a flight
    seen falling fast aloft is not pulled back to the family's typical b: its
    sea-level speed comes out faster than independent priors would have it -
    and the opposite for a family whose fast flights scale MORE."""
    from windfall.descent import DescentModel
    from windfall.predictor import Predictor

    cfg = Config()
    cfg.descent.exponent_slope_sigma = 0.0
    p = Predictor(cfg)
    rho = 0.05
    # twice the family's typical speed at this density
    m = DescentModel(b=9.0, residual_mps=0.3, n_points=60, alpha=0.46, rho_anchor=rho)
    args = (0.12, 4.5, 0.6)
    indep = p._refine_exponent(m, *args, 0.0)
    neg = p._refine_exponent(m, *args, -0.8)
    pos = p._refine_exponent(m, *args, +0.6)
    assert 4.5 < indep.b < 9.0                    # shrunk toward the family
    assert neg.b > indep.b                        # a failed chute stays failed
    assert neg.alpha < indep.alpha
    assert pos.b < indep.b
    assert 0.0 < neg.alpha_sigma <= 0.12          # never wider than the prior
    for out in (indep, neg, pos):
        assert out.b * rho ** -out.alpha == pytest.approx(m.b * rho ** -m.alpha)
        assert 0.0 <= out.alpha <= 0.7
    # a flight right at the family's typical speed moves nowhere either way
    typical = DescentModel(b=4.5, residual_mps=0.3, n_points=60, alpha=0.46,
                           rho_anchor=rho)
    assert p._refine_exponent(typical, *args, -0.8).alpha == pytest.approx(0.46)
