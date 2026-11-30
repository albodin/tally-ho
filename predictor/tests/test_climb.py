"""The learned climb-rate profile: marks -> band rates -> a site's typical
climb -> the altitude-varying rate the pre-burst integrators fly."""

import math
import random
from datetime import datetime, timezone

import pytest

from windfall.climb import (ClimbProfile, band_rates, rate_between, record_mark,
                            typical_profile)
from windfall.config import Config
from windfall.integrator import integrate_ascent
from windfall.predictor import climb_shape
from windfall.profile import FlightProfile

WHEN = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)


def _climb(rate_at, alt0=300.0, top=30000.0, dt=1.0, t0=1000.0):
    """Marks left by a balloon whose rate is ``rate_at(alt)``."""
    marks, alt, t = [], alt0, t0
    while alt < top:
        record_mark(marks, alt, t)
        alt += rate_at(alt) * dt
        t += dt
    return marks


def _dip(alt):
    """Slow through the upper troposphere, fast in the stratosphere."""
    return 5.0 - 0.8 * math.exp(-((alt - 11000.0) / 3000.0) ** 2) + max(0.0, alt - 18000.0) / 10000.0


def test_marks_are_one_per_kilometre_and_only_go_up():
    marks = []
    assert record_mark(marks, 350.0, 10.0)
    assert not record_mark(marks, 900.0, 120.0)        # same kilometre
    assert record_mark(marks, 1003.0, 140.0)
    assert not record_mark(marks, 600.0, 200.0)        # dipped back: no new mark
    assert not record_mark(marks, 2100.0, 140.0)       # no time has passed
    assert record_mark(marks, 2100.0, 360.0)
    assert marks == [[350.0, 10.0], [1003.0, 140.0], [2100.0, 360.0]]
    rates = band_rates(marks)
    assert rates[0] == pytest.approx((1003.0 - 350.0) / 130.0)
    assert rates[1] == pytest.approx((2100.0 - 1003.0) / 220.0)


def test_band_rates_skip_gaps_and_glitches():
    marks = [[1000.0, 0.0], [2000.0, 200.0], [9000.0, 1500.0],    # a reception gap
             [10000.0, 1700.0], [11000.0, 1701.0],                  # a glitch: 1000 m/s
             [12000.0, 1900.0]]
    assert sorted(band_rates(marks)) == [1, 9, 11]
    assert rate_between(marks, 0.0, 2500.0) == pytest.approx(5.0)
    assert rate_between(marks, 1500.0, 2500.0) is None           # one mark inside
    assert rate_between([], 0.0, 5000.0) is None


def test_typical_profile_is_the_median_climb():
    flights = [_climb(lambda a, k=k: _dip(a) * k) for k in (0.9, 0.95, 1.0, 1.05, 1.6)]
    prof = typical_profile(flights, "site", min_samples=5)
    assert prof.scope == "site" and prof.n == 5
    for alt in (2500.0, 11500.0, 25500.0):
        assert prof.rate(alt) == pytest.approx(_dip(alt), rel=0.03)   # the 1.6x outlier is ignored
    assert prof.rate(11500.0) < prof.rate(2500.0) < prof.rate(25500.0)
    assert prof.rate(-50.0) == prof.rates[0] and prof.rate(99000.0) == prof.rates[-1]
    assert typical_profile(flights[:4], "site", min_samples=5) is None
    assert typical_profile([], "type", min_samples=3) is None
    # distance over time, not the average of the rates
    two = ClimbProfile(alts=(500.0, 1500.0), rates=(2.0, 6.0), n=5, scope="site")
    assert two.mean_rate(0.0, 2000.0) < 4.0


def _calm():
    p = FlightProfile(bin_size_m=250.0)
    alt = 100.0
    while alt < 34000.0:
        p.add_sample(alt, 10.0, 0.0)
        alt += 500.0
    return p


def test_integrate_ascent_follows_the_rate_shape():
    cfg = Config().integrator
    kw = dict(lat=45.0, lon=7.0, alt=1000.0, burst_alt=30000.0, profile=_calm(), cfg=cfg)
    _, _, t_const = integrate_ascent(ascent_rate=5.0, **kw)
    assert t_const == pytest.approx(29000.0 / 5.0, abs=2.0)
    flat = ([1000.0, 30000.0], [1.0, 1.0])
    assert integrate_ascent(ascent_rate=5.0, rate_shape=flat, **kw)[2] == t_const

    alts = [500.0 + 1000.0 * k for k in range(32)]
    shape = (alts, [_dip(a) / 5.0 for a in alts])
    lat, lon, t_shape = integrate_ascent(ascent_rate=5.0, rate_shape=shape, **kw)
    expect = sum(250.0 / _dip(1000.0 + 250.0 * (i + 0.5)) for i in range(116))
    assert t_shape == pytest.approx(expect, rel=0.01)
    # same wind, different time aloft -> a different burst position
    lat0, lon0, _ = integrate_ascent(ascent_rate=5.0, **kw)
    assert lon != pytest.approx(lon0, abs=1e-4)


def test_climb_shape_scales_the_profile_to_this_balloon():
    alts = tuple(500.0 + 1000.0 * k for k in range(32))
    prof = ClimbProfile(alts=alts, rates=tuple(_dip(a) for a in alts), n=40, scope="site")
    # climbing exactly like the site: the profile itself
    marks = _climb(_dip, top=8000.0)
    a, f = climb_shape(prof, 5.0, alt=8000.0, marks=marks)
    assert [5.0 * x for x in f] == pytest.approx(list(prof.rates), rel=0.02)
    assert a == list(alts)
    # 20% fast over the last 5 km: half of that carries (power 0.5)
    fast = _climb(lambda z: 1.2 * _dip(z), top=8000.0)
    _, f = climb_shape(prof, 6.0, alt=8000.0, marks=fast)
    assert 6.0 * f[20] == pytest.approx(prof.rates[20] * 1.2 ** 0.5, rel=0.02)
    _, f = climb_shape(prof, 6.0, alt=8000.0, marks=fast, power=1.0)
    assert 6.0 * f[20] == pytest.approx(prof.rates[20] * 1.2, rel=0.02)
    _, f = climb_shape(prof, 6.0, alt=8000.0, marks=fast, power=0.0)
    assert 6.0 * f[20] == pytest.approx(prof.rates[20])
    # a balloon far off the site's pace is capped, not followed off a cliff
    _, f = climb_shape(prof, 15.0, alt=8000.0, marks=_climb(lambda z: 3 * _dip(z), top=8000.0),
                       power=1.0)
    assert 15.0 * f[20] == pytest.approx(prof.rates[20] * 1.6, rel=0.01)
    # under a kilometre of marks: the recent rate against the profile here
    _, f = climb_shape(prof, 1.1 * prof.rate(600.0), alt=600.0, marks=[[350.0, 0.0]])
    assert 1.1 * prof.rate(600.0) * f[20] == pytest.approx(prof.rates[20] * 1.1 ** 0.5, rel=1e-6)
    # a launch that hasn't happened: the profile as learned
    _, f = climb_shape(prof, 5.5)
    assert [5.5 * x for x in f] == pytest.approx(list(prof.rates))


def test_preburst_ensembles_fly_the_rate_shape():
    """Both ensemble implementations climb at the profile's pace: the members'
    mean time aloft moves with it, and the two agree."""
    from windfall.ensemble import ensemble_preburst
    from windfall.ensemble_vec import ensemble_preburst_vec

    cfg = Config()
    cfg.ensemble.n_members_preburst = 40
    slow = ([500.0, 33000.0], [0.8, 0.8])
    kw = dict(lat=45.0, lon=7.0, alt=1000.0, t0=WHEN, burst_alt=30000.0,
              ascent_rate=5.0, default_b=10.0, profile=_calm(),
              ground_fn=lambda la, lo: 0.0, cfg=cfg)
    etas = {}
    for name, fn in (("scalar", ensemble_preburst), ("vec", ensemble_preburst_vec)):
        base = fn(rng=random.Random(7), **kw)
        shaped = fn(rng=random.Random(7), rate_shape=slow, **kw)
        extra = (shaped.eta - base.eta).total_seconds()
        # (perturbed member rates stretch the mean a little past the nominal)
        assert extra == pytest.approx(29000.0 / 4.0 - 29000.0 / 5.0, rel=0.15)
        etas[name] = shaped.eta
    assert abs((etas["scalar"] - etas["vec"]).total_seconds()) < 240.0


def test_tracker_marks_the_climb_and_the_predictor_uses_the_sites_profile():
    """End to end: a climbing flight leaves marks; with a site profile on
    record the pre-burst ETA follows it instead of the rate seen so far."""
    from datetime import timedelta

    from windfall.models import Frame
    from windfall.predictor import Predictor
    from windfall.tracker import Flight, FlightTracker

    cfg = Config()
    cfg.ensemble.enabled = False
    tracker = FlightTracker(cfg)
    flight, alt, t = None, 300.0, 0.0
    while alt < 9000.0:
        d = WHEN + timedelta(seconds=t)
        flight, _ = tracker.update(Frame(serial="C1", lat=45.0, lon=7.0, alt=alt,
                                         t=d.timestamp(), dt=d, frame=int(t), type="RS41"))
        alt += _dip(alt) * 1.0
        t += 1.0
    assert 8 <= len(flight.climb_marks) <= 9
    assert band_rates(flight.climb_marks)[4] == pytest.approx(_dip(4500.0), rel=0.03)
    row = flight.to_row()
    assert Flight.from_row(row).climb_marks == flight.climb_marks
    row["climb_marks"] = "not json"
    assert Flight.from_row(row).climb_marks == []

    alts = tuple(500.0 + 1000.0 * k for k in range(34))
    prof = ClimbProfile(alts=alts, rates=tuple(_dip(a) for a in alts), n=40, scope="site")

    class Clim:
        asked = None

        def climb_profile(self, lat, lon, sonde_type, subtype=None):
            Clim.asked = (lat, lon, sonde_type, subtype)
            return prof

        def burst_alt(self, lat, lon, sonde_type=None, subtype=None, *, site_only=False):
            return 30000.0

        def chute(self, *a, **k):
            return None

    flight.profile = _calm()
    learned = Predictor(cfg, climatology=Clim()).predict_preburst(flight)
    assert Clim.asked == (flight.launch_lat, flight.launch_lon, "RS41", None)
    cfg.predict.climb_profile = False
    const = Predictor(cfg, climatology=Clim()).predict_preburst(flight)
    # the true remaining climb: slow through 9-14 km, then ever faster
    true_s = sum(100.0 / _dip(flight.last_alt + 100.0 * (i + 0.5))
                 for i in range(int((30000.0 - flight.last_alt) / 100.0)))
    learned_s = (learned.land_eta - const.land_eta).total_seconds()
    seen = flight.robust_ascent_rate()
    assert learned_s == pytest.approx(true_s - (30000.0 - flight.last_alt) / seen, abs=45.0)
    assert abs(learned_s) > 120.0
