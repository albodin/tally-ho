"""Tests for predict_launch - the future-outlook full-flight entry point."""

import random
from datetime import datetime, timedelta, timezone

import pytest

from windfall.config import Config
from windfall.geo import haversine_km
from windfall.predictor import predict_launch
from windfall.profile import FlightProfile

T0 = datetime(2026, 7, 19, 23, 15, 0, tzinfo=timezone.utc)


def _profile(u=10.0, v=0.0, top_m=13000):
    p = FlightProfile()
    for a in range(0, top_m, 500):
        p.add_sample(a, u, v)
    return p


def _flat(elev=0.0):
    return lambda lat, lon: elev


def _cfg(n=8):
    cfg = Config()
    cfg.ensemble.n_members_preburst = n
    return cfg


def _launch(cfg=None, **overrides):
    kw = dict(lat=45.0, lon=7.0, alt=0.0, launch_time=T0, cfg=cfg or _cfg(),
              ground_fn=_flat(), wind_fn=None, profile=_profile(),
              ascent_rate=5.0, burst_alt=10000.0, descent_b=5.5, seed=1)
    kw.update(overrides)
    return predict_launch(**kw)


def test_lands_downwind_with_full_path():
    lp = _launch()
    assert lp is not None
    # the wind blows east (u=10): everything drifts to larger longitudes
    assert lp.land_lon > 7.0
    assert lp.land_lat == pytest.approx(45.0, abs=0.3)
    assert 7.0 < lp.burst_lon < lp.land_lon + 0.5
    assert lp.burst_alt == 10000.0
    # path spans launch site -> landing
    assert lp.path[0][0] == pytest.approx(45.0) and lp.path[0][1] == pytest.approx(7.0)
    assert lp.path[-1][0] == pytest.approx(lp.land_lat)
    assert lp.path[-1][1] == pytest.approx(lp.land_lon)
    # eta covers ascent (10 km at 5 m/s = ~33 min) + descent
    assert lp.land_eta > T0 + timedelta(minutes=30)
    assert lp.n_requested == 8
    assert 0 < lp.n_members <= 8
    assert len(lp.members) == lp.n_members
    assert lp.radius_km >= _cfg().uncertainty.base_km
    # members land near the deterministic point, not scattered continents away
    for la, lo in lp.members:
        assert haversine_km(la, lo, lp.land_lat, lp.land_lon) < 100.0


def test_same_seed_is_deterministic():
    a = _launch(seed=42)
    b = _launch(seed=42)
    assert (a.land_lat, a.land_lon, a.radius_km) == (b.land_lat, b.land_lon, b.radius_km)
    assert a.members == b.members
    assert a.land_eta == b.land_eta


def test_ensemble_off_falls_back_to_deterministic():
    cfg = _cfg()
    cfg.ensemble.enabled = False
    lp = _launch(cfg=cfg)
    assert lp is not None
    assert lp.n_requested == 0 and lp.members == []
    assert lp.land_lon > 7.0                    # still downwind
    assert lp.radius_km > 0.0                   # heuristic radius


def test_degenerate_inputs_return_none():
    assert _launch(profile=FlightProfile()) is None          # empty column
    assert _launch(burst_alt=100.0) is None                  # burst below site
    assert _launch(alt=9800.0) is None                       # site ~at burst


def test_wind_fn_overrides_profile_winds():
    # constant 4-D field blowing south; the profile says east - the field wins
    lp = _launch(wind_fn=lambda lat, lon, alt, t: (0.0, -10.0))
    assert lp.land_lat < 45.0
    assert lp.land_lon == pytest.approx(7.0, abs=0.3)
