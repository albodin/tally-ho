"""Tests for the future-launch outlook: sites, schedules, worker, app wiring."""

import json
from datetime import date, datetime, timedelta, timezone

import pytest

from tallyho.app import App
from tallyho.models import AlertType, Subscriber
from tallyho.notify import FakeNtfySink
from tallyho.outlook import (
    LaunchSite,
    OutlookWorker,
    _parse_time,
    filter_sites_near,
    infer_launch_hours,
    local_sites_from_store,
    merge_sites,
    outlook_serial,
    parse_sites,
    plan_launches,
)
from tallyho.store import Store
from tests.conftest import fast_ensemble_cfg
from windfall.profile import FlightProfile

# The fixture clock every fake forecast/launch anchors to. Real "now" (top of
# the hour) rather than a fixed date: Store.list_outlook and friends filter
# against the actual wall clock, so a frozen NOW rots as days pass - every
# assertion in this file is *relative* to NOW, so a moving anchor is safe.
NOW = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)


@pytest.fixture
def store():
    s = Store(":memory:")
    yield s
    s.close()


# ---- schedule parsing -------------------------------------------------------

def test_parse_time_variants():
    assert _parse_time("0:00:00") == (0, 0)      # day-selector form, daily 00Z
    assert _parse_time("0:12:00") == (12, 0)     # daily 12Z
    assert _parse_time("0:06:00") == (6, 0)      # daily 06Z (not "6:00 AM")
    assert _parse_time("12:00:00") == (12, 0)    # plain HH:MM:SS
    assert _parse_time("23:15") == (23, 15)      # HH:MM
    assert _parse_time("junk") is None
    assert _parse_time("0:99:00") is None


def test_parse_sites_geojson_order_and_defaults():
    raw = {
        "94120": {"station": "94120", "station_name": "Adelaide", "alt": 8,
                  "position": [138.5196, -34.9524],           # [lon, lat]!
                  "times": ["0:00:00", "0:12:00"],
                  "rs_types": [["41", "401.5"]],
                  "ascent_rate": 5.2, "burst_altitude": 26000.0,
                  "descent_rate": 6.5},
        "no-times": {"station_name": "Quiet", "position": [7.0, 45.0]},
        "junk": {"position": "not-a-position"},
        "also-junk": "not-a-dict",
    }
    sites = parse_sites(raw)
    by_id = {s.site_id: s for s in sites}
    assert set(by_id) == {"94120", "no-times"}
    s = by_id["94120"]
    assert s.lat == pytest.approx(-34.9524) and s.lon == pytest.approx(138.5196)
    assert s.launch_times == [(0, 0), (12, 0)]
    assert s.family == "RS41"
    assert s.ascent_rate == 5.2 and s.burst_alt == 26000.0 and s.descent_rate == 6.5
    assert s.alt_m == 8.0
    assert s.synoptic_times
    # missing times default to the synoptic pair
    assert by_id["no-times"].launch_times == [(0, 0), (12, 0)]


def test_infer_launch_hours_clusters_modes():
    seens = ([datetime(2026, 7, d, 23, m, tzinfo=timezone.utc)
              for d, m in ((1, 10), (2, 14), (3, 12), (4, 18))]
             + [datetime(2026, 7, d, 11, 5, tzinfo=timezone.utc) for d in (1, 2, 3)]
             + [datetime(2026, 7, 5, 4, 0, tzinfo=timezone.utc)])   # one-off
    hours = infer_launch_hours(seens)
    assert hours == [(11, 5), (23, 14)]          # median minute per mode
    assert infer_launch_hours([]) == []


def test_local_sites_from_store(store):
    for i in range(5):
        store.upsert_flight({
            "serial": f"L{i}", "launch_day": f"2026-07-{10+i:02d}",
            "state": "LANDED", "type": "RS41",
            "launch_lat": 45.02 + i * 0.001, "launch_lon": 7.01,
            "first_seen": datetime(2026, 7, 10 + i, 23, 10,
                                   tzinfo=timezone.utc).isoformat(),
        })
    sites = local_sites_from_store(store, lambda lat, lon: 240.0)
    assert len(sites) == 1
    s = sites[0]
    assert s.lat == pytest.approx(45.022, abs=0.01)
    assert s.alt_m == 240.0
    assert s.source == "local"
    assert s.launch_times == [(23, 10)]
    assert not s.synoptic_times                   # observed times, no offset


def test_merge_sites_registry_wins_nearby():
    api = [LaunchSite(site_id="94120", name="A", lat=45.0, lon=7.0)]
    local = [
        LaunchSite(site_id="local:45.02,7.01", name="dup", lat=45.02, lon=7.01,
                   source="local"),
        LaunchSite(site_id="local:46.50,7.00", name="new", lat=46.5, lon=7.0,
                   source="local"),
    ]
    merged = merge_sites(api, local)
    assert [s.site_id for s in merged] == ["94120", "local:46.50,7.00"]


def test_filter_sites_near_uses_radius_plus_margin():
    subs = [Subscriber(name="a", lat=45.0, lon=7.0, radius_km=30.0,
                       ntfy_server="", ntfy_topic="t", id=1)]
    near = LaunchSite(site_id="n", name="n", lat=45.0, lon=8.0)     # ~79 km
    far = LaunchSite(site_id="f", name="f", lat=45.0, lon=11.0)     # ~315 km
    assert filter_sites_near([near, far], subs, margin_km=150.0) == [near]
    assert filter_sites_near([near, far], subs, margin_km=10.0) == []


def test_plan_launches_offset_and_horizon():
    synoptic = LaunchSite(site_id="s", name="s", lat=45.0, lon=7.0,
                          launch_times=[(0, 0), (12, 0)], synoptic_times=True)
    observed = LaunchSite(site_id="o", name="o", lat=45.0, lon=7.0,
                          launch_times=[(23, 10)], synoptic_times=False)
    launches = plan_launches([synoptic, observed], NOW, horizon_days=2,
                             offset_minutes=-45.0)
    assert launches == sorted(launches, key=lambda x: x[1])
    times = {s.site_id: [t for site, t in launches if site is s]
             for s in (synoptic, observed)}
    # synoptic entries release 45 min before the listed hour; past ones
    # dropped, so the first is the next 11:15/23:15 after NOW
    assert NOW < times["s"][0] <= NOW + timedelta(hours=12)
    assert all(t.minute == 15 and t.hour in (11, 23) for t in times["s"])
    # observed times pass through unshifted
    assert all(t.hour == 23 and t.minute == 10 for t in times["o"])
    # everything falls inside (now, now + 2 days]
    assert all(NOW < t <= NOW + timedelta(days=2) for _, t in launches)


def test_outlook_serial_unique_per_launch_instant():
    t00 = datetime(2026, 7, 19, 23, 15, tzinfo=timezone.utc)
    t12 = datetime(2026, 7, 19, 11, 15, tzinfo=timezone.utc)
    assert outlook_serial("94120", t00) != outlook_serial("94120", t12)
    assert outlook_serial("94120", t00) == "94120@23:15"


# ---- worker -----------------------------------------------------------------

class FakeOutlookSource:
    """profile_at/outlook_field/coverage stand-in for HerbieGFSSource."""

    def __init__(self, cycle, max_valid, u=10.0, v=0.0):
        self.cycle, self.max_valid = cycle, max_valid
        self.u, self.v = u, v
        self.profile = FlightProfile()
        for a in range(0, 13000, 500):
            self.profile.add_sample(a, u, v)

    def coverage(self):
        return (self.cycle, self.max_valid)

    def profile_at(self, lat, lon, when):
        return self.profile

    def outlook_field(self, lat, lon, t0, select_at):
        return lambda la, lo, alt, t: (self.u, self.v)


def _sites_raw(lat=45.0, lon=7.0):
    return {"94120": {"station_name": "Testville", "alt": 200,
                      "position": [lon, lat],
                      "times": ["0:00:00", "0:12:00"],
                      "rs_types": [["41", "401.5"]],
                      "burst_altitude": 10000.0, "ascent_rate": 5.0}}


def _outlook_cfg():
    cfg = fast_ensemble_cfg()
    cfg.outlook.enabled = True
    cfg.outlook.workers = 1          # inline: deterministic progress ordering
    cfg.dem.enabled = False          # flat ground; no tile reads in tests
    return cfg


def _worker(store, cfg=None, source=None, raw=None):
    src = source or FakeOutlookSource(
        cycle=NOW - timedelta(hours=6), max_valid=NOW + timedelta(days=4))
    return OutlookWorker(cfg or _outlook_cfg(), store,
                         sites_fetch_fn=lambda **kw: raw or _sites_raw(),
                         source_factory=lambda: src,
                         clock=lambda: NOW)   # fakes are pinned to NOW


def _sub(store, name="alice", lat=45.0, lon=7.3, r=100.0, topic="alice"):
    store.add_subscriber(Subscriber(
        name=name, lat=lat, lon=lon, radius_km=r,
        ntfy_server="https://ntfy.sh", ntfy_topic=topic))
    return store.list_subscribers(active_only=True)


def test_refresh_once_predicts_scheduled_launches(store):
    subs = _sub(store)
    w = _worker(store)
    rows = w.refresh_once(subs, now=NOW)
    assert rows is not None
    # 00Z + 12Z daily over 3 days, minus already-past ones: at least 5
    assert len(rows) >= 5
    for r in rows:
        assert r["site_id"] == "94120"
        assert r["launch_time"] > NOW - timedelta(days=1)
        assert r["land_lon"] > 7.0                       # drifted downwind (east)
        assert r["n_members"] > 0
        assert r["path"][0][0] == pytest.approx(45.0, abs=0.01)
    # the 100 km circle sits downwind: every member lands inside
    sid = subs[0].id
    assert all(r["probs"].get(sid, 0.0) > 0.9 for r in rows)
    # launch times use the synoptic offset (release before the hour)
    assert all(r["launch_time"].minute == 15 for r in rows)


def test_refresh_once_guards_forecast_horizon(store):
    subs = _sub(store)
    src = FakeOutlookSource(cycle=NOW - timedelta(hours=6),
                            max_valid=NOW + timedelta(hours=24))
    rows = _worker(store, source=src).refresh_once(subs, now=NOW)
    # only launches whose whole flight fits under max_valid survive
    assert rows and all(r["launch_time"] + timedelta(hours=4)
                        <= NOW + timedelta(hours=24) for r in rows)


def test_refresh_once_skips_when_disabled_or_empty(store):
    subs = _sub(store)
    cfg = _outlook_cfg()
    cfg.outlook.enabled = False
    assert _worker(store, cfg=cfg).refresh_once(subs) is None      # disabled
    assert _worker(store).refresh_once([]) is None                 # no subscribers
    # no sites near: empty result (replaces stale rows with nothing)
    far = _sub(store, name="bob", lat=-20.0, lon=100.0, topic="bob")
    w = _worker(store)
    assert w.refresh_once([s for s in far if s.name == "bob"]) == []


def test_refresh_once_survives_sites_fetch_failure(store):
    subs = _sub(store)

    def boom(**kw):
        raise OSError("registry down")

    src = FakeOutlookSource(cycle=NOW - timedelta(hours=6),
                            max_valid=NOW + timedelta(days=4))
    w = OutlookWorker(_outlook_cfg(), store, sites_fetch_fn=boom,
                      source_factory=lambda: src)
    # no registry, no learned sites -> no sites near -> empty, not an exception
    assert w.refresh_once(subs) == []


def test_worker_run_pending_coalesces(store):
    subs = _sub(store)
    w = _worker(store)
    w.request_refresh(subs)
    w.request_refresh(subs)          # coalesces with the first
    assert w.run_pending() == 1
    results = w.drain()
    assert len(results) == 1 and len(results[0]) >= 5
    assert w.drain() == []           # drained


# ---- app wiring -------------------------------------------------------------

def _app(store, cfg=None):
    src = FakeOutlookSource(cycle=NOW - timedelta(hours=6),
                            max_valid=NOW + timedelta(days=4))
    sink = FakeNtfySink()
    app = App(cfg or _outlook_cfg(), store=store, sink=sink,
              outlook_sites_fn=lambda **kw: _sites_raw(),
              outlook_source_factory=lambda: src)
    app._outlook.clock = lambda: NOW      # fakes are pinned to NOW
    return app, sink


def test_apply_outlook_stores_rows_and_alerts_once(store):
    _sub(store)
    app, sink = _app(store)
    app._outlook.request_refresh(app._subscribers)
    app._outlook.run_pending()
    n = app.apply_outlook()
    assert n >= 5
    rows = store.list_outlook()
    assert len(rows) == n
    # alerts: only launches inside the 48 h lead window, once per launch
    # (handle_outlook gates on the REAL clock, launch still ahead and within
    # the lead - mirror both bounds, or launches between the hour-floored NOW
    # and the real now make this flaky for ~45 min of every hour)
    lead_rows = [r for r in rows
                 if 0 < (r["launch_time"] - datetime.now(timezone.utc)).total_seconds()
                 <= 48 * 3600]
    assert len(lead_rows) > 0
    # ONE digest push for the location, listing every qualifying launch
    assert len(sink.sent) == 1 and sink.sent[0].kind == "OUTLOOK"
    assert len(sink.sent[0].alert_keys) == len(lead_rows)
    assert len(sink.sent[0].body.splitlines()) >= len(lead_rows)
    # a second, unchanged refresh re-sends nothing but refreshes the rows
    app._outlook.request_refresh(app._subscribers)
    app._outlook.run_pending()
    assert app.apply_outlook() == n
    assert len(sink.sent) == 1


def test_apply_outlook_noop_without_results(store):
    _sub(store)
    app, _ = _app(store)
    assert app.apply_outlook() == 0


def test_request_outlook_refresh_kicks_worker_and_downloader(store):
    _sub(store)
    app, sink = _app(store)
    app._request_outlook_refresh()                   # what the web button calls
    assert app._outlook_dl_kick.is_set()             # newer-cycle check queued
    assert app._outlook.run_pending() == 1           # a refresh was requested
    assert app.apply_outlook() >= 5                  # rows landed
    # a location saved just before the click is scored: fresh store read
    store.add_subscriber(Subscriber(
        name="dave", lat=45.0, lon=7.5, radius_km=100.0,
        ntfy_server="https://ntfy.sh", ntfy_topic="dave"))
    app._request_outlook_refresh()
    app._outlook.run_pending()
    app.apply_outlook()
    dave = [s for s in store.list_subscribers(active_only=True)
            if s.name == "dave"][0]
    assert any(dave.id in r["probs"] for r in store.list_outlook())


def test_loads_maybe_gzip():
    import gzip as _gzip
    from tallyho.outlook import _loads_maybe_gzip
    payload = {"94120": {"position": [7.0, 45.0]}}
    raw = json.dumps(payload).encode()
    assert _loads_maybe_gzip(raw) == payload
    # SondeHub serves Content-Encoding: gzip; urllib doesn't auto-decompress
    assert _loads_maybe_gzip(_gzip.compress(raw)) == payload


def test_default_source_shares_live_gfs_dir(store):
    """outlook.gfs_path defaults empty = reuse [gfs].path (same volume/mount -
    the Docker image only mounts /gfs), with the product filter keeping the
    coarser files out of live cycles."""
    from pathlib import Path
    cfg = _outlook_cfg()
    w = OutlookWorker(cfg, store)                 # real default factory
    src = w.source_factory()
    assert src.path == Path(cfg.gfs.path)
    assert src.product == cfg.outlook.gfs_product == "pgrb2.0p50"
    cfg.outlook.gfs_path = "elsewhere"            # explicit dir still honored
    assert w.source_factory().path == Path("elsewhere")


def test_worker_busy_lifecycle_and_doorbell(store):
    subs = _sub(store)
    w = _worker(store)
    rings = []
    store.on_change = rings.append
    assert w.busy is False
    w.request_refresh(subs)
    assert w.busy is True                    # requested, not yet computed
    assert rings == ["outlook"]              # buttons disable everywhere
    w.run_pending()
    assert w.busy is True                    # computed, awaiting apply
    assert rings.count("outlook") >= 2       # end-of-compute ring
    w.drain()
    assert w.busy is False                   # applied → button re-enables
    # a refresh that produces nothing (no subscribers) still rings + un-busies
    rings.clear()
    w.request_refresh([])
    w.run_pending()
    assert w.drain() == [] and w.busy is False
    assert rings.count("outlook") >= 2


def test_refresh_once_publishes_progress(store):
    subs = _sub(store)
    src = FakeOutlookSource(cycle=NOW - timedelta(hours=6),
                            max_valid=NOW + timedelta(days=4))
    seen_sites, seen_predict = [], []

    def fetch(**kw):
        seen_sites.append(w.progress)            # sampled mid-"sites" stage
        return _sites_raw()

    real_profile_at = src.profile_at
    src.profile_at = lambda lat, lon, when: (    # sampled mid-"predict" stage
        seen_predict.append(w.progress) or real_profile_at(lat, lon, when))

    w = OutlookWorker(_outlook_cfg(), store, sites_fetch_fn=fetch,
                      source_factory=lambda: src, clock=lambda: NOW)
    rings = []
    store.on_change = rings.append
    rows = w.refresh_once(subs, now=NOW)
    assert rows
    assert seen_sites == [("sites", 0, 0)]
    # one sample per launch, counting completed launches against a stable total
    total = seen_predict[0][2]
    assert seen_predict == [("predict", i, total) for i in range(len(seen_predict))]
    assert len(seen_predict) == total >= 5
    assert w.progress is None                    # cleared however the pass ends
    # every stage update rang the lightweight doorbell:
    # sites + the predict pass's 0-of-N + one per completed launch
    assert rings.count("outlook_progress") == 2 + total


def test_refresh_once_honors_max_launches(store):
    subs = _sub(store)
    cfg = _outlook_cfg()
    cfg.outlook.max_launches = 3
    rows = _worker(store, cfg=cfg).refresh_once(subs, now=NOW)
    # chronologically first 3 kept; default (0) is uncapped - covered by the
    # >= 5-row assertions in the other tests
    assert len(rows) == 3
    assert rows == sorted(rows, key=lambda r: r["launch_time"])


def test_refresh_once_parallel_matches_sequential(store):
    subs = _sub(store)
    seq = _worker(store).refresh_once(subs, now=NOW)         # workers = 1
    par_cfg = _outlook_cfg()
    par_cfg.outlook.workers = 4
    w = _worker(store, cfg=par_cfg)
    par = w.refresh_once(subs, now=NOW)
    # seeds are per (site, launch, cycle) and results are collected by launch
    # index, so threading must not change a single row - order included
    assert par == seq and len(par) >= 5
    assert w.progress is None


def test_app_outlook_status_merges_worker_and_download(store):
    _sub(store)
    app, _ = _app(store)
    # settle the refresh the constructor queued (ROI appeared) → idle
    app._outlook.run_pending()
    app._outlook.drain()
    assert app._outlook_status() == {"busy": False, "progress": None}
    # a mid-pass extended-horizon download counts as busy, with its file count
    app._outlook_dl_progress = (5, 29)
    st = app._outlook_status()
    assert st["busy"] is True
    assert st["progress"] == {"stage": "download", "done": 5, "total": 29}
    # the worker's stage wins while both are in flight
    app._outlook._progress = ("predict", 3, 12)
    assert app._outlook_status()["progress"] == {"stage": "predict",
                                                 "done": 3, "total": 12}
    # a download tick records the count and rings the progress doorbell
    rings = []
    store.on_change = rings.append
    app._outlook_dl_tick(6, 29)
    assert app._outlook_dl_progress == (6, 29)
    assert rings == ["outlook_progress"]


def test_predict_one_delegates_to_the_shared_launch_function(store, monkeypatch):
    # Thread mode and process mode must run the *same* simulation: the worker
    # method is only a binding of its collaborators onto the module-level
    # function the worker processes also call.
    from tallyho import outlook as outlook_mod

    seen = {}

    def fake(cfg, source, ground_fn, climatology, site, launch, cycle):
        seen["args"] = (site.site_id, launch, cycle)
        return None

    monkeypatch.setattr(outlook_mod, "predict_site_launch", fake)
    w = _worker(store)
    site = LaunchSite(site_id="X", name="X", lat=45.0, lon=7.0)
    w._predict_one(w.cfg, object(), site, NOW, NOW - timedelta(hours=6))
    assert seen["args"] == ("X", NOW, NOW - timedelta(hours=6))


def test_refresh_once_process_pool_runs_end_to_end(store, tmp_path):
    # outlook.pool = "processes", end to end: jobs pickle over to spawned
    # workers, each builds its own source/ground/climatology from the pickled
    # Config, and predictions pickle back. The children get an empty GRIB dir,
    # so every launch legitimately yields no prediction - what is under test is
    # the plumbing (spawn, pickling, progress, clean shutdown), not the winds.
    subs = _sub(store)
    cfg = _outlook_cfg()
    cfg.outlook.workers = 2
    cfg.outlook.pool = "processes"
    cfg.db_path = str(tmp_path / "outlook_proc.db")   # workers open their own
    cfg.gfs.path = str(tmp_path / "empty-gfs")
    cfg.outlook.gfs_path = str(tmp_path / "empty-gfs")

    w = _worker(store, cfg=cfg)
    rows = w.refresh_once(subs, now=NOW)

    assert rows == []                 # no GRIB in the workers' cache dir
    assert w.progress is None         # refresh_once's finally cleared it



def test_stop_abandons_a_running_sweep(store):
    """stop() mid-sweep: the remaining launches become no-ops (shutdown and a
    settings restart aren't held hostage), and the partial result is NOT
    applied over the previous table."""
    _sub(store)
    app, _ = _app(store)
    w = app._outlook
    w.cfg.outlook.workers = 1
    calls = []
    real = w._predict_one

    def stopping(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            w.stop()
        return real(*a, **k)

    w._predict_one = stopping
    assert w.refresh_once(app._subscribers) is None
    assert len(calls) == 2
