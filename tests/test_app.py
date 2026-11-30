"""End-to-end app pipeline tests - ingest→...→ntfy, offline."""

from datetime import date, datetime, timedelta, timezone

import pytest

from tallyho.app import App
from tallyho.config import Config
from tallyho.models import AlertType, FlightState, Subscriber
from tallyho.notify import FakeNtfySink
from tallyho.store import Store
from tallyho.web import heartbeat_age
from windfall.telemetry import parse_frame
from tests.conftest import fast_ensemble_cfg, simulate_flight


@pytest.fixture
def store():
    s = Store(":memory:")
    yield s
    s.close()


def _app_with_sub(store, sub_lat, sub_lon, radius=40.0, gfs_source=None):
    store.add_subscriber(Subscriber(
        name="alice", lat=sub_lat, lon=sub_lon, radius_km=radius,
        ntfy_server="https://ntfy.sh", ntfy_topic="alice", ntfy_token_ref="NTFY"))
    sink = FakeNtfySink()
    # wiring-level tests: tiny ensemble keeps the code path hot but cheap
    app = App(fast_ensemble_cfg(), store=store, sink=sink, gfs_source=gfs_source)
    return app, sink


def _static_gfs():
    """A full-column GFS source so pre-burst predictions aren't gated off
    (early-ascent sondes have no measured winds above their current altitude)."""
    from windfall.gfs import StaticGFSSource
    from windfall.profile import FlightProfile
    prof = FlightProfile()
    for a in range(0, 36000, 1000):
        prof.add_sample(a, 8.0, 2.0)
    return StaticGFSSource(prof)


def test_end_to_end_inbound_and_landed(store):
    # Generate a flight; put the subscriber right at its true landing point.
    f = simulate_flight(serial="E2E1", burst_alt=28000)
    app, sink = _app_with_sub(store, f.land_lat, f.land_lon, radius=40.0)
    frames = [parse_frame(m) for m in f.frames]
    app.on_frames(frames)

    titles = [m.title for m in sink.sent]
    assert any(m.kind == "INBOUND" for m in sink.sent), titles
    assert any(m.kind == "LANDED" for m in sink.sent), titles

    # predictions were persisted
    pred = store.latest_prediction("E2E1", frames[-1].dt.date())
    assert pred is not None
    # alert de-dup rows recorded
    subs = store.list_subscribers()
    assert store.get_alert(subs[0].id, "E2E1", frames[-1].dt.date(), AlertType.INBOUND)
    assert store.get_alert(subs[0].id, "E2E1", frames[-1].dt.date(), AlertType.LANDED)


def test_expired_flight_records_no_landing_truth(store):
    # A flight that goes silent mid-air is closed out on the maintenance tick,
    # but no landing ground-truth row is written (it would poison accuracy) and
    # no LANDED alert is pushed.
    f = simulate_flight(serial="LOST1", burst_alt=28000)
    app, sink = _app_with_sub(store, f.land_lat, f.land_lon, radius=40.0)
    # bare timeout sweep: with backfill on, a silent flight is first held for
    # a history-recovery attempt (that flow is covered in test_backfill.py)
    app.cfg.ingest.backfill_enabled = False
    frames = [parse_frame(m) for m in f.frames]
    # feed only the early ascent, then let it go stale
    app.on_frames(frames[:100])
    flight = app.tracker.get("LOST1")
    assert flight is not None
    later = flight.last_seen + timedelta(
        seconds=app.cfg.tracker.stale_flight_seconds + 60)
    app.tick(now=later)
    assert store.get_flight("LOST1", frames[0].dt.date())["state"] == "LANDED"
    assert store.get_landing("LOST1", frames[0].dt.date()) is None
    assert sink.sent == []


def test_capture_roi_filters_distant_flight(store):
    # Subscriber far from the flight; flight never enters capture ROI → no alerts.
    f = simulate_flight(serial="FAR1", launch_lat=45.0, launch_lon=7.0, burst_alt=28000)
    app, sink = _app_with_sub(store, sub_lat=10.0, sub_lon=100.0, radius=30.0)
    app.on_frames([parse_frame(m) for m in f.frames])
    assert sink.sent == []
    # nothing tracked either (filtered before the tracker)
    assert app.tracker.get("FAR1") is None


def test_roi_change_drops_tracked_flight(store):
    # Moving/shrinking the watched area mid-flight drops flights that are now
    # outside the capture box: closed out silently (no landing truth, no
    # alert), and their later frames are gated out instead of re-tracking.
    f = simulate_flight(serial="ROI1", burst_alt=28000)
    app, sink = _app_with_sub(store, f.land_lat, f.land_lon, radius=40.0)
    frames = [parse_frame(m) for m in f.frames]
    app.on_frames(frames[:100])
    assert app.tracker.get("ROI1") is not None

    sub = store.list_subscribers()[0]
    sub.lat, sub.lon = -33.9, 151.2   # watched location moved across the planet
    store.update_subscriber(sub)
    app.reload_subscribers()

    assert app.tracker.get("ROI1") is None
    assert store.get_flight("ROI1", frames[0].dt.date())["state"] == "LANDED"
    assert store.get_landing("ROI1", frames[0].dt.date()) is None
    assert sink.sent == []
    app.on_frames(frames[100:200])
    assert app.tracker.get("ROI1") is None


def test_flight_flying_out_of_roi_dropped_on_tick(store):
    # A tracked flight that drifts beyond the capture box is dropped by the
    # maintenance tick - flown away, not landed: no truth row, no alert.
    f = simulate_flight(serial="AWAY1", burst_alt=28000)
    frames = [parse_frame(m) for m in f.frames]
    store.add_subscriber(Subscriber(
        name="alice", lat=frames[0].lat, lon=frames[0].lon, radius_km=1.0,
        ntfy_server="https://ntfy.sh", ntfy_topic="alice", ntfy_token_ref="NTFY"))
    sink = FakeNtfySink()
    cfg = fast_ensemble_cfg()
    cfg.roi.capture_margin_km = 5.0   # tiny box: the simulated drift exits it
    app = App(cfg, store=store, sink=sink)

    app.on_frames(frames[:900])       # ~10 m/s eastward drift → well outside
    assert app.tracker.get("AWAY1") is not None
    app.tick(now=app.tracker.get("AWAY1").last_seen)

    assert app.tracker.get("AWAY1") is None
    assert store.get_landing("AWAY1", frames[0].dt.date()) is None
    assert sink.sent == []
    app.on_frames(frames[900:1000])   # still outside: stays gated out
    assert app.tracker.get("AWAY1") is None


def test_descent_predictions_throttled_not_per_frame(store):
    # ~1 Hz descent telemetry must NOT produce ~1 Hz predictions - at most one
    # per descent_predict_seconds of sonde time (plus the immediate burst one).
    f = simulate_flight(serial="THR1", burst_alt=24000)
    app, _ = _app_with_sub(store, f.land_lat, f.land_lon, radius=40.0)
    frames = [parse_frame(m) for m in f.frames]
    app.on_frames(frames)
    day = frames[-1].dt.date()

    preds = store.predictions_for("THR1", day)
    assert preds  # the flight was predicted...
    descent_frames = sum(1 for fr in frames if fr.alt < 24000 and frames[0].alt < fr.alt)
    # ...but far less than once per frame: bounded by sonde-time / throttle (+1
    # for the burst-transition prediction, +1 for boundary slack)
    duration = frames[-1].t - frames[0].t
    assert len(preds) <= duration / app.cfg.predict.descent_predict_seconds + 2
    assert len(preds) >= 5
    # the burst transition itself predicted immediately (alt near burst alt)
    assert preds[0]["alt_at_pred"] > 22000


def test_inbound_only_once_across_many_frames(store):
    f = simulate_flight(serial="ONCE1", burst_alt=26000)
    app, sink = _app_with_sub(store, f.land_lat, f.land_lon, radius=50.0)
    app.on_frames([parse_frame(m) for m in f.frames])
    inbound = [m for m in sink.sent if m.kind == "INBOUND"]
    assert len(inbound) == 1   # de-duped despite hundreds of descent predictions


def test_gfs_downloader_thread_gated_off_by_default(store):
    app, _ = _app_with_sub(store, 45.0, 7.0)
    # GFS disabled by default → no in-app downloader thread
    assert app.start_gfs_downloader() is False
    assert app._gfs_thread is None


def test_gfs_downloader_thread_runs_in_process(store, monkeypatch, tmp_path):
    # The test is about the timer-thread lifecycle, not downloading: poison
    # herbie so download_gfs_cycle no-ops instantly even where herbie IS
    # installed (otherwise the first pass does real network/file work and
    # outlives the join below).
    import sys
    monkeypatch.setitem(sys.modules, "herbie", None)
    cfg = Config()
    cfg.gfs.enabled = True
    cfg.gfs.download_in_process = True
    cfg.gfs.path = str(tmp_path / "gfs")
    store.add_subscriber(Subscriber(
        name="a", lat=45.0, lon=7.0, radius_km=30,
        ntfy_server="https://ntfy.sh", ntfy_topic="a"))
    app = App(cfg, store=store, sink=FakeNtfySink())
    try:
        assert app.start_gfs_downloader() is True
        assert app._gfs_thread is not None and app._gfs_thread.is_alive()
        # starting again is a no-op while already running
        assert app.start_gfs_downloader() is False
    finally:
        app.stop_gfs_downloader()
        app._gfs_thread.join(timeout=3)
    assert not app._gfs_thread.is_alive()


def test_dem_downloader_gated_off_when_disabled(store):
    cfg = Config()
    cfg.dem.enabled = False
    app = App(cfg, store=store, sink=FakeNtfySink())
    assert app.start_dem_downloader() is False
    assert app._dem_thread is None
    # enabled but opted out of in-process downloads → also no thread
    cfg2 = Config()
    cfg2.dem.enabled = True
    cfg2.dem.download_in_process = False
    app2 = App(cfg2, store=store, sink=FakeNtfySink())
    assert app2.start_dem_downloader() is False


def test_dem_downloader_thread_runs_in_process(store, monkeypatch, tmp_path):
    # Lifecycle test, not a download test: stub the tile fetch so the first
    # pass touches neither the network nor rasterio.
    import tallyho.app as app_mod
    monkeypatch.setattr(app_mod, "download_dem_tiles", lambda *a, **k: [])
    cfg = Config()
    cfg.dem.enabled = True
    cfg.dem.download_in_process = True
    cfg.dem.path = str(tmp_path / "dem")
    store.add_subscriber(Subscriber(
        name="a", lat=45.0, lon=7.0, radius_km=30,
        ntfy_server="https://ntfy.sh", ntfy_topic="a"))
    app = App(cfg, store=store, sink=FakeNtfySink())
    try:
        assert app.start_dem_downloader() is True
        assert app._dem_thread is not None and app._dem_thread.is_alive()
        # starting again is a no-op while already running
        assert app.start_dem_downloader() is False
    finally:
        app.stop_gfs_downloader()   # shared stop event ends all timer threads
        app._dem_thread.join(timeout=3)
    assert not app._dem_thread.is_alive()


def test_dem_download_pass_reloads_ground_model(store, monkeypatch, tmp_path):
    # When a pass downloads tiles, the app rebuilds the ground model so the
    # tracker/predictor (which captured ground_fn at init) see real terrain.
    import tallyho.app as app_mod
    cfg = Config()
    cfg.dem.path = str(tmp_path / "dem")
    cfg.dem.download_check_seconds = 3600.0
    store.add_subscriber(Subscriber(
        name="a", lat=45.0, lon=7.0, radius_km=30,
        ntfy_server="https://ntfy.sh", ntfy_topic="a"))
    app = App(cfg, store=store, sink=FakeNtfySink())

    downloads = iter([["Copernicus_DSM_COG_10_N45_00_E007_00_DEM"], []])

    def fake_download(*a, **k):
        # Stop after this pass - exactly one per loop call. Must go through the
        # public stop (not a raw _gfs_stop.set()): it also sets the kick events
        # the loop now sleeps on, so the wait wakes instead of running out the
        # download_check_seconds cadence.
        app.stop_gfs_downloader()
        return next(downloads)

    monkeypatch.setattr(app_mod, "download_dem_tiles", fake_download)
    reloads = []
    monkeypatch.setattr(app.ground_fn, "reload", lambda: reloads.append(1))
    app._dem_loop()
    assert reloads == [1]   # new tiles → reload
    app._gfs_stop.clear()
    app._dem_loop()
    assert reloads == [1]   # nothing new → no reload


def test_web_server_gated_off_when_disabled(store):
    cfg = Config()
    cfg.web.enabled = False
    app = App(cfg, store=store, sink=FakeNtfySink())
    assert app.start_web_server() is False
    assert app._web_thread is None


def test_web_server_runs_in_process(store):
    pytest.importorskip("fastapi")   # in-app dashboard needs the `api` extra
    pytest.importorskip("uvicorn")
    cfg = Config()
    cfg.web.enabled = True
    cfg.web.port = 0   # let the OS pick a free port (no fixed-port collision)
    app = App(cfg, store=store, sink=FakeNtfySink())
    try:
        assert app.start_web_server() is True
        assert app._web_thread is not None and app._web_thread.is_alive()
        # starting again is a no-op while already running
        assert app.start_web_server() is False
    finally:
        app.stop_web_server()
        app._web_thread.join(timeout=3)


def test_landing_recorded_on_telemetry(store):
    from windfall.geo import haversine_km

    f = simulate_flight(serial="LAND1", burst_alt=27000)
    app, _ = _app_with_sub(store, f.land_lat, f.land_lon, radius=40.0)
    frames = [parse_frame(m) for m in f.frames]
    app.on_frames(frames)
    day = frames[-1].dt.date()

    lnd = store.get_landing("LAND1", day)
    assert lnd is not None
    assert lnd["detected_by"] == "telemetry"
    # recorded landing sits on the true landing (last telemetry ≈ touchdown)
    assert haversine_km(lnd["land_lat"], lnd["land_lon"], f.land_lat, f.land_lon) < 1.0


def test_landing_recorded_on_timeout(store):
    # Feed only through descent (no near-ground frame), then let the timeout
    # sweep declare LANDED and record the last-known position as truth.
    f = simulate_flight(serial="TOUT1", burst_alt=20000)
    app, _ = _app_with_sub(store, f.land_lat, f.land_lon, radius=40.0)
    # bare timeout sweep: with backfill on, a silent flight is first held for
    # a history-recovery attempt (that flow is covered in test_backfill.py)
    app.cfg.ingest.backfill_enabled = False
    frames = [parse_frame(m) for m in f.frames]
    # Drop the final near-ground frames so the tracker never sees touchdown
    # directly, but leave it low enough (<2 km) to be inside the timeout band.
    descent_frames = [fr for fr in frames if fr.alt > 1000]
    app.on_frames(descent_frames)
    day = descent_frames[-1].dt.date()
    assert store.get_landing("TOUT1", day) is None     # not landed yet

    # advance well past the landed timeout → timeout sweep marks it LANDED
    app.tick(now=descent_frames[-1].dt + timedelta(seconds=10_000))
    lnd = store.get_landing("TOUT1", day)
    assert lnd is not None and lnd["detected_by"] == "timeout"


def test_timeout_landing_retracted_when_sonde_still_falling(store):
    # A timeout landing is provisional. When frames then arrive well below the
    # declared landing altitude (the silence was a reception gap), the
    # provisional truth row and LANDED alert are retracted, the descent
    # resumes, and the real landing re-records and re-alerts at the corrected
    # position (regression: the LANDED husk used to swallow the late frames).
    f = simulate_flight(serial="RELAND1", burst_alt=20000)
    app, sink = _app_with_sub(store, f.land_lat, f.land_lon, radius=40.0)
    app.cfg.ingest.backfill_enabled = False
    frames = [parse_frame(m) for m in f.frames]
    for i, fr in enumerate(frames):
        app.process_frame(fr)
        fl = app.tracker.get("RELAND1")
        if fl is not None and fl.state == FlightState.DESCENT and fr.alt < 1000:
            break
    day = fr.dt.date()
    app.tick(now=fr.dt + timedelta(seconds=app.cfg.tracker.landed_timeout_seconds + 60))
    lnd = store.get_landing("RELAND1", day)
    assert lnd is not None and lnd["detected_by"] == "timeout"
    assert sum(m.kind == "LANDED" for m in sink.sent) == 1

    # reception returns: the sonde is still falling - feed the real descent tail
    app.on_frames(frames[i + 1:])
    lnd2 = store.get_landing("RELAND1", day)
    assert lnd2 is not None and lnd2["detected_by"] == "telemetry"
    assert lnd2["land_alt"] < lnd["land_alt"]
    # the stale LANDED alert row was retracted, so the corrected one re-sent
    assert sum(m.kind == "LANDED" for m in sink.sent) == 2


def test_timeout_landing_refined_by_late_ground_pings(store):
    # A timeout-landed sonde keeps pinging from the ground; those fixes are
    # better landing truth than the last frame heard before the silence. Fixes
    # that meaningfully move (or drop) refresh the recorded landing - without
    # reopening the flight or re-alerting. Fixes within GPS wander change nothing.
    from windfall.models import Frame

    f = simulate_flight(serial="REFINE1", burst_alt=20000)
    app, sink = _app_with_sub(store, f.land_lat, f.land_lon, radius=40.0)
    app.cfg.ingest.backfill_enabled = False
    frames = [parse_frame(m) for m in f.frames]
    for fr in frames:
        app.process_frame(fr)
        fl = app.tracker.get("REFINE1")
        if fl is not None and fl.state == FlightState.DESCENT and fr.alt < 1000:
            break
    day = fr.dt.date()
    app.tick(now=fr.dt + timedelta(seconds=app.cfg.tracker.landed_timeout_seconds + 60))
    lnd = store.get_landing("REFINE1", day)
    assert lnd is not None and lnd["detected_by"] == "timeout"

    lat, lon, t0 = fl.last_lat, fl.last_lon, fl.last_seen
    move = app.cfg.tracker.landing_refine_move_m
    drop = app.cfg.tracker.landing_refine_alt_m

    def ping(alt, secs, dlat=0.0):
        dt = t0 + timedelta(seconds=secs)
        return Frame(serial="REFINE1", lat=lat + dlat, lon=lon, alt=alt,
                     t=dt.timestamp(), dt=dt, frame=int(secs), type="RS41")

    # within GPS wander of the recorded fix: the row must not churn
    app.process_frame(ping(lnd["land_alt"] - drop / 2, 30))
    assert store.get_landing("REFINE1", day) == lnd

    # clearly lower (still inside the redescent noise band → no resume):
    # the recorded landing follows the fresher fix
    app.process_frame(ping(lnd["land_alt"] - drop - 20, 60))
    lnd2 = store.get_landing("REFINE1", day)
    assert lnd2["land_alt"] == pytest.approx(lnd["land_alt"] - drop - 20)
    assert lnd2["landed_at"] == lnd["landed_at"]   # same landing, better fix
    assert lnd2["detected_by"] == "timeout"

    # moved horizontally past the threshold: position refreshes too
    dlat = (move * 3) / 111_000.0
    app.process_frame(ping(lnd2["land_alt"], 90, dlat=dlat))
    lnd3 = store.get_landing("REFINE1", day)
    assert lnd3["land_lat"] == pytest.approx(lat + dlat)

    # still a provisional mid-air "timeout" fix as far as scoring knows...
    assert lnd3["detected_by"] == "timeout"
    # ...until a ping arrives long after it must have landed: that fix is on
    # the ground, and the row becomes real landing truth without having moved
    app.process_frame(ping(lnd2["land_alt"], 20 * 60, dlat=dlat))
    lnd4 = store.get_landing("REFINE1", day)
    assert lnd4["detected_by"] == "ground"
    assert lnd4["land_lat"] == lnd3["land_lat"] and lnd4["landed_at"] == lnd["landed_at"]
    # and it stays "ground" through later wander-sized pings
    app.process_frame(ping(lnd2["land_alt"] - 1.0, 21 * 60, dlat=dlat))
    assert store.get_landing("REFINE1", day) == lnd4

    # still the same LANDED flight (no ghost, no resume), and no extra alert
    assert app.tracker.get("REFINE1").state == FlightState.LANDED
    assert sum(m.kind == "LANDED" for m in sink.sent) == 1


def test_predict_active_predicts_ascending_sonde(store):
    # An ascending sonde gets a pre-burst landing prediction + path on the sweep
    # (winds above the measured range must be available → GFS source wired).
    f = simulate_flight(serial="ASC1", burst_alt=30000)
    app, _ = _app_with_sub(store, 45.0, 7.0, radius=40.0, gfs_source=_static_gfs())
    frames = [parse_frame(m) for m in f.frames]
    ascent = [fr for fr in frames if fr.alt < 15000][:200]
    app.on_frames(ascent)
    fl = app.tracker.get("ASC1")
    assert fl.state.value == "ASCENT"

    n = app.predict_active()
    assert n == 1
    paths = store.latest_paths_for_active()
    assert len(paths) == 1 and paths[0]["serial"] == "ASC1"
    assert len(paths[0]["path"]) >= 2          # a real polyline, not a dot
    assert store.latest_prediction("ASC1", ascent[-1].dt.date()) is not None


def test_predict_active_gated_off(store):
    cfg = Config()
    cfg.predict.preburst_enabled = False
    f = simulate_flight(serial="ASC2", burst_alt=30000)
    store.add_subscriber(Subscriber(
        name="a", lat=45.0, lon=7.0, radius_km=40,
        ntfy_server="https://ntfy.sh", ntfy_topic="a"))
    app = App(cfg, store=store, sink=FakeNtfySink())
    frames = [parse_frame(m) for m in f.frames]
    app.on_frames([fr for fr in frames if fr.alt < 15000][:200])
    assert app.predict_active() == 0
    assert store.latest_paths_for_active() == []


def test_health(store):
    f = simulate_flight(serial="H1", burst_alt=20000)
    app, _ = _app_with_sub(store, f.land_lat, f.land_lon)
    frames = [parse_frame(m) for m in f.frames]
    app.on_frames(frames[:5])
    # last_frame_at is the frames' ARRIVAL wall-clock time, not frame.dt -
    # sonde clock skew (or one garbage future-dated frame) must not stretch
    # the health window past a real stall.
    assert app.last_frame_at is not None
    assert abs((datetime.now(timezone.utc) - app.last_frame_at).total_seconds()) < 5
    assert app.healthy()
    assert not app.healthy(now=app.last_frame_at + timedelta(seconds=10_000))


def test_health_counts_out_of_roi_stream_traffic(store, tmp_path):
    """Messages dropped by the ROI prefilter still count as stream activity,
    so health stays fresh while nothing is aloft in the ROI."""
    cfg = Config()
    cfg.health_file = str(tmp_path / "heartbeat")
    app = App(cfg, store=store, sink=FakeNtfySink())
    app.reload_subscribers()
    assert not app.healthy()
    app.write_heartbeat()                     # nothing heard yet: no file
    assert not (tmp_path / "heartbeat").exists()

    far = {"serial": "FAR1", "lat": -33.9, "lon": 151.2, "alt": 12000.0,
           "datetime": "2026-11-29T08:00:00Z"}
    assert not app.admit_raw(far)             # dropped by the ROI prefilter...
    assert app.last_frame_at is None          # ...never became a frame...
    assert app.healthy()                      # ...but the stream is alive
    app.write_heartbeat()
    assert heartbeat_age(cfg) < 5

    # the newer of the two stamps wins
    app.last_frame_at = datetime.now(timezone.utc) - timedelta(hours=3)
    assert app.healthy()
    app._last_message_at -= 10_000
    assert not app.healthy()


def test_roi_change_kicks_downloaders(store):
    """Adding the first location must wake the GFS/DEM downloader threads
    (which otherwise sleep out their cadence - 6 h for GFS) via the kick
    events their loops wait on."""
    app = App(Config(), store=store, sink=FakeNtfySink())
    # fresh install: no subscribers, no ROI, nothing to kick
    assert app._capture_box is None
    app._gfs_kick.clear(), app._dem_kick.clear()
    app.reload_subscribers()
    assert not app._gfs_kick.is_set() and not app._dem_kick.is_set()

    # first location appears → ROI exists → both downloaders kicked
    store.add_subscriber(Subscriber(
        name="a", lat=45.0, lon=7.0, radius_km=40,
        ntfy_server="https://ntfy.sh", ntfy_topic="a"))
    app.reload_subscribers()
    assert app._capture_box is not None
    assert app._gfs_kick.is_set() and app._dem_kick.is_set()

    # unchanged ROI on the next periodic reload → no kick
    app._gfs_kick.clear(), app._dem_kick.clear()
    app.reload_subscribers()
    assert not app._gfs_kick.is_set() and not app._dem_kick.is_set()


def test_landing_truth_requires_real_fall(store):
    # A "landing" whose fix sits just below the flight's apogee never saw a
    # real descent - e.g. GPS settling on the launch pad walked the tracker to
    # LANDED pre-launch (26004618, 2026-07-12). No truth row: a poisoned one
    # corrupts calibration and outlives rebuilds of the flight.
    from datetime import date

    from windfall.tracker import Flight

    app, _ = _app_with_sub(store, 39.1, -108.5)
    pad = Flight(serial="PAD1", launch_day=date(2026, 7, 12),
                 last_lat=39.12, last_lon=-108.52, last_alt=1460.0,
                 max_alt=1463.0)
    app._record_landing(pad, now=datetime.now(timezone.utc), detected_by="telemetry")
    assert store.get_landing("PAD1", pad.launch_day) is None

    real = Flight(serial="REAL1", launch_day=date(2026, 7, 12),
                  last_lat=39.4, last_lon=-109.3, last_alt=1800.0,
                  max_alt=34000.0)
    app._record_landing(real, now=datetime.now(timezone.utc), detected_by="telemetry")
    assert store.get_landing("REAL1", real.launch_day) is not None


# ---- prediction offload (PredictWorker) ------------------------------------

def _feed_until_descent(app, frames):
    """Feed frames until the tracker reports DESCENT; return the flight."""
    for fr in frames:
        app.process_frame(fr)
        fl = app.tracker.get(fr.serial)
        if fl is not None and fl.state == FlightState.DESCENT:
            return fl
    raise AssertionError("flight never entered DESCENT")


def test_predict_worker_queued_coalesces_and_prioritizes(store):
    # In queued (live) mode requests coalesce per flight+kind, and descent
    # requests compute before pre-burst ones - they gate alerts, the sweep is
    # informational.
    f = simulate_flight(serial="WRKD", burst_alt=24000)
    app, _ = _app_with_sub(store, f.land_lat, f.land_lon, radius=40.0,
                           gfs_source=_static_gfs())
    asc = simulate_flight(serial="WRKA", burst_alt=30000)
    app.on_frames([parse_frame(m) for m in asc.frames][:200])   # stays ASCENT
    fl = _feed_until_descent(app, [parse_frame(m) for m in f.frames])
    app._predict.drain()               # discard the synchronous-mode results

    app._predict._running = True       # queued mode, without the real thread
    assert app.predict_active() == 0   # requests queued, nothing computed yet
    app._predict.request(fl, "descent")
    app._predict.request(fl, "descent")   # coalesces with the one above
    assert app._predict.run_pending() == 2   # 1 descent + 1 pre-burst
    results = app._predict.drain()
    assert [(r[0], r[2]) for r in results] == [
        ("WRKD", "descent"), ("WRKA", "preburst")]


def test_predict_worker_queued_pipeline_matches_sync(store):
    # Drive a whole flight with the worker in queued mode, draining the way
    # the live loop does: same persisted predictions + alerts as inline.
    f = simulate_flight(serial="WRKQ", burst_alt=24000)
    app, sink = _app_with_sub(store, f.land_lat, f.land_lon, radius=40.0)
    app._predict._running = True
    frames = [parse_frame(m) for m in f.frames]
    for i, fr in enumerate(frames):
        app.process_frame(fr)
        if i % 50 == 0:
            app._predict.run_pending()
            app.apply_predictions()
    app._predict.run_pending()
    app.apply_predictions()

    assert store.latest_prediction("WRKQ", frames[-1].dt.date()) is not None
    titles = [m.title for m in sink.sent]
    assert any(m.kind == "INBOUND" for m in sink.sent), titles
    assert any(m.kind == "LANDED" for m in sink.sent), titles


def test_predict_worker_stale_result_for_landed_flight_dropped(store):
    # The flight lands while its prediction request sits in the queue: the
    # late result must be discarded - no prediction row newer than the
    # landing, no inbound alert off a stale snapshot.
    f = simulate_flight(serial="WRKS", burst_alt=24000)
    app, sink = _app_with_sub(store, f.land_lat, f.land_lon, radius=40.0)
    app._predict._running = True
    frames = [parse_frame(m) for m in f.frames]
    app.on_frames(frames)              # requests queue up; the flight lands
    app._predict.run_pending()
    assert app.apply_predictions() == 0
    assert store.predictions_for("WRKS", frames[-1].dt.date()) == []
    assert not any(m.kind == "INBOUND" for m in sink.sent)
    assert any(m.kind == "LANDED" for m in sink.sent)   # landing unaffected


def test_predict_worker_thread_computes_and_stops(store):
    # The real worker thread: a burst-transition request computes off-thread
    # and lands in the store via the consumer-side drain.
    import time as _time

    f = simulate_flight(serial="WRKT", burst_alt=24000)
    app, _ = _app_with_sub(store, f.land_lat, f.land_lon, radius=40.0)
    frames = [parse_frame(m) for m in f.frames]
    try:
        assert app._predict.start() is True
        assert app._predict.start() is False   # already running
        fl = _feed_until_descent(app, frames)
        deadline = _time.monotonic() + 10.0
        while _time.monotonic() < deadline:
            app.apply_predictions()
            if store.latest_prediction("WRKT", fl.launch_day) is not None:
                break
            _time.sleep(0.01)
        assert store.latest_prediction("WRKT", fl.launch_day) is not None
    finally:
        app._predict.stop()
        for t in app._predict._threads:
            t.join(timeout=5.0)
        assert not any(t.is_alive() for t in app._predict._threads)


class _FakeFlight:
    """The minimal surface PredictWorker touches on a flight."""

    def __init__(self, serial):
        self.serial = serial
        self.launch_day = date(2026, 7, 18)

    def snapshot(self):
        return self


def test_predict_worker_pool_parallel_across_flights():
    # Two workers, two flights: both predictions run simultaneously - the pool
    # spreads different flights across threads instead of queuing them behind
    # one busy worker. The barrier only opens when both are inside predict_fn.
    import threading as _threading
    import time as _time

    from tallyho.predict_worker import PredictWorker

    both_inside = _threading.Barrier(2, timeout=5.0)

    def fn(snap, now=None):
        both_inside.wait()
        return ("pred", snap.serial)

    w = PredictWorker(fn)
    try:
        assert w.start(2) is True
        w.request(_FakeFlight("PAR1"), "descent")
        w.request(_FakeFlight("PAR2"), "descent")
        got = []
        deadline = _time.monotonic() + 5.0
        while _time.monotonic() < deadline and len(got) < 2:
            got += w.drain()
            _time.sleep(0.01)
        assert {r[0] for r in got} == {"PAR1", "PAR2"}
    finally:
        w.stop()


def test_flight_snapshot_pickles_for_process_mode(store):
    # Process mode ships snapshots between interpreters: everything on a
    # late-flight snapshot must survive pickling once the gfs_fill closure is
    # stripped (PredictWorker._compute strips it before submitting).
    import pickle

    f = simulate_flight(serial="PCKL", burst_alt=24000)
    app, _ = _app_with_sub(store, f.land_lat, f.land_lon, radius=40.0,
                           gfs_source=_static_gfs())
    fl = _feed_until_descent(app, [parse_frame(m) for m in f.frames])
    snap = fl.snapshot()
    snap.profile.gfs_fill = None
    clone = pickle.loads(pickle.dumps(snap))
    assert clone.serial == fl.serial and clone.state == fl.state
    assert not clone.profile.is_empty()
    assert len(clone.descent_samples) == len(fl.descent_samples)


def test_predict_worker_process_pool_computes(store, tmp_path):
    # predict.pool = "processes", end to end: the snapshot pickles over to a
    # spawned worker, a full Predictor is built there from the pickled Config
    # (own store/DEM/wind wiring), and the Prediction pickles back.
    import time as _time

    from tallyho.predict_worker import PredictWorker

    f = simulate_flight(serial="PRCP", burst_alt=24000)
    app, _ = _app_with_sub(store, f.land_lat, f.land_lon, radius=40.0)
    fl = _feed_until_descent(app, [parse_frame(m) for m in f.frames])

    cfg = fast_ensemble_cfg()
    cfg.db_path = str(tmp_path / "proc.db")   # the worker opens its own store
    cfg.dem.enabled = False                   # no disk scans in the worker
    cfg.gfs.enabled = False
    cfg.hrrr.enabled = False

    w = PredictWorker(lambda snap, now=None: None)   # fn unused in process mode
    got = []
    try:
        assert w.start(2, proc_cfg=cfg) is True
        w.request(fl, "descent")
        deadline = _time.monotonic() + 60.0
        while _time.monotonic() < deadline and not got:
            got = w.drain()
            _time.sleep(0.05)
    finally:
        w.stop()
    assert got, "process-pool prediction never completed"
    serial, _day, kind, pred = got[0]
    assert (serial, kind) == ("PRCP", "descent")
    assert pred.land_lat is not None and pred.land_eta is not None


def test_predict_worker_pool_serializes_same_flight():
    # One flight's requests never compute concurrently even across a pool
    # (results must apply in request order, and the predictor's per-flight
    # ensemble cache assumes it), and a request deferred behind its computing
    # flight is picked up when the worker finishes - not dropped.
    import threading as _threading
    import time as _time

    from tallyho.predict_worker import PredictWorker

    release = _threading.Event()
    lock = _threading.Lock()
    state = {"active": 0, "max_active": 0}

    def fn(snap, now=None):
        with lock:
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
        release.wait(5.0)
        with lock:
            state["active"] -= 1
        return ("pred", snap.serial)

    w = PredictWorker(fn)
    try:
        assert w.start(2) is True
        w.request(_FakeFlight("SER1"), "descent")
        deadline = _time.monotonic() + 5.0
        while _time.monotonic() < deadline and state["active"] == 0:
            _time.sleep(0.01)
        assert state["active"] == 1        # first request is computing
        w.request(_FakeFlight("SER1"), "preburst")
        _time.sleep(0.2)                   # window for a second worker to (wrongly) claim it
        assert state["max_active"] == 1
        release.set()
        got = []
        deadline = _time.monotonic() + 5.0
        while _time.monotonic() < deadline and len(got) < 2:
            got += w.drain()
            _time.sleep(0.01)
        assert [(r[0], r[2]) for r in got] == [
            ("SER1", "descent"), ("SER1", "preburst")]
        assert state["max_active"] == 1
    finally:
        release.set()
        w.stop()


def test_drain_burst_coalesces_writes(store):
    from tallyho.ingest import DropOldestQueue, TelemetryProcessor

    f = simulate_flight(serial="BURST1", burst_alt=28000)
    app, _ = _app_with_sub(store, f.land_lat, f.land_lon)
    pings = []
    store.on_change = pings.append
    q = DropOldestQueue(maxsize=10_000)
    for m in f.frames[:200]:
        q.put(m)
    proc = TelemetryProcessor(app.cfg.ingest, on_frames=app.on_frames)

    assert app._drain_burst(proc, q, timeout=0.01) == 200
    # frames landed in the tracker and were committed at coalesce exit...
    day = parse_frame(f.frames[0]).dt.date()
    assert app.tracker.get("BURST1") is not None
    assert store.get_flight("BURST1", day) is not None
    # ...with ONE change ping for the whole burst, not one per frame
    assert pings.count("flights") == 1
    # an empty queue is a no-op burst
    assert app._drain_burst(proc, q, timeout=0.01) == 0


def test_tracked_serials_snapshot_follows_tracker(store):
    from tallyho.ingest import raw_in_scope

    f = simulate_flight(serial="SNAP1", burst_alt=28000)
    app, _ = _app_with_sub(store, f.land_lat, f.land_lon)
    assert "SNAP1" not in app._tracked_serials
    frames = [parse_frame(m) for m in f.frames]
    app.on_frames(frames[:50])
    assert "SNAP1" in app._tracked_serials
    # gate semantics: a tracked flight passes even from outside the box
    assert raw_in_scope({"serial": "SNAP1", "lat": -60.0, "lon": 100.0},
                        app._capture_box, app._tracked_serials)
    # full flight, then long silence: the LANDED husk is evicted from the
    # tracker and the MQTT-gate snapshot follows on the same tick
    app.on_frames(frames[50:])
    app.tick(now=frames[-1].dt
             + timedelta(seconds=app.cfg.tracker.stale_flight_seconds + 1))
    assert "SNAP1" not in app._tracked_serials


# ---- robustness: one bad frame, retention, stream clock, heartbeat ----------
def test_one_failing_frame_does_not_stop_the_batch(store, monkeypatch, caplog):
    """An exception while processing one frame (a bug, a corrupt DEM tile, a
    store error) costs that frame - unguarded it unwound run() and crash-looped
    the restarted container on the same flight."""
    import logging

    f = simulate_flight(serial="ISO1", burst_alt=20000)
    app, _ = _app_with_sub(store, f.land_lat, f.land_lon)
    frames = [parse_frame(m) for m in f.frames]
    real = app.process_frame
    bad_t = frames[5].t

    def flaky(frame):
        if frame.t == bad_t:
            raise RuntimeError("corrupt tile")
        return real(frame)

    monkeypatch.setattr(app, "process_frame", flaky)
    with caplog.at_level(logging.ERROR):
        app.on_frames(frames[:50])
    assert app.tracker.get("ISO1").last_seen == frames[49].dt
    assert any("frame processing failed" in r.getMessage() for r in caplog.records)


def test_retention_prunes_old_flights_at_most_hourly(store):
    from tallyho.models import Prediction, PredictionSource

    app, _ = _app_with_sub(store, 45.0, 7.0)
    old = datetime(2026, 1, 1, tzinfo=timezone.utc)
    store.upsert_flight({"serial": "OLD", "launch_day": "2026-01-01",
                         "state": "LANDED", "last_seen": old.isoformat()})
    store.save_prediction(Prediction(
        serial="OLD", launch_day=date(2026, 1, 1), predicted_at=old, land_lat=45.0,
        land_lon=7.0, land_eta=old, source=PredictionSource.MEASURED,
        uncertainty_radius_km=1.0))
    now = old + timedelta(days=100)
    assert app.apply_retention(now) == 0                 # 0 days = keep forever
    app.cfg.history_retention_days = 30
    assert app.apply_retention(now) == 1
    assert store.predictions_for("OLD", date(2026, 1, 1)) == []
    assert store.get_flight("OLD", date(2026, 1, 1)) is not None
    assert app.apply_retention(now) == 0                 # not again within the hour


def test_stream_clock_is_median_last_seen_capped_at_now(store):
    app, _ = _app_with_sub(store, 45.0, 7.0)
    assert app._stream_clock() is None
    f = simulate_flight(serial="CLK1", burst_alt=20000)
    frames = [parse_frame(m) for m in f.frames]
    app.on_frames(frames[:30])
    assert app._stream_clock() == frames[29].dt          # one flight: its own time


def test_heartbeat_write_is_atomic(store, tmp_path):
    cfg = fast_ensemble_cfg()
    cfg.health_file = str(tmp_path / "hb" / "heartbeat")
    app = App(cfg, store=store, sink=FakeNtfySink())
    app.last_frame_at = datetime.now(timezone.utc)
    app.write_heartbeat()
    assert heartbeat_age(cfg) is not None and heartbeat_age(cfg) < 5
    assert sorted(p.name for p in (tmp_path / "hb").iterdir()) == ["heartbeat"]


def test_default_sink_is_inline_until_run_starts_it(store):
    from tallyho.notify import QueuedNtfySink

    app = App(fast_ensemble_cfg(), store=store)
    assert isinstance(app._sender, QueuedNtfySink)
    assert app._sender._thread is None                   # tests/replay: synchronous


def test_broken_process_pool_is_replaced(monkeypatch):
    """A pool worker killed (OOM) breaks a ProcessPoolExecutor for good; the
    worker must swap in a fresh pool instead of failing every prediction."""
    from concurrent.futures.process import BrokenProcessPool
    from types import SimpleNamespace

    from tallyho.predict_worker import PredictWorker

    class Broken:
        down = False

        def submit(self, *a, **k):
            raise BrokenProcessPool("a worker died")

        def shutdown(self, **k):
            self.down = True

    w = PredictWorker(lambda snap, now=None: None)
    broken = Broken()
    w._executor, w._pool_args = broken, (1, None)
    fresh = object()
    monkeypatch.setattr(w, "_new_executor", lambda: fresh)
    snap = SimpleNamespace(profile=SimpleNamespace(gfs_fill=None), serial="S")
    with pytest.raises(RuntimeError):
        w._compute(snap, None)
    assert w._executor is fresh and broken.down and w.pool_rebuilds == 1
    w._replace_broken(broken)          # a second dispatcher seeing the old pool: no-op
    assert w.pool_rebuilds == 1


# ---- AIRBORNE: an outlook launch a location was warned about goes up ---------

def _warned_outlook(store, sub_id, launch, site=(45.0, 7.0), name="Testville"):
    """The OUTLOOK alert row a digest leaves behind for one launch."""
    from tallyho.outlook import outlook_serial
    store.record_alert(sub_id, outlook_serial("94120", launch), launch.date(),
                       AlertType.OUTLOOK, 20.0, 45.1, 7.1, launch, delivery="sent",
                       detail={"site_id": "94120", "site_name": name,
                               "site_lat": site[0], "site_lon": site[1],
                               "launch_time": launch.isoformat(), "p": 0.6})


@pytest.mark.parametrize("with_gfs", [True, False])
def test_airborne_alert_once_when_the_warned_launch_goes_up(store, with_gfs):
    """First heard on the pad at the outlook site within the launch window:
    one AIRBORNE push (via the first pre-burst prediction, or - without
    one - the 10-minute fallback), on the flight's sequence id."""
    f = simulate_flight(serial="AIR1", burst_alt=28000)
    app, sink = _app_with_sub(store, f.land_lat, f.land_lon, radius=40.0,
                              gfs_source=_static_gfs() if with_gfs else None)
    sub = store.list_subscribers()[0]
    frames = [parse_frame(m) for m in f.frames]
    _warned_outlook(store, sub.id, frames[0].dt + timedelta(minutes=20))
    app.on_frames(frames)
    air = [m for m in sink.sent if m.kind == "AIRBORNE"]
    assert len(air) == 1, [m.title for m in sink.sent]
    assert air[0].title == "Testville launch is up · forecast gave 60% near alice"
    later = [m for m in sink.sent if m.kind in ("INBOUND", "LANDED")]
    assert later and all(m.sequence_id == air[0].sequence_id for m in later)


def test_no_airborne_without_a_matching_outlook_alert(store):
    f = simulate_flight(serial="AIR2", burst_alt=28000)
    app, sink = _app_with_sub(store, f.land_lat, f.land_lon, radius=40.0,
                              gfs_source=_static_gfs())
    sub = store.list_subscribers()[0]
    frames = [parse_frame(m) for m in f.frames]
    # warned about a launch from a site 80 km away
    _warned_outlook(store, sub.id, frames[0].dt, site=(45.7, 7.0))
    app.on_frames(frames)
    assert not any(m.kind == "AIRBORNE" for m in sink.sent)
