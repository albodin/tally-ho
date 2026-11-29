"""History backfill - fetch plumbing, first-detection and silence-recovery
flight rebuilds.

All offline: the SondeHub fetch is injected (``App(backfill_fetch_fn=...)``)
and driven synchronously via ``HistoryFetcher.run_pending()``.
"""

import threading
import time
from datetime import datetime, timedelta, timezone

import pytest

from tallyho.app import App
from tallyho.backfill import HistoryFetcher, merge_history
from tallyho.config import IngestConfig
from tallyho.models import AlertType, Subscriber
from tallyho.notify import FakeNtfySink
from tallyho.store import Store
from windfall.geo import haversine_km
from windfall.telemetry import parse_frame
from tests.conftest import fast_ensemble_cfg, simulate_flight


@pytest.fixture
def store():
    s = Store(":memory:")
    yield s
    s.close()


def _app(store, sub_lat, sub_lon, fetch_fn, radius=40.0, cfg=None):
    store.add_subscriber(Subscriber(
        name="alice", lat=sub_lat, lon=sub_lon, radius_km=radius,
        ntfy_server="https://ntfy.sh", ntfy_topic="alice", ntfy_token_ref="NTFY"))
    sink = FakeNtfySink()
    app = App(cfg or fast_ensemble_cfg(), store=store, sink=sink,
              backfill_fetch_fn=fetch_fn)
    return app, sink


def _burst_index(frames):
    return max(range(len(frames)), key=lambda i: frames[i].alt)


# ---- merge_history ----------------------------------------------------------

def test_merge_history_parses_sorts_dedups_and_filters(flight):
    raw = list(flight.frames[:10])
    raw.reverse()                                   # arrives unordered
    raw.append(dict(flight.frames[3]))              # duplicate timestamp
    raw.append({"serial": "S1234567"})              # unparseable (no fix)
    raw.append(dict(flight.frames[4], serial="OTHER"))   # someone else's frame
    merged = merge_history(raw, [], "S1234567")
    want = [parse_frame(m) for m in flight.frames[:10]]
    assert [f.t for f in merged] == [f.t for f in want]
    assert all(f.serial == "S1234567" for f in merged)


def test_merge_history_splices_only_newer_live_frames(flight):
    frames = [parse_frame(m) for m in flight.frames]
    live = frames[8:14]                       # overlaps the history tail
    merged = merge_history(flight.frames[:10], live, "S1234567")
    assert [f.t for f in merged] == [f.t for f in frames[:14]]
    # no history at all → the live frames stand alone
    assert [f.t for f in merge_history(None, live, "S1234567")] == \
        [f.t for f in live]


def test_merge_history_cuts_at_a_long_silence(flight):
    """A reused serial: SondeHub hands back an old flight months earlier along
    with today's. Only the trailing run after the last long silence survives,
    so the old ascent/burst can't make today's climbing sonde look like it is
    descending."""
    old = [dict(m) for m in flight.frames[:20]]
    months = 120 * 86400
    for m in old:   # the same frames, shifted four months back
        t = datetime.fromisoformat(m["datetime"].replace("Z", "+00:00")) \
            - timedelta(seconds=months)
        m["datetime"] = t.isoformat().replace("+00:00", "Z")
    today = flight.frames[:20]
    merged = merge_history(old + today, [], "S1234567",
                           max_gap_seconds=6 * 3600)
    want = [parse_frame(m) for m in today]
    assert [f.t for f in merged] == [f.t for f in want]
    # no limit (or a gap shorter than the silence) keeps everything
    assert len(merge_history(old + today, [], "S1234567")) == 40
    # a live tail after a long silence stands alone too
    live = [parse_frame(m) for m in today[10:]]
    assert [f.t for f in merge_history(old, live, "S1234567",
                                       max_gap_seconds=6 * 3600)] == \
        [f.t for f in live]


# ---- HistoryFetcher ---------------------------------------------------------

def test_fetcher_dedups_pending_and_releases_on_drain():
    calls = []

    def fetch(serial, timeout=None):
        calls.append((serial, timeout))
        return [{"serial": serial}]

    cfg = IngestConfig()
    cfg.backfill_timeout_seconds = 7.0
    hf = HistoryFetcher(cfg, fetch_fn=fetch)
    assert hf.request("AAA") is True
    assert hf.request("AAA") is False          # already pending
    assert hf.run_pending() == 1
    assert calls == [("AAA", 7.0)]             # timeout knob reaches the fetch
    assert hf.drain() == [("AAA", [{"serial": "AAA"}])]
    assert hf.drain() == []
    assert hf.request("AAA") is True           # drained → requestable again


def test_fetcher_failures_and_empty_yield_none():
    def boom(serial, timeout=None):
        raise OSError("network down")

    hf = HistoryFetcher(IngestConfig(), fetch_fn=boom)
    hf.request("BAD")
    hf.run_pending()
    assert hf.drain() == [("BAD", None)]

    hf = HistoryFetcher(IngestConfig(), fetch_fn=lambda s, timeout=None: [])
    hf.request("EMPTY")
    hf.run_pending()
    assert hf.drain() == [("EMPTY", None)]


def test_fetcher_worker_thread_lifecycle():
    fetched = threading.Event()

    def fetch(serial, timeout=None):
        fetched.set()
        return [{"serial": serial}]

    hf = HistoryFetcher(IngestConfig(), fetch_fn=fetch)
    try:
        assert hf.start() is True
        assert hf.start() is False             # already running
        assert hf.request("AAA") is True
        assert fetched.wait(2.0)
        deadline = time.monotonic() + 2.0
        results = hf.drain()
        while not results and time.monotonic() < deadline:
            time.sleep(0.01)
            results = hf.drain()
        assert results == [("AAA", [{"serial": "AAA"}])]
    finally:
        hf.stop()
        hf._thread.join(timeout=3.0)
    assert not hf._thread.is_alive()


# ---- App-level rebuilds -----------------------------------------------------

def test_midair_first_detection_rebuilds_flight_from_history(store):
    f = simulate_flight(serial="MID1", burst_alt=20000)
    frames = [parse_frame(m) for m in f.frames]
    k = next(i for i, fr in enumerate(frames) if fr.alt > 8000)
    # history the archive knows: everything up to shortly after first hearing
    history = f.frames[:k + 2]
    calls = []

    def fetch(serial, timeout=None):
        calls.append(serial)
        return history

    app, _ = _app(store, f.land_lat, f.land_lon, fetch)
    app.on_frames(frames[k:k + 30])            # first heard at ~8 km
    before = app.tracker.get("MID1")
    assert before is not None and before.launch_lat is None
    assert calls == []                         # fetch runs on the worker...
    app._backfill.run_pending()                # ...driven inline here
    assert calls == ["MID1"]

    assert app.apply_backfills() == 1
    fl = app.tracker.get("MID1")
    assert fl is not before                    # rebuilt, not patched
    # the rebuilt flight knows its real launch and full ascent
    assert fl.launch_lat == pytest.approx(f.launch_lat, abs=0.01)
    assert fl.first_seen == frames[0].dt
    assert fl.profile.n_bins > before.profile.n_bins
    # live frames newer than the history tail were spliced back in
    assert fl.last_t == frames[k + 29].t
    row = store.get_flight("MID1", frames[0].dt.date())
    assert row is not None and row["launch_lat"] is not None


def test_backfill_not_requested_when_launch_heard(store):
    f = simulate_flight(serial="GND1", burst_alt=20000)
    frames = [parse_frame(m) for m in f.frames]
    calls = []
    app, _ = _app(store, f.land_lat, f.land_lon,
                  lambda s, timeout=None: calls.append(s))
    app.on_frames(frames[:50])                 # heard from the launch pad
    assert app.tracker.get("GND1").launch_lat is not None
    assert app._backfill.run_pending() == 0 and calls == []


def test_backfill_disabled_by_config(store):
    f = simulate_flight(serial="OFF1", burst_alt=20000)
    frames = [parse_frame(m) for m in f.frames]
    k = next(i for i, fr in enumerate(frames) if fr.alt > 8000)
    cfg = fast_ensemble_cfg()
    cfg.ingest.backfill_enabled = False
    app, _ = _app(store, f.land_lat, f.land_lon,
                  lambda s, timeout=None: f.frames, cfg=cfg)
    app.on_frames(frames[k:k + 10])
    assert app.tracker.get("OFF1") is not None
    assert app._backfill.run_pending() == 0


def test_first_heard_descending_predicts_right_after_backfill(store):
    # THE motivating case: a sonde first heard already falling has no ascent
    # profile, so its landing predictions are junk until the backfill lands.
    # After the rebuild it must predict immediately - and well.
    f = simulate_flight(serial="DESC1", burst_alt=24000)
    frames = [parse_frame(m) for m in f.frames]
    bi = _burst_index(frames)
    j = next(i for i in range(bi, len(frames)) if frames[i].alt < 20000)

    app, sink = _app(store, f.land_lat, f.land_lon,
                     lambda s, timeout=None: f.frames[:j + 5])
    app.on_frames(frames[j:j + 15])            # too few live frames to predict
    assert sink.sent == []
    app._backfill.run_pending()
    assert app.apply_backfills() == 1

    fl = app.tracker.get("DESC1")
    assert fl.state.value == "DESCENT"
    assert fl.burst_alt == pytest.approx(24000, abs=100)   # burst seen in replay
    day = frames[0].dt.date()
    pred = store.latest_prediction("DESC1", day)
    assert pred is not None
    assert haversine_km(pred["land_lat"], pred["land_lon"],
                        f.land_lat, f.land_lon) < 10.0
    assert any(m.kind == "INBOUND" for m in sink.sent)


def test_backfill_replaying_landed_flight_records_landing_and_alerts(store):
    # History can outrun the live frames: if it already shows touchdown, the
    # rebuild closes the flight out - landing truth + LANDED alert - now.
    f = simulate_flight(serial="LATE1", burst_alt=20000)
    frames = [parse_frame(m) for m in f.frames]
    bi = _burst_index(frames)
    j = next(i for i in range(bi, len(frames)) if frames[i].alt < 2500)

    app, sink = _app(store, f.land_lat, f.land_lon,
                     lambda s, timeout=None: f.frames)     # full flight
    app.on_frames(frames[j:j + 5])             # heard 5 frames at ~2.5 km
    app._backfill.run_pending()
    assert app.apply_backfills() == 1

    assert app.tracker.get("LATE1").state.value == "LANDED"
    lnd = store.get_landing("LATE1", frames[0].dt.date())
    assert lnd is not None and lnd["detected_by"] == "telemetry"
    assert haversine_km(lnd["land_lat"], lnd["land_lon"],
                        f.land_lat, f.land_lon) < 1.0
    assert any(m.kind == "LANDED" for m in sink.sent)


def test_backfill_skipped_when_flight_dropped_meanwhile(store):
    f = simulate_flight(serial="GONE1", burst_alt=20000)
    frames = [parse_frame(m) for m in f.frames]
    k = next(i for i, fr in enumerate(frames) if fr.alt > 8000)
    app, sink = _app(store, f.land_lat, f.land_lon,
                     lambda s, timeout=None: f.frames[:k])
    app.on_frames(frames[k:k + 10])
    app.tracker.drop(app.tracker.get("GONE1"))   # e.g. left the capture ROI
    app._backfill.run_pending()
    assert app.apply_backfills() == 0
    assert app.tracker.get("GONE1") is None      # stays dropped
    assert "GONE1" not in app._backfill_buffer   # buffer cleaned up
    assert sink.sent == []


def test_backfill_with_no_older_history_leaves_flight_alone(store):
    f = simulate_flight(serial="SAME1", burst_alt=20000)
    frames = [parse_frame(m) for m in f.frames]
    k = next(i for i, fr in enumerate(frames) if fr.alt > 8000)
    # the archive only has the very frames we already heard live
    app, _ = _app(store, f.land_lat, f.land_lon,
                  lambda s, timeout=None: f.frames[k:k + 10])
    app.on_frames(frames[k:k + 10])
    fl = app.tracker.get("SAME1")
    app._backfill.run_pending()
    assert app.apply_backfills() == 0
    assert app.tracker.get("SAME1") is fl        # same object: no rebuild


def test_rebuild_is_one_atomic_change_not_an_animation(store):
    # The replay must not re-commit (and SSE-ping) per historical frame - the
    # dashboard would show the sonde flying through its history. One batch:
    # readers see the provisional flight, then the fully rebuilt one.
    f = simulate_flight(serial="ATOM1", burst_alt=20000)
    frames = [parse_frame(m) for m in f.frames]
    k = next(i for i, fr in enumerate(frames) if fr.alt > 8000)
    app, _ = _app(store, f.land_lat, f.land_lon,
                  lambda s, timeout=None: f.frames[:k + 2])
    app.on_frames(frames[k:k + 10])
    app._backfill.run_pending()

    pings = []
    store.on_change = pings.append
    assert app.apply_backfills() == 1
    assert len(store.track_for("ATOM1", frames[0].dt.date())) > 50
    assert pings.count("flights") == 1


# ---- silence recovery (restart with sondes aloft) ---------------------------

def _restart_midflight(store, f, fetch_fn, cut_alt=8000):
    """Track a flight from launch to ``cut_alt``, then 'restart': a second App
    on the same store rehydrates it. Returns (app2, sink2, cut frame index)."""
    frames = [parse_frame(m) for m in f.frames]
    k = next(i for i, fr in enumerate(frames) if fr.alt > cut_alt)
    store.add_subscriber(Subscriber(
        name="alice", lat=f.land_lat, lon=f.land_lon, radius_km=40.0,
        ntfy_server="https://ntfy.sh", ntfy_topic="alice", ntfy_token_ref="NTFY"))
    app1 = App(fast_ensemble_cfg(), store=store, sink=FakeNtfySink(),
               backfill_fetch_fn=lambda s, timeout=None: None)
    app1.on_frames(frames[:k])                 # ...daemon stops mid-ascent here
    sink2 = FakeNtfySink()
    app2 = App(fast_ensemble_cfg(), store=store, sink=sink2,
               backfill_fetch_fn=fetch_fn)
    return app2, sink2, k


def test_restart_recovery_lands_flight_from_history(store):
    # THE restart bug: stopped with sondes aloft, restarted after they landed.
    # The rehydrated flight is silent past every timeout - it must be held for
    # its history fetch and come out truly LANDED (truth + alert), not sit
    # "mid-air" for hours and then expire without a landing.
    f = simulate_flight(serial="RST1", burst_alt=20000)
    frames = [parse_frame(m) for m in f.frames]
    app, sink, k = _restart_midflight(store, f, lambda s, timeout=None: f.frames)
    fl = app.tracker.get("RST1")
    assert fl is not None and fl.state.value == "ASCENT"   # rehydrated

    # well past the ascent-lost timeout: without the hold this tick would
    # expire the flight before its fetch could resolve it
    now = fl.last_seen + timedelta(
        seconds=app.cfg.tracker.ascent_lost_timeout_seconds + 600)
    assert now > frames[-1].dt                 # the sonde is really down by now
    app.tick(now=now)
    assert app.tracker.get("RST1").state.value == "ASCENT"   # held, not expired
    assert app._backfill.run_pending() == 1

    assert app.apply_backfills() == 1
    assert app.tracker.get("RST1").state.value == "LANDED"
    lnd = store.get_landing("RST1", frames[0].dt.date())
    assert lnd is not None and lnd["detected_by"] == "telemetry"
    assert haversine_km(lnd["land_lat"], lnd["land_lon"],
                        f.land_lat, f.land_lon) < 1.0
    assert any(m.kind == "LANDED" for m in sink.sent)
    # resolved: the next tick neither re-fetches nor finds anything to expire
    app.tick(now=now + timedelta(seconds=60))
    assert app._backfill.run_pending() == 0


def test_recovery_with_no_new_history_falls_back_to_expiry(store):
    # SondeHub knows nothing we don't (it lost the sonde too): the rebuild is
    # a no-op, and once the fetch resolves the ascent-lost timeout closes the
    # flight out - EXPIRED, so no landing truth and no alert.
    f = simulate_flight(serial="RST2", burst_alt=20000)
    frames = [parse_frame(m) for m in f.frames]
    app, sink, k = _restart_midflight(
        store, f, lambda s, timeout=None: f.frames[:k])   # nothing new
    fl = app.tracker.get("RST2")
    now = fl.last_seen + timedelta(
        seconds=app.cfg.tracker.ascent_lost_timeout_seconds + 600)
    app.tick(now=now)
    app._backfill.run_pending()
    assert app.apply_backfills() == 0          # history adds nothing → no rebuild
    assert app.tracker.get("RST2").state.value == "ASCENT"

    app.tick(now=now)                          # fetch resolved → hold released
    assert app.tracker.get("RST2").state.value == "LANDED"
    assert store.get_landing("RST2", frames[0].dt.date()) is None
    assert sink.sent == []
    assert app._backfill.run_pending() == 0    # recovery is one attempt per flight


def test_recovery_not_requested_when_backfill_disabled(store):
    f = simulate_flight(serial="RST3", burst_alt=20000)
    calls = []
    app, _, _ = _restart_midflight(store, f,
                                   lambda s, timeout=None: calls.append(s))
    app.cfg.ingest.backfill_enabled = False
    fl = app.tracker.get("RST3")
    now = fl.last_seen + timedelta(
        seconds=app.cfg.tracker.ascent_lost_timeout_seconds + 600)
    app.tick(now=now)                          # no fetch, and no hold either:
    assert app._backfill.run_pending() == 0 and calls == []
    assert app.tracker.get("RST3").state.value == "LANDED"   # plain expiry


def test_recovery_hold_expires_when_fetch_never_returns(store):
    # A wedged fetch worker must not keep ghost flights mid-air forever: past
    # the hold cap the flight goes back to the timeout sweep.
    from tallyho import app as app_mod

    f = simulate_flight(serial="RST4", burst_alt=20000)
    app, sink, _ = _restart_midflight(store, f, lambda s, timeout=None: f.frames)
    fl = app.tracker.get("RST4")
    now = fl.last_seen + timedelta(
        seconds=app.cfg.tracker.ascent_lost_timeout_seconds + 600)
    app.tick(now=now)                          # fetch queued, never drained
    assert app.tracker.get("RST4").state.value == "ASCENT"
    later = now + timedelta(seconds=app_mod._RECOVERY_HOLD_MAX_SECONDS + 60)
    app.tick(now=later)
    assert app.tracker.get("RST4").state.value == "LANDED"
    assert store.get_landing("RST4", parse_frame(f.frames[0]).dt.date()) is None
    assert sink.sent == []


def test_backfill_moves_flight_to_its_true_launch_day(store):
    # Launched before midnight UTC, first heard after: the provisional flight
    # is keyed to the wrong launch_day. The rebuild re-keys it to the real
    # launch date and erases the provisional rows.
    f = simulate_flight(serial="MIDN1", burst_alt=12000,
                        start=datetime(2026, 6, 6, 23, 40, tzinfo=timezone.utc))
    frames = [parse_frame(m) for m in f.frames]
    k = next(i for i, fr in enumerate(frames) if fr.alt > 8000)
    assert frames[k].dt.date().isoformat() == "2026-06-07"

    app, _ = _app(store, f.land_lat, f.land_lon,
                  lambda s, timeout=None: f.frames[:k + 2])
    app.on_frames(frames[k:k + 10])
    assert store.get_flight("MIDN1", frames[k].dt.date()) is not None
    app._backfill.run_pending()
    assert app.apply_backfills() == 1

    fl = app.tracker.get("MIDN1")
    assert fl.launch_day.isoformat() == "2026-06-06"
    assert store.get_flight("MIDN1", frames[0].dt.date()) is not None
    assert store.get_flight("MIDN1", frames[k].dt.date()) is None   # ghost gone


def test_rebuild_to_true_launch_day_keeps_alert_dedup(store):
    """An INBOUND sent under the provisional (post-midnight) key must still
    de-dup after the rebuild moves the flight to its true launch day -
    otherwise the rebuilt flight's next prediction pushes INBOUND again."""
    f = simulate_flight(serial="MIDN2", burst_alt=12000,
                        start=datetime(2026, 6, 6, 23, 40, tzinfo=timezone.utc))
    frames = [parse_frame(m) for m in f.frames]
    k = _burst_index(frames) + 5          # first heard already descending
    assert frames[k].dt.date().isoformat() == "2026-06-07"
    app, sink = _app(store, f.land_lat, f.land_lon,
                     lambda s, timeout=None: f.frames[:k + 2])
    sub = store.list_subscribers()[0]
    provisional = frames[k].dt.date()
    # an INBOUND already went out under the provisional key
    store.record_alert(sub.id, "MIDN2", provisional, AlertType.INBOUND, 1.0,
                       f.land_lat, f.land_lon, frames[k].dt)
    app.on_frames(frames[k:k + 3])
    app._backfill.run_pending()
    assert app.apply_backfills() == 1
    true_day = app.tracker.get("MIDN2").launch_day
    assert true_day.isoformat() == "2026-06-06"
    assert store.get_alert(sub.id, "MIDN2", true_day, AlertType.INBOUND) is not None
    assert store.get_alert(sub.id, "MIDN2", provisional, AlertType.INBOUND) is None
    app.on_frames(frames[k + 3:k + 40])
    assert not any(m.kind == "INBOUND" for m in sink.sent)
