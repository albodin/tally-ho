"""Tests for the ingest pipeline + backoff."""

import random

import pytest

from tallyho.config import IngestConfig
from tallyho.ingest import TelemetryProcessor, backoff_delay


def test_backoff_is_exponential_and_capped():
    rng = random.Random(0)
    d0 = backoff_delay(0, base=1, maximum=120, jitter=0, rng=rng)
    d1 = backoff_delay(1, base=1, maximum=120, jitter=0, rng=rng)
    d2 = backoff_delay(2, base=1, maximum=120, jitter=0, rng=rng)
    assert d0 == 1
    assert d1 == 2
    assert d2 == 4
    # capped
    assert backoff_delay(20, base=1, maximum=120, jitter=0, rng=rng) == 120


def test_backoff_jitter_within_bounds():
    rng = random.Random(42)
    for _ in range(100):
        d = backoff_delay(3, base=1, maximum=120, jitter=0.3, rng=rng)
        assert 8 * 0.7 <= d <= 8 * 1.3


def test_processor_parses_and_dedups(flight):
    received = []
    proc = TelemetryProcessor(IngestConfig(reorder_hold_seconds=1.0),
                              on_frames=lambda fs: received.extend(fs))
    for msg in flight.frames:
        proc.handle_raw(msg)
        proc.handle_raw(dict(msg))   # duplicate of same frame
    proc.flush()
    assert proc.parsed == 2 * len(flight.frames)
    # duplicates collapsed: emitted count == unique frames
    assert len(received) == len(flight.frames)
    # emitted in datetime order
    ts = [f.t for f in received]
    assert ts == sorted(ts)


def test_processor_rejects_bad_frames():
    rejected = []
    proc = TelemetryProcessor(IngestConfig(), on_frames=lambda fs: None)
    proc.handle_raw({"serial": "x"})          # missing mandatory fields
    proc.handle_raw({"not": "a frame"})
    assert proc.rejected == 2
    assert proc.parsed == 0


# ---- MQTT-thread prefilter -------------------------------------------------

import logging

from windfall.geo import BBox
from tallyho.ingest import DropOldestQueue, raw_in_scope

BOX = BBox(min_lat=44.0, min_lon=6.0, max_lat=46.0, max_lon=8.0)


def _msg(serial="X1", lat=45.0, lon=7.0):
    return {"serial": serial, "lat": lat, "lon": lon, "alt": 5000.0}


def test_raw_in_scope_geography():
    assert raw_in_scope(_msg(), BOX, frozenset())
    assert not raw_in_scope(_msg(lat=10.0), BOX, frozenset())
    # string coordinates coerce; longitude normalizes into the box
    assert raw_in_scope(_msg(lat="45.2", lon="367.0"), BOX, frozenset())


def test_raw_in_scope_tracked_serial_always_passes():
    tracked = frozenset({"X9"})
    assert raw_in_scope(_msg(serial="X9", lat=-30.0), BOX, tracked)
    assert raw_in_scope(_msg(serial=" X9 ", lat=-30.0), BOX, tracked)
    assert raw_in_scope(_msg(serial="X9"), None, tracked)     # no box
    assert not raw_in_scope(_msg(), None, frozenset())        # no box, untracked


def test_raw_in_scope_defers_malformed_to_parser():
    # unparseable/missing coords pass through - the parser is the authority
    assert raw_in_scope({"serial": "X1", "lat": "n/a", "lon": 7.0}, BOX, frozenset())
    assert raw_in_scope({"serial": "X1"}, BOX, frozenset())
    # a non-dict can never become a frame
    assert not raw_in_scope(["not", "a", "frame"], BOX, frozenset())


def test_drop_oldest_queue_keeps_newest():
    q = DropOldestQueue(maxsize=3, clock=lambda: 0.0)
    for i in range(5):
        q.put({"i": i})
    assert q.qsize() == 3
    assert [q.get_nowait()["i"] for _ in range(3)] == [2, 3, 4]
    assert q.dropped_total == 2


def test_drop_oldest_queue_warns_rate_limited(caplog):
    now = [0.0]
    q = DropOldestQueue(maxsize=1, warn_every_seconds=10.0, clock=lambda: now[0])
    q.put({"i": 0})
    with caplog.at_level(logging.WARNING, logger="tallyho.ingest"):
        q.put({"i": 1})            # first drop warns immediately
        q.put({"i": 2})            # within the window: counted, not logged
        now[0] = 11.0
        q.put({"i": 3})            # next window: logs the accumulated count
    msgs = [r.message for r in caplog.records]
    assert len(msgs) == 2
    assert "displaced 1 oldest" in msgs[0]
    assert "displaced 2 oldest" in msgs[1]


def test_processor_evict_idle_releases_tail(flight):
    received = []
    proc = TelemetryProcessor(IngestConfig(reorder_hold_seconds=30.0),
                              on_frames=lambda fs: received.extend(fs))
    now = [0.0]
    proc.buffer._clock = lambda: now[0]
    for msg in flight.frames[:5]:
        proc.handle_raw(msg)
    assert received == []          # everything still inside the hold window
    now[0] = 1000.0
    proc.evict_idle(900.0)
    assert len(received) == 5      # tail processed, not lost
    assert proc.buffer._serials == {}


# ---- hostile input never takes the loop down ---------------------------------
def _raw(**over):
    msg = {"serial": "S1234567", "lat": 45.0, "lon": 7.0, "alt": 1000.0,
           "datetime": "2026-06-07T12:00:00Z"}
    msg.update(over)
    return msg


@pytest.mark.parametrize("msg", [
    _raw(datetime="0001-01-01T00:00:00+01:00"),      # OverflowError in astimezone
    _raw(datetime="9999-12-31T23:59:59-05:00"),
    _raw(alt=10 ** 400),                              # float() of a huge int overflows
    _raw(lat=float("nan")),
    _raw(serial="X; view, Pay, https://evil"),       # header/action injection attempt
    _raw(serial="../../etc/passwd"),
    ["not", "a", "dict"],
    None,
])
def test_handle_raw_never_raises(msg):
    proc = TelemetryProcessor(IngestConfig(), on_frames=lambda fs: None)
    proc.handle_raw(msg)
    assert proc.rejected == 1 and proc.parsed == 0


def test_handle_raw_survives_a_failing_downstream(caplog):
    def boom(frames):
        raise RuntimeError("downstream bug")

    proc = TelemetryProcessor(IngestConfig(reorder_hold_seconds=0.0), on_frames=boom)
    with caplog.at_level(logging.ERROR):
        for k in range(3):
            proc.handle_raw(_raw(datetime=f"2026-06-07T12:00:0{k}Z"))
    assert proc.rejected >= 1
    # rate-limited: one traceback, not one per frame
    assert sum("telemetry handling failed" in r.getMessage() for r in caplog.records) == 1


def test_future_dated_frames_are_dropped():
    from datetime import datetime, timezone

    now = datetime(2026, 6, 7, 12, 0, tzinfo=timezone.utc).timestamp()
    got = []
    proc = TelemetryProcessor(IngestConfig(reorder_hold_seconds=0.0),
                              on_frames=got.extend, clock=lambda: now)
    proc.handle_raw(_raw(datetime="2026-06-07T12:00:10Z"))       # clock skew: fine
    proc.handle_raw(_raw(datetime="2026-06-08T12:00:00Z"))       # a day ahead: dropped
    proc.flush()
    assert proc.future_rejected == 1
    assert [f.dt.day for f in got] == [7]


def test_prefilter_overflowing_coordinates_pass_to_the_parser():
    """A 400-digit JSON integer makes float() raise OverflowError; on the MQTT
    thread that would kill paho's loop. Pass it on - the parser rejects it."""
    box = BBox(44.0, 46.0, 6.0, 8.0)
    assert raw_in_scope({"serial": "X", "lat": 10 ** 400, "lon": 7.0}, box, frozenset())


def test_stream_callback_never_raises_and_tracks_liveness():
    from tallyho.ingest import SondeHubStream

    got = []
    now = [100.0]
    stream = SondeHubStream(got.append, IngestConfig(stall_reconnect_seconds=60.0),
                            clock=lambda: now[0])
    assert not stream.stalled()                   # not connected yet
    stream._on_message(b'{"serial": "A"}')
    stream._on_message(b"\xff not json")           # non-JSON payload: swallowed
    stream._on_message(b"[1, 2")
    assert got == [{"serial": "A"}]
    assert stream.last_message_at == 100.0
    now[0] = 150.0
    assert not stream.stalled()
    now[0] = 161.0
    assert stream.stalled()
    stream.cfg.stall_reconnect_seconds = 0.0      # 0 = never
    assert not stream.stalled()

    def bad_consumer(msg):
        raise RuntimeError("consumer bug")

    SondeHubStream(bad_consumer, IngestConfig())._on_message(b"{}")   # no raise


def test_stream_sets_up_tls_without_paho_tls_set(monkeypatch):
    """paho 1.x's tls_set() reads ssl.PROTOCOL_TLSv1_2, which Python 3.15
    removed - connecting must not go through it."""
    pytest.importorskip("sondehub")
    import ssl

    import paho.mqtt.client as mqtt

    from tallyho.ingest import _stream_class

    def tls_set(self, *a, **kw):
        raise AttributeError("module 'ssl' has no attribute 'PROTOCOL_TLSv1_2'")

    connects = []
    monkeypatch.setattr(mqtt.Client, "tls_set", tls_set)
    monkeypatch.setattr(mqtt.Client, "connect",
                        lambda self, host, port, keepalive: connects.append((host, port)))
    cls = _stream_class()
    monkeypatch.setattr(cls, "get_url", lambda self: "wss://broker.example/mqtt?sig=1")
    stream = cls(on_message=lambda p: None, auto_start_loop=False, asJson=True)
    stream.ws_connect()                    # the reconnect path reuses the context
    ctx = stream.mqttc._ssl_context
    assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname
    assert connects == [("broker.example", 443)] * 2
