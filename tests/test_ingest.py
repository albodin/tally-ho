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
