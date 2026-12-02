"""Tests for ntfy alert lifecycle + de-dup."""

import time
from datetime import date, datetime, timedelta, timezone

import pytest

from tallyho.config import Config
from tallyho.models import (
    AlertType,
    FlightState,
    Prediction,
    PredictionSource,
    Subscriber,
)
from tallyho.notify import AlertManager, FakeNtfySink, NtfyMessage
from tallyho.store import Store
from windfall.tracker import Flight

DAY = date(2026, 6, 7)
T0 = datetime(2026, 6, 7, 12, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def store():
    s = Store(":memory:")
    yield s
    s.close()


def _flight(state=FlightState.DESCENT, lat=45.04, lon=7.0, alt=3000.0):
    f = Flight(serial="S1", launch_day=DAY, type="RS41", state=state)
    f.last_lat, f.last_lon, f.last_alt = lat, lon, alt
    f.last_seen = T0
    return f


def _pred(lat=45.04, lon=7.0, radius=2.0, source=PredictionSource.MEASURED):
    return Prediction(serial="S1", launch_day=DAY, predicted_at=T0,
                      land_lat=lat, land_lon=lon,
                      land_eta=T0 + timedelta(minutes=20), source=source,
                      uncertainty_radius_km=radius)


def _sub(store, name="alice", lat=45.0, lon=7.0, r=30.0):
    sid = store.add_subscriber(Subscriber(
        name=name, lat=lat, lon=lon, radius_km=r,
        ntfy_server="https://ntfy.sh", ntfy_topic=f"{name}-sondes",
        ntfy_token_ref="NTFY_TOKEN"))
    return store.list_subscribers()[0] if name == "alice" else \
        [s for s in store.list_subscribers() if s.id == sid][0]


def test_inbound_sent_once(store):
    subs = [_sub(store)]
    mgr = AlertManager(Config(), store, FakeNtfySink())
    flight = _flight()
    sent1 = mgr.handle_prediction(flight, _pred(), subs, now=T0)
    sent2 = mgr.handle_prediction(flight, _pred(), subs, now=T0 + timedelta(seconds=10))
    assert len(sent1) == 1
    assert sent1[0].kind == "INBOUND"
    # relative ETA + distance + the location's name, no app-name prefix
    assert sent1[0].title == "RS41 lands in ~20 min · 4.4 km N of alice"
    assert sent1[0].priority == 4
    assert sent1[0].markdown is False
    assert sent1[0].token_ref == "NTFY_TOKEN"
    assert sent1[0].click is None  # a tap opens the full message in ntfy
    assert sent2 == []     # de-duped


def test_eta_rendered_in_display_tz(store, monkeypatch):
    # land_eta is T0+20min = 12:20 UTC; the body's ETA should follow display_tz.
    monkeypatch.delenv("TZ", raising=False)  # don't let a host TZ skew the default
    subs = [_sub(store)]
    flight = _flight()
    default = AlertManager(Config(), store, FakeNtfySink())
    assert "ETA 12:20 UTC" in default.handle_prediction(flight, _pred(), subs, now=T0)[0].body

    ny = AlertManager(Config(display_tz="America/New_York"), store, FakeNtfySink())
    # fresh flight/sub so de-dup (keyed in the DB) doesn't swallow the second send
    store.clear_alerts()
    subs2 = [_sub(store, name="bob")]
    body = ny.handle_prediction(_flight(), _pred(), subs2, now=T0)[0].body
    assert "ETA 08:20 EDT" in body  # 12:20 UTC -> 08:20 EDT


def test_units_formatting(store):
    """Per-subscriber units: metric renders km/m, imperial renders mi/ft -
    same alerts, same internal km, only the strings differ."""
    metric = _sub(store)  # alice, metric default
    sid = store.add_subscriber(Subscriber(
        name="carol", lat=45.0, lon=7.0, radius_km=30.0,
        ntfy_server="https://ntfy.sh", ntfy_topic="carol-sondes", units="imperial"))
    subs = [metric, store.get_subscriber(sid)]
    mgr = AlertManager(Config(), store, FakeNtfySink())

    # INBOUND: landing 45.04,7.0 is ~4.4 km / 2.8 mi due N; uncertainty 2.0 km
    sent = {s.topic: s for s in mgr.handle_prediction(_flight(), _pred(radius=2.0),
                                                      subs, now=T0)}
    km_msg, mi_msg = sent["alice-sondes"], sent["carol-sondes"]
    assert "4.4 km N" in km_msg.title and "±2.0 km" in km_msg.body
    assert "2.8 mi N" in mi_msg.title and "±1.2 mi" in mi_msg.body
    assert "km" not in mi_msg.title and "km" not in mi_msg.body

    # UPDATE: landing moves ~7.8 km / 4.8 mi north
    upd = {s.topic: s for s in mgr.handle_prediction(
        _flight(), _pred(lat=45.11, radius=2.0), subs, now=T0 + timedelta(minutes=11))}
    assert "Moved 7.8 km since last alert." in upd["alice-sondes"].body
    assert "Moved 4.8 mi since last alert." in upd["carol-sondes"].body

    # LANDED: ~2.2 km / 1.4 mi away, altitude 210 m / 689 ft
    flight = _flight(state=FlightState.LANDED, lat=45.02, lon=7.0, alt=210.0)
    landed = {s.topic: s for s in mgr.handle_landed(flight, subs, now=T0)}
    assert landed["alice-sondes"].title == "RS41 landed 2.2 km N of alice"
    assert "alt 210 m" in landed["alice-sondes"].body
    assert landed["carol-sondes"].title == "RS41 landed 1.4 mi N of carol"
    assert "alt 689 ft" in landed["carol-sondes"].body


def test_inbound_gated_on_descent(store):
    subs = [_sub(store)]
    mgr = AlertManager(Config(), store, FakeNtfySink())
    # ASCENT prediction must not fire an INBOUND
    flight = _flight(state=FlightState.ASCENT)
    assert mgr.handle_prediction(flight, _pred(), subs, now=T0) == []


def test_no_alert_outside_radius(store):
    subs = [_sub(store, r=1.0)]
    mgr = AlertManager(Config(), store, FakeNtfySink())
    flight = _flight()
    # landing ~30 km away, radius 1 km
    assert mgr.handle_prediction(flight, _pred(lat=45.3), subs, now=T0) == []


def test_watch_only_subscriber_never_notified(store):
    """A blank-topic (watch-only) location is matched for the map but gets no
    push - neither INBOUND on descent nor LANDED."""
    sid = store.add_subscriber(Subscriber(
        name="watcher", lat=45.0, lon=7.0, radius_km=30.0,
        ntfy_server="https://ntfy.sh", ntfy_topic=""))
    sub = store.get_subscriber(sid)
    assert sub.notify_enabled is False
    sink = FakeNtfySink()
    mgr = AlertManager(Config(), store, sink)
    flight = _flight()
    assert mgr.handle_prediction(flight, _pred(), [sub], now=T0) == []
    assert mgr.handle_landed(flight, [sub], now=T0) == []
    assert sink.sent == []  # nothing ever transmitted


def test_update_on_move_and_throttle(store):
    subs = [_sub(store)]
    cfg = Config()
    cfg.notify.update_move_km = 5.0
    cfg.notify.update_throttle_seconds = 600
    mgr = AlertManager(cfg, store, FakeNtfySink())
    flight = _flight()
    mgr.handle_prediction(flight, _pred(lat=45.04, lon=7.0), subs, now=T0)  # INBOUND
    # landing moves ~8 km → UPDATE
    upd = mgr.handle_prediction(flight, _pred(lat=45.11, lon=7.0), subs,
                                now=T0 + timedelta(minutes=11))
    assert len(upd) == 1
    assert "update" in upd[0].title.lower()
    # another move within throttle window → suppressed
    upd2 = mgr.handle_prediction(flight, _pred(lat=45.18, lon=7.0), subs,
                                 now=T0 + timedelta(minutes=12))
    assert upd2 == []


def test_small_move_no_update(store):
    subs = [_sub(store)]
    cfg = Config()
    cfg.notify.update_move_km = 5.0
    mgr = AlertManager(cfg, store, FakeNtfySink())
    flight = _flight()
    mgr.handle_prediction(flight, _pred(lat=45.04), subs, now=T0)
    # moves only ~1 km → no UPDATE
    out = mgr.handle_prediction(flight, _pred(lat=45.05), subs,
                                now=T0 + timedelta(minutes=20))
    assert out == []


def test_landed_alert(store):
    subs = [_sub(store)]
    mgr = AlertManager(Config(), store, FakeNtfySink())
    flight = _flight(state=FlightState.LANDED, lat=45.02, lon=7.0, alt=210.0)
    sent = mgr.handle_landed(flight, subs, now=T0)
    assert len(sent) == 1
    assert sent[0].kind == "LANDED"
    assert sent[0].priority == 4   # loud, but not the max "urgent" channel
    # sent once
    assert mgr.handle_landed(flight, subs, now=T0 + timedelta(minutes=1)) == []


def test_landed_corrects_wandered_inbound(store):
    # INBOUND fired, but actual landing ends up outside the subscriber radius:
    # LANDED still goes out (correction), keyed on actual position.
    subs = [_sub(store, r=3.0)]
    mgr = AlertManager(Config(), store, FakeNtfySink())
    flight = _flight(state=FlightState.DESCENT, lat=45.02, lon=7.0)
    mgr.handle_prediction(flight, _pred(lat=45.02, radius=2.0), subs, now=T0)  # INBOUND
    # now it actually lands 50 km away (outside radius)
    flight.state = FlightState.LANDED
    flight.last_lat, flight.last_lon = 45.5, 7.0
    sent = mgr.handle_landed(flight, subs, now=T0 + timedelta(minutes=30))
    assert len(sent) == 1   # correction delivered despite being outside radius


def test_dedup_persists_in_store(store):
    subs = [_sub(store)]
    mgr = AlertManager(Config(), store, FakeNtfySink())
    flight = _flight()
    mgr.handle_prediction(flight, _pred(), subs, now=T0)
    row = store.get_alert(subs[0].id, "S1", DAY, AlertType.INBOUND)
    assert row is not None
    assert row["distance_km"] is not None


# ---- HttpNtfySink: token resolution + header assembly (offline) ------------
class _FakeResp:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _capture_urlopen(monkeypatch):
    import urllib.request

    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["req"], captured["timeout"] = req, timeout
        return _FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return captured


def _tokens(**named):
    """token_lookup stub: name -> {"token", "server"} like Store.get_ntfy_token."""
    return {k: {"token": v[0], "server": v[1]} for k, v in named.items()}.get


def test_http_sink_publishes_json_with_bound_token(monkeypatch):
    import json

    from tallyho.notify import HttpNtfySink

    captured = _capture_urlopen(monkeypatch)
    sink = HttpNtfySink(timeout=5.0,
                        token_lookup=_tokens(home=("tk_value", "https://ntfy.sh")))
    ok = sink.send(NtfyMessage(server="https://ntfy.sh/", topic="t", title="T",
                               body="b", priority=4, tags=["balloon"],
                               click="https://x/", markdown=True,
                               actions=[{"action": "view", "label": "L", "url": "https://y/"}],
                               token_ref="home"))
    assert ok
    req = captured["req"]
    assert req.full_url == "https://ntfy.sh/"    # JSON publishing posts to the root
    assert req.get_header("Authorization") == "Bearer tk_value"
    assert req.get_header("Content-type") == "application/json"
    body = json.loads(req.data)
    assert body == {"topic": "t", "title": "T", "message": "b", "priority": 4,
                    "tags": ["balloon"], "click": "https://x/", "markdown": True,
                    "actions": [{"action": "view", "label": "L", "url": "https://y/"}]}
    assert captured["timeout"] == 5.0


def test_http_sink_carries_untrusted_text_in_the_body(monkeypatch):
    """Non-Latin-1 text and CR/LF would make an HTTP header raise (the alert
    was already de-dup-recorded, so it was lost); in a JSON body they're data."""
    import json

    from tallyho.notify import HttpNtfySink

    captured = _capture_urlopen(monkeypatch)
    assert HttpNtfySink().send(NtfyMessage(
        server="https://ntfy.sh", topic="t", title="RS41—SGP ✓ inbound\r\nX: y",
        body="ü"))
    assert json.loads(captured["req"].data)["title"] == "RS41—SGP ✓ inbound\r\nX: y"
    assert all("\n" not in v for _, v in captured["req"].header_items())


def test_http_sink_withholds_token_from_other_origins(monkeypatch):
    from tallyho.notify import HttpNtfySink

    captured = _capture_urlopen(monkeypatch)
    sink = HttpNtfySink(token_lookup=_tokens(home=("tk", "https://ntfy.example.com"),
                                             old=("tk_old", None)))
    for server, ref in (("https://attacker.example", "home"),
                        ("http://ntfy.example.com", "home"),     # scheme is part of it
                        ("https://ntfy.example.com:8443", "home"),
                        ("https://ntfy.sh", "old")):             # unbound legacy token
        sink.send(NtfyMessage(server=server, topic="t", title="T", body="b",
                              token_ref=ref))
        assert captured["req"].get_header("Authorization") is None, server
    sink.send(NtfyMessage(server="https://NTFY.example.com:443/sub/", topic="t",
                          title="T", body="b", token_ref="home"))
    assert captured["req"].get_header("Authorization") == "Bearer tk"


@pytest.mark.parametrize("server,topic", [
    ("file:///etc/passwd", "t"), ("ftp://x", "t"), ("https://ntfy.sh", "../v1/x"),
    ("https://ntfy.sh", "")])
def test_http_sink_refuses_bad_destinations_without_io(monkeypatch, server, topic):
    from tallyho.notify import FAILED, HttpNtfySink

    captured = _capture_urlopen(monkeypatch)
    assert HttpNtfySink().deliver(NtfyMessage(server=server, topic=topic,
                                              title="T", body="b")) == FAILED
    assert "req" not in captured


def test_http_sink_classifies_failures(monkeypatch):
    import urllib.error
    import urllib.request

    from tallyho.notify import FAILED, RETRY, HttpNtfySink

    def raising(exc):
        def fake(req, timeout=None):
            raise exc
        return fake

    msg = NtfyMessage(server="https://ntfy.sh", topic="t", title="T", body="b")
    for exc, want in ((urllib.error.HTTPError("u", 503, "x", {}, None), RETRY),
                      (urllib.error.HTTPError("u", 429, "x", {}, None), RETRY),
                      (urllib.error.HTTPError("u", 401, "x", {}, None), FAILED),
                      (OSError("connection reset"), RETRY)):
        monkeypatch.setattr(urllib.request, "urlopen", raising(exc))
        assert HttpNtfySink().deliver(msg) == want, exc


def test_queued_sink_is_inline_until_started_then_retries():
    from tallyho.notify import RETRY, SENT, QueuedNtfySink

    class Flaky:
        def __init__(self, outcomes):
            self.outcomes, self.calls = list(outcomes), 0

        def deliver(self, msg, info=None):
            self.calls += 1
            return self.outcomes.pop(0)

        def send(self, msg):
            return self.deliver(msg) == SENT

    msg = NtfyMessage(server="https://ntfy.sh", topic="t", title="T", body="b")
    inline = QueuedNtfySink(Flaky([RETRY]))
    assert inline.send(msg) is False                    # one inline attempt, real verdict

    inner = Flaky([RETRY, RETRY, SENT])
    q = QueuedNtfySink(inner, retry_delays=(0.01, 0.01, 0.01))
    q.start()
    assert q.send(msg) is True                          # accepted for delivery
    deadline = datetime.now() + timedelta(seconds=5)
    while inner.calls < 3 and datetime.now() < deadline:
        time.sleep(0.01)
    q.stop(drain_seconds=1.0)
    assert inner.calls == 3


def test_alert_text_neutralises_hostile_sonde_fields(store):
    """Serial/type are public, uploader-controlled strings: they must not be
    able to add ntfy action buttons or markdown links to a push."""
    subs = [_sub(store)]
    sink = FakeNtfySink()
    mgr = AlertManager(Config(), store, sink)
    flight = _flight()
    flight.serial = "X1;view,Pay,https://evil"      # (the parser rejects these now;
    flight.type = "[click](https://evil)"           #  defence in depth here)
    mgr.handle_prediction(flight, _pred(), subs, now=T0)
    msg = sink.sent[0]
    assert [a["label"] for a in msg.actions] == ["Navigate", "Open track"]
    assert msg.actions[1]["url"] == "https://sondehub.org/X1%3Bview%2CPay%2Chttps%3A%2F%2Fevil"
    # plain text: nothing renders it as a link
    assert msg.markdown is False and "[click](https://evil)" in msg.body
    assert msg.sequence_id and ";" not in msg.sequence_id and "," not in msg.sequence_id


def test_http_sink_unknown_or_absent_ref_sends_unauthenticated(monkeypatch):
    from tallyho.notify import HttpNtfySink

    captured = _capture_urlopen(monkeypatch)
    sink = HttpNtfySink(token_lookup={}.get)
    # unknown name and no name at all both mean: no Authorization header
    for ref in ("nope", None):
        assert sink.send(NtfyMessage(server="https://ntfy.sh", topic="t",
                                     title="T", body="b", token_ref=ref))
        assert captured["req"].get_header("Authorization") is None




# ---- lifecycle: one evolving notification per (location, flight) ------------

def test_live_lifecycle_shares_one_sequence_id_and_names_the_location(store):
    subs = [_sub(store)]
    sink = FakeNtfySink()
    mgr = AlertManager(Config(), store, sink)
    mgr.handle_prediction(_flight(), _pred(lat=45.04), subs, now=T0)
    mgr.handle_prediction(_flight(), _pred(lat=45.11), subs, now=T0 + timedelta(minutes=11))
    mgr.handle_landed(_flight(state=FlightState.LANDED, lat=45.1, lon=7.0), subs,
                      now=T0 + timedelta(minutes=30))
    assert [m.kind for m in sink.sent] == ["INBOUND", "UPDATE", "LANDED"]
    assert len({m.sequence_id for m in sink.sent}) == 1
    assert sink.sent[0].sequence_id == f"th-{subs[0].id}-S1-20260607"
    assert all("alice" in m.title for m in sink.sent)
    # Navigate (geo:) on every live push; Copy coords only once it's down
    assert all(m.actions[0]["url"].startswith("geo:") for m in sink.sent)
    # no tap URL: a tap opens the whole message in the ntfy app
    assert all(m.click is None for m in sink.sent)
    landed = sink.sent[-1]
    assert [a["action"] for a in landed.actions] == ["view", "copy", "view"]
    assert landed.actions[1]["value"] == "45.10000, 7.00000"


def test_eta_phrase_now_minutes_and_clock(store):
    mgr = AlertManager(Config(), store, FakeNtfySink())
    assert mgr._eta_phrase(T0 + timedelta(seconds=20), T0) == "now"
    assert mgr._eta_phrase(T0 + timedelta(minutes=9, seconds=10), T0) == "in ~9 min"
    assert mgr._eta_phrase(T0 + timedelta(hours=3), T0) == "at 15:00"


def test_left_area_once_when_inbound_flight_leaves_the_circle(store):
    subs = [_sub(store, r=10.0)]
    sink = FakeNtfySink()
    mgr = AlertManager(Config(), store, sink)
    mgr.handle_prediction(_flight(), _pred(lat=45.04), subs, now=T0)     # INBOUND 4.4 km
    # a wobble just past the edge (inside uncertainty margin) doesn't fire
    assert mgr.handle_prediction(_flight(), _pred(lat=45.105, radius=2.0), subs,
                                 now=T0 + timedelta(minutes=1)) == []
    out = mgr.handle_prediction(_flight(), _pred(lat=45.5), subs,
                                now=T0 + timedelta(minutes=2))         # ~55 km N
    assert [m.kind for m in out] == ["LEFT_AREA"]
    assert out[0].title == "RS41 now expected outside alice's area · 56 km N"
    assert out[0].sequence_id == sink.sent[0].sequence_id
    assert mgr.handle_prediction(_flight(), _pred(lat=45.6), subs,
                                 now=T0 + timedelta(minutes=3)) == []   # once


def test_alert_type_preferences_gate_each_kind(store):
    sid = store.add_subscriber(Subscriber(
        name="dave", lat=45.0, lon=7.0, radius_km=30.0,
        ntfy_server="https://ntfy.sh", ntfy_topic="dave",
        alert_types=("landed",)))
    subs = [store.get_subscriber(sid)]
    sink = FakeNtfySink()
    mgr = AlertManager(Config(), store, sink)
    assert mgr.handle_prediction(_flight(), _pred(), subs, now=T0) == []
    sent = mgr.handle_landed(_flight(state=FlightState.LANDED, lat=45.02), subs, now=T0)
    assert [m.kind for m in sent] == ["LANDED"]


def test_quiet_hours_cap_priority_in_display_tz(store):
    # T0 = 12:00 UTC = 14:00 Europe/Berlin (CEST); quiet 13:00-15:00 local
    sid = store.add_subscriber(Subscriber(
        name="erin", lat=45.0, lon=7.0, radius_km=30.0,
        ntfy_server="https://ntfy.sh", ntfy_topic="erin",
        quiet_start="13:00", quiet_end="15:00"))
    subs = [store.get_subscriber(sid)]
    mgr = AlertManager(Config(display_tz="Europe/Berlin"), store, FakeNtfySink())
    sent = mgr.handle_landed(_flight(state=FlightState.LANDED, lat=45.02), subs, now=T0)
    assert sent[0].priority == 2
    # a window that wraps midnight, now outside it
    sub = subs[0]
    sub.quiet_start, sub.quiet_end = "22:00", "07:00"
    assert not mgr._quiet(sub, T0)
    assert mgr._quiet(sub, T0.replace(hour=23))     # 01:00 local


# ---- delivery status --------------------------------------------------------

def test_delivery_status_follows_the_sink_outcome(store):
    from tallyho.notify import FAILED, HttpNtfySink, QueuedNtfySink

    subs = [_sub(store)]
    mgr = AlertManager(Config(), store, FakeNtfySink())
    mgr.handle_prediction(_flight(), _pred(), subs, now=T0)
    row = store.get_alert(subs[0].id, "S1", DAY, AlertType.INBOUND)
    assert row["delivery"] == "sent" and row["delivery_detail"] is None

    class Failing(HttpNtfySink):
        def deliver(self, msg, info=None):
            if info is not None:
                info["detail"] = "HTTP 403 from the ntfy server"
            return FAILED

    store.clear_alerts()
    bob = _sub(store, name="bob")
    mgr2 = AlertManager(Config(), store, QueuedNtfySink(Failing()))
    mgr2.handle_prediction(_flight(), _pred(), [bob], now=T0)
    row = store.get_alert(bob.id, "S1", DAY, AlertType.INBOUND)
    assert row["delivery"] == "failed"
    assert "403" in row["delivery_detail"]
    items = store.recent_alerts()
    assert {"delivery", "delivery_detail", "site_name", "launch_time"} <= set(items[0])
    assert "detail_json" not in items[0]


def test_queued_sink_reports_final_outcome_after_retries():
    from tallyho.notify import RETRY, QueuedNtfySink

    class AlwaysRetry:
        def deliver(self, msg, info=None):
            if info is not None:
                info["detail"] = "network error: timed out"
            return RETRY

    results = []
    q = QueuedNtfySink(AlwaysRetry(), retry_delays=(0.01, 0.01))
    q.on_result = lambda m, outcome, detail: results.append((outcome, detail))
    q.start()
    q.send(NtfyMessage(server="https://ntfy.sh", topic="t", title="T", body="b",
                       alert_keys=[(1, "S1", DAY, "INBOUND")]))
    deadline = datetime.now() + timedelta(seconds=5)
    while not results and datetime.now() < deadline:
        time.sleep(0.01)
    q.stop(drain_seconds=1.0)
    assert results == [("failed", "network error: timed out (gave up after 3 attempt(s))")]


# ---- HttpNtfySink: sequence ids, delete, copy fallback ----------------------

def test_http_sink_sends_sequence_id_and_deletes_by_it(monkeypatch):
    import json

    from tallyho.notify import SENT, HttpNtfySink

    captured = _capture_urlopen(monkeypatch)
    sink = HttpNtfySink()
    assert sink.send(NtfyMessage(server="https://ntfy.sh", topic="t", title="T",
                                 body="b", sequence_id="th-1-outlook"))
    assert json.loads(captured["req"].data)["sequence_id"] == "th-1-outlook"
    assert sink.deliver(NtfyMessage(server="https://ntfy.sh/", topic="t", title="",
                                    body="", op="delete",
                                    sequence_id="th-1-outlook")) == SENT
    assert captured["req"].get_method() == "DELETE"
    assert captured["req"].full_url == "https://ntfy.sh/t/th-1-outlook"


def test_http_sink_delete_of_a_gone_notification_is_not_retried(monkeypatch):
    import urllib.error
    import urllib.request

    from tallyho.notify import SENT, HttpNtfySink

    def gone(req, timeout=None):
        raise urllib.error.HTTPError("u", 404, "x", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", gone)
    assert HttpNtfySink().deliver(NtfyMessage(
        server="https://ntfy.sh", topic="t", title="", body="", op="delete",
        sequence_id="s")) == SENT


def test_http_sink_drops_copy_action_when_an_old_server_rejects_it(monkeypatch):
    import json
    import urllib.error
    import urllib.request

    from tallyho.notify import HttpNtfySink

    bodies = []

    class Resp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake(req, timeout=None):
        body = json.loads(req.data)
        bodies.append(body)
        if any(a["action"] == "copy" for a in body.get("actions", [])):
            raise urllib.error.HTTPError("u", 400, "invalid action", {}, None)
        return Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    acts = [{"action": "view", "label": "Navigate", "url": "geo:1,2"},
            {"action": "copy", "label": "Copy coords", "value": "1, 2"}]
    assert HttpNtfySink().send(NtfyMessage(server="https://ntfy.sh", topic="t",
                                           title="T", body="b", actions=acts))
    assert len(bodies) == 2
    assert [a["action"] for a in bodies[1]["actions"]] == ["view"]


def test_sequence_ids_stay_within_ntfy_rules():
    from tallyho.models import NTFY_TOPIC_RE
    from tallyho.notify import _seq_id

    assert _seq_id("th", 3, "M10.1-2", "20260607") == "th-3-M10_1-2-20260607"
    long = _seq_id("th", 3, "X" * 48, "20260607")
    assert len(long) <= 64 and NTFY_TOPIC_RE.fullmatch(long)
    assert long != _seq_id("th", 3, "X" * 47 + "Y", "20260607")


# ---- OUTLOOK digest (one evolving heads-up per location) --------------------

def _outlook_row(launch, probs, site_id="94120", name="Testville",
                 land=(45.04, 7.0), site=(45.0, 7.0)):
    return {"site_id": site_id, "site_name": name,
            "site_lat": site[0], "site_lon": site[1], "launch_time": launch,
            "land_lat": land[0], "land_lon": land[1],
            "land_eta": launch + timedelta(hours=2), "radius_km": 25.0,
            "probs": probs, "gfs_cycle": T0 - timedelta(hours=6)}


def test_outlook_digest_one_push_for_many_launches(store):
    subs = [_sub(store)]
    sink = FakeNtfySink()
    mgr = AlertManager(Config(), store, sink)
    l1, l2 = T0 + timedelta(hours=23), T0 + timedelta(hours=35)
    rows = [_outlook_row(l1, {subs[0].id: 0.4}),
            _outlook_row(l2, {subs[0].id: 0.69}, site_id="10410", name="Essen")]
    sent = mgr.handle_outlook(rows, subs, now=T0)
    assert len(sent) == 1
    msg = sent[0]
    assert msg.kind == "OUTLOOK" and msg.priority == 2        # a silent heads-up
    assert msg.title == "2 launches may land near alice · best 69%"
    lines = msg.body.splitlines()
    assert lines[0] == "Mon 11:00 Testville · 40% · lands ~13:00, ~5 km N (±25 km)"
    assert lines[1] == "Mon 23:00 Essen · 69% · lands ~01:00, ~5 km N (±25 km)"
    assert "GFS 07 Jun 06Z forecast" in msg.body
    assert msg.sequence_id == f"th-{subs[0].id}-outlook"
    assert msg.click is None
    assert [a["label"] for a in msg.actions] == ["Map"]
    assert "#map=9/" in msg.actions[0]["url"]
    # both launches are recorded for the alerts list, with their site + chance
    row = store.get_alert(subs[0].id, "10410@23:00", l2.date(), AlertType.OUTLOOK)
    assert row and row["delivery"] == "sent"
    # an unchanged refresh pushes nothing
    assert mgr.handle_outlook(rows, subs, now=T0 + timedelta(hours=1)) == []


def test_outlook_single_launch_title(store):
    subs = [_sub(store)]
    mgr = AlertManager(Config(), store, FakeNtfySink())
    launch = T0 + timedelta(hours=5)
    sent = mgr.handle_outlook([_outlook_row(launch, {subs[0].id: 0.69})], subs, now=T0)
    assert sent[0].title == "Testville launch 17:00 · 69% chance near alice"


def test_outlook_repushes_only_on_material_change(store):
    subs = [_sub(store)]
    sink = FakeNtfySink()
    mgr = AlertManager(Config(), store, sink)
    launch = T0 + timedelta(hours=30)
    sid = subs[0].id
    mgr.handle_outlook([_outlook_row(launch, {sid: 0.3})], subs, now=T0)
    # +0.1: below notify_change - silent
    assert mgr.handle_outlook([_outlook_row(launch, {sid: 0.4})], subs,
                              now=T0 + timedelta(hours=6)) == []
    # +0.2 vs what was SHOWN (0.3): re-push, same sequence id
    out = mgr.handle_outlook([_outlook_row(launch, {sid: 0.5})], subs,
                             now=T0 + timedelta(hours=7))
    assert len(out) == 1 and out[0].sequence_id == sink.sent[0].sequence_id
    # within notify_firm_hours at >= notify_firm_probability: firms up at P3
    out = mgr.handle_outlook([_outlook_row(launch, {sid: 0.55})], subs,
                             now=T0 + timedelta(hours=20))
    assert len(out) == 1 and out[0].priority == 3


def test_outlook_dropped_launch_is_noted_then_cleared(store):
    subs = [_sub(store)]
    sink = FakeNtfySink()
    mgr = AlertManager(Config(), store, sink)
    sid = subs[0].id
    l1, l2 = T0 + timedelta(hours=10), T0 + timedelta(hours=22)
    mgr.handle_outlook([_outlook_row(l1, {sid: 0.6}),
                        _outlook_row(l2, {sid: 0.6}, site_id="2")], subs, now=T0)
    # l2's chance collapses: the digest keeps l1 and says l2 is no longer likely
    out = mgr.handle_outlook([_outlook_row(l1, {sid: 0.6}),
                              _outlook_row(l2, {sid: 0.05}, site_id="2")], subs,
                             now=T0 + timedelta(hours=1))
    assert len(out) == 1
    assert out[0].title == "Testville launch 22:00 · 60% chance near alice"
    assert "No longer likely: Testville Mon 10:00 (was 60%)" in out[0].body
    # l1 flies: nothing left -> the notification is deleted, silently
    out = mgr.handle_outlook([], subs, now=T0 + timedelta(hours=11))
    assert [(m.op, m.sequence_id) for m in out] == [("delete", f"th-{sid}-outlook")]
    assert store.get_outlook_digest(sid) is None


def test_outlook_all_chances_fall_sends_a_quiet_all_clear(store):
    subs = [_sub(store)]
    mgr = AlertManager(Config(), store, FakeNtfySink())
    sid = subs[0].id
    launch = T0 + timedelta(hours=20)
    mgr.handle_outlook([_outlook_row(launch, {sid: 0.5})], subs, now=T0)
    out = mgr.handle_outlook([_outlook_row(launch, {sid: 0.0})], subs,
                             now=T0 + timedelta(hours=6))
    assert out[0].title == "No launches likely near alice any more"
    assert out[0].priority == 2 and out[0].op == "publish"


def test_outlook_gates_threshold_lead_watch_only_and_preferences(store):
    alice = _sub(store)
    store.add_subscriber(Subscriber(           # blank topic = watch-only
        name="carol", lat=45.0, lon=7.0, radius_km=30.0,
        ntfy_server="https://ntfy.sh", ntfy_topic=""))
    picky = store.add_subscriber(Subscriber(   # own threshold
        name="pat", lat=45.0, lon=7.0, radius_km=30.0,
        ntfy_server="https://ntfy.sh", ntfy_topic="pat", outlook_min_p=0.6))
    nope = store.add_subscriber(Subscriber(    # outlook turned off
        name="ned", lat=45.0, lon=7.0, radius_km=30.0,
        ntfy_server="https://ntfy.sh", ntfy_topic="ned",
        alert_types=("inbound", "landed")))
    subs = store.list_subscribers(active_only=True)
    carol = [s for s in subs if s.name == "carol"][0]
    mgr = AlertManager(Config(), store, FakeNtfySink())
    near = T0 + timedelta(hours=24)
    assert mgr.handle_outlook([_outlook_row(near, {alice.id: 0.05})], subs, now=T0) == []
    assert mgr.handle_outlook([_outlook_row(T0 + timedelta(hours=72), {alice.id: 0.9})],
                              subs, now=T0) == []
    assert mgr.handle_outlook([_outlook_row(T0 - timedelta(hours=1), {alice.id: 0.9})],
                              subs, now=T0) == []
    assert mgr.handle_outlook([_outlook_row(near, {carol.id: 0.9})], subs, now=T0) == []
    assert mgr.handle_outlook([_outlook_row(near, {picky: 0.5, nope: 0.9})],
                              subs, now=T0) == []
    assert len(mgr.handle_outlook([_outlook_row(near, {picky: 0.7})], subs, now=T0)) == 1


# ---- AIRBORNE: the warned-about launch is now in the air ---------------------

def test_airborne_links_a_live_flight_to_its_outlook_launch(store):
    subs = [_sub(store)]
    sink = FakeNtfySink()
    mgr = AlertManager(Config(), store, sink)
    launch = T0 + timedelta(hours=3)
    mgr.handle_outlook([_outlook_row(launch, {subs[0].id: 0.69}, name="Essen",
                                     site=(45.30, 7.20))], subs, now=T0)
    f = _flight(state=FlightState.ASCENT)
    f.launch_lat, f.launch_lon = 45.31, 7.21        # ~1.4 km from the site
    f.first_seen = launch - timedelta(minutes=10)
    out = mgr.handle_airborne(f, subs, prediction=_pred(lat=45.04),
                              now=launch - timedelta(minutes=5))
    assert [m.kind for m in out] == ["AIRBORNE"]
    assert out[0].title == "Essen launch is up · forecast gave 69% near alice"
    assert "Currently predicted to land 4.4 km N of alice (inside" in out[0].body
    assert out[0].click is None
    assert [a["label"] for a in out[0].actions] == ["Map", "Open track"]
    # once; and the INBOUND that follows replaces it (same sequence id)
    assert mgr.handle_airborne(f, subs, now=launch) == []
    inbound = mgr.handle_prediction(_flight(), _pred(), subs, now=launch)
    assert inbound[0].sequence_id == out[0].sequence_id
    rows = {r["alert_type"]: r for r in store.recent_alerts()}
    assert rows["AIRBORNE"]["site_name"] == "Essen"
    assert rows["AIRBORNE"]["launch_time"] == launch.isoformat()


def test_airborne_ignores_other_sites_and_times(store):
    subs = [_sub(store)]
    mgr = AlertManager(Config(), store, FakeNtfySink())
    launch = T0 + timedelta(hours=3)
    mgr.handle_outlook([_outlook_row(launch, {subs[0].id: 0.69},
                                     site=(45.30, 7.20))], subs, now=T0)
    far = _flight(state=FlightState.ASCENT)
    far.launch_lat, far.launch_lon = 46.0, 7.2      # ~78 km away
    far.first_seen = launch
    assert mgr.handle_airborne(far, subs, now=launch) == []
    late = _flight(state=FlightState.ASCENT)
    late.launch_lat, late.launch_lon = 45.30, 7.20
    late.first_seen = launch + timedelta(hours=5)
    assert mgr.handle_airborne(late, subs, now=launch) == []
