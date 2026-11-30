"""Tests for the optional web UI (onboarding via the browser).

The whole module is skipped unless the `api` extra (FastAPI) is installed, so the
core suite stays dependency-free and offline-capable.
"""

import threading
import time
from datetime import date, datetime, timezone

import pytest
from windfall.geo import haversine_km

fastapi = pytest.importorskip("fastapi")  # skip module without the `api` extra
pytest.importorskip("httpx2")  # FastAPI's TestClient needs httpx2 (the `dev` extra)
from fastapi.testclient import TestClient  # noqa: E402

from tallyho.auth import hash_password  # noqa: E402
from tallyho.config import Config  # noqa: E402
from tallyho.events import EventBus  # noqa: E402
from tallyho.models import AlertType, Prediction, PredictionSource, Subscriber  # noqa: E402
from tallyho.notify import NtfySink  # noqa: E402
from tallyho.store import Store  # noqa: E402
from tallyho.web import create_app  # noqa: E402

# One scrypt hash for the whole module - hashing is deliberately slow.
PASSWORD = "correct-horse-battery"
PASSWORD_HASH = hash_password(PASSWORD)


def login(client, store):
    store.add_user("admin", PASSWORD_HASH)
    r = client.post("/api/login", json={"username": "admin", "password": PASSWORD})
    assert r.status_code == 200


@pytest.fixture
def client():
    store = Store(":memory:")
    app = create_app(Config(), store)
    c = TestClient(app)
    c.store = store  # expose for direct DB assertions
    login(c, store)
    yield c
    store.close()


class RecordingSink(NtfySink):
    """Captures the NtfyMessage instead of hitting the network; ``ok`` controls
    the simulated server verdict."""

    def __init__(self, ok=True):
        self.ok = ok
        self.sent = []

    def send(self, msg):
        self.sent.append(msg)
        return self.ok


@pytest.fixture
def sink_client():
    """Factory: build a client whose /api/test-ntfy uses an injected sink."""
    stores = []

    def make(sink):
        store = Store(":memory:")
        stores.append(store)
        c = TestClient(create_app(Config(), store, ntfy_sink=sink))
        c.store = store
        login(c, store)
        return c

    yield make
    for s in stores:
        s.close()


def _payload(**over):
    body = {
        "name": "home", "lat": 45.07, "lon": 7.69, "radius_km": 30.0,
        "ntfy_server": "https://ntfy.sh", "ntfy_topic": "my-sondes-7a3f",
        "ntfy_token_ref": "NTFY_HOME", "active": True,
    }
    body.update(over)
    return body


# ---- index + health ------------------------------------------------------
def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "leaflet" in r.text.lower()


def test_html_pages_are_no_store(client):
    """The HTML shells must not be browser-cached: "/" swaps from the setup
    wizard to the dashboard after first run, and a heuristically cached page
    survives that switch until a forced reload."""
    for page in ("/", "/login", "/settings", "/locations"):
        assert client.get(page).headers["cache-control"] == "no-store", page


def test_pages_reference_resolvable_assets(client):
    """Every /static href/src the pages emit must actually be served -
    guards against a renamed/moved CSS or JS file breaking a page."""
    import re

    for page in ("/", "/login", "/settings", "/locations"):
        html = client.get(page).text
        assets = re.findall(r'(?:href|src)="(/static/[^"]+)"', html)
        assert assets, f"{page} references no static assets?"
        for path in assets:
            assert client.get(path).status_code == 200, f"{page} -> {path}"


def test_static_assets_are_public():
    """CSS/JS (and vendored Leaflet) must load without a session - the login
    page needs its stylesheet before any cookie exists."""
    store = Store(":memory:")
    try:
        c = TestClient(create_app(Config(), store))  # deliberately no login()
        for path, ctype in [("/static/theme.css", "text/css"),
                            ("/static/js/dashboard.js", "javascript"),
                            ("/static/vendor/leaflet/leaflet.js", "javascript")]:
            r = c.get(path, follow_redirects=False)
            assert r.status_code == 200, path
            assert ctype in r.headers["content-type"], path
    finally:
        store.close()


def test_health_stale_without_heartbeat(tmp_path):
    """/api/health is the container healthcheck: no (or stale) heartbeat = 503,
    and it must answer without a login."""
    store = Store(":memory:")
    try:
        c = TestClient(create_app(Config(health_file=str(tmp_path / "hb")), store))
        r = c.get("/api/health")   # deliberately unauthenticated
        assert r.status_code == 503
        assert r.json() == {"status": "stale", "last_frame_age_s": None}
    finally:
        store.close()


def test_health_ok_with_fresh_heartbeat(tmp_path):
    from datetime import datetime, timezone

    hb = tmp_path / "hb"
    hb.write_text(datetime.now(timezone.utc).isoformat())
    store = Store(":memory:")
    try:
        c = TestClient(create_app(Config(health_file=str(hb)), store))
        r = c.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok" and body["last_frame_age_s"] < 5
    finally:
        store.close()


def test_stats(client):
    body = client.get("/api/stats").json()
    assert body["subscribers"] == 0 and body["active_flights"] == 0


def test_client_config_default_utc(client, monkeypatch):
    monkeypatch.delenv("TZ", raising=False)  # default must be UTC regardless of host
    from dataclasses import asdict
    body = client.get("/api/config").json()
    assert body["tz"] == "UTC"
    # the full [colors] palette ships for the dashboard's CSS-variable injection
    assert body["colors"] == asdict(Config().colors)
    assert body["colors"]["track"] == "#5ad1c8"


def test_client_config_reports_display_tz():
    store = Store(":memory:")
    try:
        c = TestClient(create_app(Config(display_tz="America/New_York"), store))
        login(c, store)
        assert c.get("/api/config").json()["tz"] == "America/New_York"
    finally:
        store.close()


# ---- subscriber CRUD round-trip -----------------------------------------
def test_subscriber_crud_roundtrip(client):
    r = client.post("/api/subscribers", json=_payload())
    assert r.status_code == 201
    sid = r.json()["id"]
    assert r.json()["ntfy_token_ref"] == "NTFY_HOME"  # a token name, not a token
    assert r.json()["units"] == "metric"              # default when omitted

    assert client.get(f"/api/subscribers/{sid}").json()["name"] == "home"
    assert len(client.get("/api/subscribers").json()) == 1

    r = client.put(f"/api/subscribers/{sid}",
                   json=_payload(name="home2", radius_km=42.0, units="imperial"))
    assert r.status_code == 200 and r.json()["radius_km"] == 42.0
    assert r.json()["units"] == "imperial"

    r = client.post(f"/api/subscribers/{sid}/active", json={"active": False})
    assert r.status_code == 200 and r.json()["active"] is False
    assert client.get("/api/subscribers", params={"active_only": True}).json() == []

    assert client.delete(f"/api/subscribers/{sid}").json() == {"deleted": sid}
    assert client.get(f"/api/subscribers/{sid}").status_code == 404


def test_missing_id_is_404(client):
    assert client.get("/api/subscribers/9999").status_code == 404
    assert client.put("/api/subscribers/9999", json=_payload()).status_code == 404
    assert client.post("/api/subscribers/9999/active", json={"active": True}).status_code == 404
    assert client.delete("/api/subscribers/9999").status_code == 404


# ---- the key security property: no raw token ever reaches the DB ----------
def test_raw_token_field_is_rejected_and_never_persisted(client):
    secret = "tk_supersecret123"
    r = client.post("/api/subscribers", json=_payload(ntfy_token="tk_supersecret123"))
    assert r.status_code == 422  # extra="forbid" rejects an actual-token field

    # nothing was written, and the secret appears in no column of the DB
    rows = client.store._conn.execute("SELECT * FROM subscribers").fetchall()
    assert rows == []
    dump = client.store._conn.execute(
        "SELECT group_concat(quote(name)||quote(ntfy_server)||quote(ntfy_topic)"
        "||quote(coalesce(ntfy_token_ref,''))) FROM subscribers").fetchone()[0]
    assert dump is None or secret not in dump


def test_token_ref_is_stored_but_no_token_field_leaks(client):
    client.post("/api/subscribers", json=_payload(ntfy_token_ref="NTFY_HOME"))
    s = client.get("/api/subscribers").json()[0]
    assert s["ntfy_token_ref"] == "NTFY_HOME"
    assert "ntfy_token" not in s  # only the reference is ever serialized


# ---- validation ----------------------------------------------------------
@pytest.mark.parametrize("over", [
    {"lat": 200}, {"lon": -999}, {"radius_km": -1}, {"radius_km": 0},
    {"name": ""}, {"units": "furlongs"},
])
def test_validation_rejects_bad_input(client, over):
    assert client.post("/api/subscribers", json=_payload(**over)).status_code == 422


def test_blank_topic_is_watch_only(client):
    """A blank ntfy_topic is accepted - the location is tracked/shown but never
    notified (so you can run without ntfy)."""
    r = client.post("/api/subscribers", json=_payload(ntfy_topic=""))
    assert r.status_code == 201
    assert r.json()["notify"] is False
    # a topic'd location reports notify=True
    r2 = client.post("/api/subscribers", json=_payload(name="alerted"))
    assert r2.json()["notify"] is True


# ---- test-ntfy: confirm a setup before saving a watched location ----------
def test_test_ntfy_sends_to_the_given_server_and_topic(sink_client):
    sink = RecordingSink(ok=True)
    c = sink_client(sink)
    r = c.post("/api/test-ntfy", json={
        "ntfy_server": "https://ntfy.example", "ntfy_topic": "my-sondes-7a3f"})
    assert r.status_code == 200
    assert r.json() == {"ok": True, "note": None}
    # the message went to exactly the server/topic from the request, not a default
    assert len(sink.sent) == 1
    msg = sink.sent[0]
    assert msg.server == "https://ntfy.example"
    assert msg.topic == "my-sondes-7a3f"
    assert msg.token_ref is None  # no token given → unauthenticated


def test_test_ntfy_failure_is_502(sink_client):
    c = sink_client(RecordingSink(ok=False))
    r = c.post("/api/test-ntfy", json={
        "ntfy_server": "https://ntfy.sh", "ntfy_topic": "nope"})
    assert r.status_code == 502
    assert "didn't accept" in r.json()["detail"]


@pytest.mark.parametrize("body", [
    {"ntfy_topic": "t"},                       # missing server
    {"ntfy_server": "", "ntfy_topic": "t"},    # blank server
    {"ntfy_server": "https://ntfy.sh"},        # missing topic
    {"ntfy_server": "https://ntfy.sh", "ntfy_topic": ""},  # blank topic
])
def test_test_ntfy_requires_explicit_server_and_topic(sink_client, body):
    sink = RecordingSink(ok=True)
    c = sink_client(sink)
    assert c.post("/api/test-ntfy", json=body).status_code == 422
    assert sink.sent == []  # validation fails before any send is attempted


def test_test_ntfy_raw_token_field_is_rejected(sink_client):
    """A raw token in the body is a 422 (extra='forbid') - only a ref is allowed,
    mirroring the subscriber endpoint's no-secret rule."""
    sink = RecordingSink(ok=True)
    c = sink_client(sink)
    r = c.post("/api/test-ntfy", json={
        "ntfy_server": "https://ntfy.sh", "ntfy_topic": "t",
        "ntfy_token": "tk_supersecret"})
    assert r.status_code == 422
    assert sink.sent == []


def test_test_ntfy_saved_token_ref_is_used(sink_client):
    sink = RecordingSink(ok=True)
    c = sink_client(sink)
    c.put("/api/tokens/test-tok", json={"token": "tk_value"})
    r = c.post("/api/test-ntfy", json={
        "ntfy_server": "https://ntfy.sh", "ntfy_topic": "t",
        "ntfy_token_ref": "test-tok"})
    assert r.status_code == 200
    assert r.json()["note"] is None  # token saved → no warning
    assert sink.sent[0].token_ref == "test-tok"  # ref passed through for auth


def test_test_ntfy_unsaved_token_ref_sends_unauth_and_warns(sink_client):
    sink = RecordingSink(ok=True)
    c = sink_client(sink)
    r = c.post("/api/test-ntfy", json={
        "ntfy_server": "https://ntfy.sh", "ntfy_topic": "t",
        "ntfy_token_ref": "absent-tok"})
    assert r.status_code == 200
    assert "absent-tok" in r.json()["note"]  # warns no such token is saved
    assert sink.sent[0].token_ref is None  # sent without auth (don't fake a token)


# ---- ntfy tokens: write-only lifecycle -------------------------------------
def test_token_save_list_delete_never_echoes_value(client):
    secret = "tk_supersecret999"
    r = client.put("/api/tokens/home", json={"token": secret})
    assert r.status_code == 200
    assert r.json()["name"] == "home"
    assert r.json()["hint"] == "…t999"       # last 4 only
    assert secret not in r.text              # the value is never echoed back

    listing = client.get("/api/tokens")
    assert [t["name"] for t in listing.json()] == ["home"]
    assert secret not in listing.text
    assert "token" not in listing.json()[0]

    # but the send path can read it (this is what the daemon's sink calls),
    # bound to the default server's origin
    assert client.store.get_ntfy_token("home") == {"token": secret,
                                                   "server": "https://ntfy.sh"}
    assert listing.json()[0]["server"] == "https://ntfy.sh"

    # same name = replace (rotation), here also re-binding the server
    client.put("/api/tokens/home", json={"token": "tk_rotated_abcd",
                                         "server": "https://NTFY.example.com:443/base/"})
    assert client.get("/api/tokens").json()[0]["hint"] == "…abcd"
    assert client.store.get_ntfy_token("home") == {
        "token": "tk_rotated_abcd", "server": "https://ntfy.example.com"}

    assert client.delete("/api/tokens/home").json() == {"deleted": "home"}
    assert client.delete("/api/tokens/home").status_code == 404
    assert client.get("/api/tokens").json() == []


def test_token_delete_refused_while_referenced(client):
    client.put("/api/tokens/home", json={"token": "tk_x"})
    r = client.post("/api/subscribers", json=_payload(ntfy_token_ref="home"))
    sid = r.json()["id"]

    r = client.delete("/api/tokens/home")
    assert r.status_code == 409
    assert "watched location" in r.json()["detail"]

    client.delete(f"/api/subscribers/{sid}")
    assert client.delete("/api/tokens/home").status_code == 200


@pytest.mark.parametrize("bad", [
    {"token": ""},                             # blank value
    {"token": "x", "name": "smuggled"},        # extra field
    {},                                        # missing value
])
def test_token_validation_rejects_bad_body(client, bad):
    assert client.put("/api/tokens/home", json=bad).status_code == 422


def test_token_name_charset_is_validated(client):
    # %20 = space: path-reachable but rejected by the name rule
    assert client.put("/api/tokens/bad%20name",
                      json={"token": "tk_x"}).status_code == 422
    assert client.put("/api/tokens/" + "a" * 65,
                      json={"token": "tk_x"}).status_code == 422


def test_tokens_require_a_session():
    store = Store(":memory:")
    try:
        c = TestClient(create_app(Config(), store))  # deliberately no login()
        assert c.get("/api/tokens").status_code == 401
        assert c.put("/api/tokens/home",
                     json={"token": "tk_x"}).status_code == 401
    finally:
        store.close()


# ---- dashboard reads -----------------------------------------------------
def _seed_flight_pred_alert(store):
    store.add_subscriber(Subscriber(
        name="bob", lat=45.0, lon=7.0, radius_km=20,
        ntfy_server="https://ntfy.sh", ntfy_topic="bob"))
    store.upsert_flight({
        "serial": "S1", "launch_day": "2026-06-07", "type": "RS41", "state": "DESCENT",
        "first_seen": "2026-06-07T00:00:00+00:00", "last_seen": "2026-06-07T00:10:00+00:00",
        "launch_lat": 45.0, "launch_lon": 7.0, "burst_alt": 30000.0, "max_alt": 30000.0,
        "last_lat": 45.1, "last_lon": 7.2, "last_alt": 8000.0,
    })
    store.save_prediction(Prediction(
        serial="S1", launch_day=date(2026, 6, 7),
        predicted_at=datetime(2026, 6, 7, 0, 11, tzinfo=timezone.utc),
        land_lat=45.5, land_lon=7.6,
        land_eta=datetime(2026, 6, 7, 0, 40, tzinfo=timezone.utc),
        source=PredictionSource.MEASURED, uncertainty_radius_km=2.5))
    store.record_alert(subscriber_id=1, serial="S1", launch_day=date(2026, 6, 7),
                       alert_type=AlertType.INBOUND, distance_km=8.0,
                       land_lat=45.5, land_lon=7.6,
                       sent_at=datetime(2026, 6, 7, 0, 11, tzinfo=timezone.utc))


def test_flights_endpoint_nests_prediction(client):
    _seed_flight_pred_alert(client.store)
    rows = client.get("/api/flights").json()
    assert len(rows) == 1
    assert rows[0]["serial"] == "S1"
    assert rows[0]["prediction"]["land_lat"] == 45.5


def test_alerts_endpoint_joins_names(client):
    _seed_flight_pred_alert(client.store)
    body = client.get("/api/alerts").json()
    assert body["total"] == 1
    rows = body["items"]
    assert rows[0]["subscriber_name"] == "bob"
    assert rows[0]["flight_type"] == "RS41"
    assert rows[0]["alert_type"] == "INBOUND"


def test_alerts_clear_endpoint(client):
    store = client.store
    _seed_flight_pred_alert(store)  # S1 is in DESCENT - its alert row stays
    store.upsert_flight({"serial": "S0", "launch_day": "2026-06-06",
                         "state": "LANDED", "type": "RS41"})
    store.record_alert(subscriber_id=1, serial="S0", launch_day=date(2026, 6, 6),
                       alert_type=AlertType.LANDED, distance_km=3.0,
                       land_lat=45.2, land_lon=7.2,
                       sent_at=datetime(2026, 6, 6, 0, 30, tzinfo=timezone.utc))
    assert client.get("/api/alerts").json()["total"] == 2

    r = client.delete("/api/alerts")
    assert r.status_code == 200
    assert r.json() == {"deleted": 1}
    # the airborne flight's row is kept (it doubles as the de-dup record)
    assert [a["serial"] for a in client.get("/api/alerts").json()["items"]] == ["S1"]


def test_alerts_pagination(client):
    store = client.store
    day = date(2026, 6, 7)
    # 12 alerts, each a minute apart so the newest-first order is deterministic
    for i in range(12):
        store.record_alert(
            subscriber_id=1, serial=f"S{i:02d}", launch_day=day,
            alert_type=AlertType.INBOUND, distance_km=float(i),
            land_lat=45.0, land_lon=7.0,
            sent_at=datetime(2026, 6, 7, 0, i, tzinfo=timezone.utc))

    # Default page: 10 newest (S11 down to S02), total reports the full history.
    page1 = client.get("/api/alerts").json()
    assert page1["total"] == 12 and page1["limit"] == 10 and page1["offset"] == 0
    assert [a["serial"] for a in page1["items"]] == [f"S{i:02d}" for i in range(11, 1, -1)]

    # Second page: the 2 oldest, in the same newest-first order.
    page2 = client.get("/api/alerts?limit=10&offset=10").json()
    assert page2["offset"] == 10
    assert [a["serial"] for a in page2["items"]] == ["S01", "S00"]


def test_map_feature_collection(client):
    _seed_flight_pred_alert(client.store)
    fc = client.get("/api/map").json()
    assert fc["type"] == "FeatureCollection"
    by_kind = {}
    for f in fc["features"]:
        by_kind.setdefault(f["properties"]["kind"], []).append(f)
    assert set(by_kind) == {"launch", "flight", "prediction", "subscriber"}

    # GeoJSON coordinates are [lon, lat] - assert the order is right
    flight = by_kind["flight"][0]
    assert flight["geometry"]["coordinates"] == [7.2, 45.1]  # [lon, lat]
    launch = by_kind["launch"][0]  # where the flight started (from launch_lat/lon)
    assert launch["geometry"]["coordinates"] == [7.0, 45.0]
    assert launch["properties"]["serial"] == "S1"
    pred = by_kind["prediction"][0]
    assert pred["geometry"]["coordinates"] == [7.6, 45.5]
    assert pred["properties"]["uncertainty_radius_km"] == 2.5
    sub = by_kind["subscriber"][0]
    assert sub["geometry"]["coordinates"] == [7.0, 45.0]
    assert sub["properties"]["radius_km"] == 20.0


def test_map_includes_flown_track(client):
    store = client.store
    _seed_flight_pred_alert(store)  # active flight S1 (DESCENT) on 2026-06-07
    day = date(2026, 6, 7)
    for t, lat, lon, alt in [(0.0, 45.0, 7.0, 200.0), (60.0, 45.05, 7.1, 9000.0),
                             (120.0, 45.1, 7.2, 8000.0)]:
        store.append_track_point("S1", day, t, lat, lon, alt)

    fc = client.get("/api/map").json()
    track = [f for f in fc["features"] if f["properties"]["kind"] == "track"]
    assert len(track) == 1
    assert track[0]["geometry"]["type"] == "LineString"
    # store [lat, lon, alt] → GeoJSON [lon, lat], launch point first
    assert track[0]["geometry"]["coordinates"][0] == [7.0, 45.0]
    assert track[0]["properties"]["serial"] == "S1"
    # S1 has a recorded burst → the track carries the observed burst point:
    # placed at the apogee breadcrumb, altitude from the recorded burst_alt
    assert track[0]["properties"]["burst_lat"] == 45.05
    assert track[0]["properties"]["burst_lon"] == 7.1
    assert track[0]["properties"]["burst_alt"] == 30000.0


def test_map_track_without_recorded_burst_has_no_burst_point(client):
    store = client.store
    day = date(2026, 6, 7)
    # still ascending: no burst recorded, so no burst marker on its track
    store.upsert_flight({
        "serial": "A1", "launch_day": day.isoformat(), "type": "RS41",
        "state": "ASCENT", "first_seen": "2026-06-07T00:00:00+00:00",
        "last_seen": "2026-06-07T00:10:00+00:00", "launch_lat": 45.0,
        "launch_lon": 7.0, "burst_alt": None, "max_alt": 9000.0,
        "last_lat": 45.05, "last_lon": 7.1, "last_alt": 9000.0,
    })
    for t, lat, lon, alt in [(0.0, 45.0, 7.0, 200.0), (60.0, 45.05, 7.1, 9000.0)]:
        store.append_track_point("A1", day, t, lat, lon, alt)

    fc = client.get("/api/map").json()
    track = [f for f in fc["features"] if f["properties"]["kind"] == "track"][0]
    assert "burst_lat" not in track["properties"]


def test_map_includes_predicted_path_and_landing(client):
    store = client.store
    _seed_flight_pred_alert(store)
    # a predicted path for the active flight (stored as [lat, lon, alt])
    store.save_prediction(Prediction(
        serial="S1", launch_day=date(2026, 6, 7),
        predicted_at=datetime(2026, 6, 7, 0, 12, tzinfo=timezone.utc),
        land_lat=45.5, land_lon=7.6,
        land_eta=datetime(2026, 6, 7, 0, 40, tzinfo=timezone.utc),
        source=PredictionSource.MEASURED, uncertainty_radius_km=2.5,
        path=[(45.1, 7.2, 8000.0), (45.3, 7.4, 4000.0), (45.5, 7.6, 200.0)]))
    # an actual recorded landing (a different, landed flight)
    store.record_landing("S2", date(2026, 6, 6), land_lat=46.0, land_lon=8.0,
                         land_alt=210.0, landed_at=datetime(2026, 6, 6, 1, 0, tzinfo=timezone.utc),
                         detected_by="telemetry")

    fc = client.get("/api/map").json()
    by_kind = {}
    for f in fc["features"]:
        by_kind.setdefault(f["properties"]["kind"], []).append(f)
    assert {"path", "landing"} <= set(by_kind)

    path = by_kind["path"][0]
    assert path["geometry"]["type"] == "LineString"
    # [lat, lon, alt] in store → [lon, lat] in GeoJSON
    assert path["geometry"]["coordinates"][0] == [7.2, 45.1]
    assert path["properties"]["serial"] == "S1"
    # a descent prediction has no predicted burst point
    assert "burst_lat" not in path["properties"]

    landing = by_kind["landing"][0]
    assert landing["geometry"]["coordinates"] == [8.0, 46.0]
    assert landing["properties"]["serial"] == "S2"
    assert landing["properties"]["detected_by"] == "telemetry"


def test_map_preburst_path_carries_predicted_burst(client):
    store = client.store
    day = date(2026, 6, 7)
    store.upsert_flight({
        "serial": "A1", "launch_day": day.isoformat(), "type": "RS41",
        "state": "ASCENT", "first_seen": "2026-06-07T00:00:00+00:00",
        "last_seen": "2026-06-07T00:10:00+00:00", "launch_lat": 45.0,
        "launch_lon": 7.0, "burst_alt": None, "max_alt": 9000.0,
        "last_lat": 45.05, "last_lon": 7.1, "last_alt": 9000.0,
    })
    store.save_prediction(Prediction(
        serial="A1", launch_day=day,
        predicted_at=datetime(2026, 6, 7, 0, 12, tzinfo=timezone.utc),
        land_lat=45.5, land_lon=7.6,
        land_eta=datetime(2026, 6, 7, 1, 40, tzinfo=timezone.utc),
        source=PredictionSource.GFS, uncertainty_radius_km=12.0,
        burst_lat=45.2, burst_lon=7.3, burst_alt=31000.0,
        path=[(45.05, 7.1, 9000.0), (45.2, 7.3, 31000.0), (45.5, 7.6, 200.0)]))

    fc = client.get("/api/map").json()
    path = [f for f in fc["features"] if f["properties"]["kind"] == "path"][0]
    assert path["properties"]["burst_lat"] == 45.2
    assert path["properties"]["burst_lon"] == 7.3
    assert path["properties"]["burst_alt"] == 31000.0


def test_map_track_extends_to_live_fix(client):
    """The breadcrumb table is downsampled, so its last point trails the
    per-frame flight marker; the track feature must be stitched to the marker
    so the line never visibly lags the balloon."""
    store = client.store
    _seed_flight_pred_alert(store)  # S1's live fix is (45.1, 7.2)
    day = date(2026, 6, 7)
    # breadcrumbs stop short of the live fix (downsampling lag)
    for t, lat, lon, alt in [(0.0, 45.0, 7.0, 200.0), (60.0, 45.05, 7.1, 9000.0)]:
        store.append_track_point("S1", day, t, lat, lon, alt)

    fc = client.get("/api/map").json()
    track = [f for f in fc["features"] if f["properties"]["kind"] == "track"][0]
    coords = track["geometry"]["coordinates"]
    assert coords[-1] == [7.2, 45.1]  # appended live fix, [lon, lat]
    assert len(coords) == 3

    # a breadcrumb AT the live fix is not duplicated
    store.append_track_point("S1", day, 120.0, 45.1, 7.2, 8000.0)
    fc = client.get("/api/map").json()
    track = [f for f in fc["features"] if f["properties"]["kind"] == "track"][0]
    assert track["geometry"]["coordinates"][-1] == [7.2, 45.1]
    assert len(track["geometry"]["coordinates"]) == 3


def test_map_path_starts_at_live_fix(client):
    """The stored predicted path starts where the sonde was at prediction
    time; by the next map refresh the sonde has moved on. The already-flown
    part (here just the stale first vertex, the point nearest the sonde) is
    trimmed and the line anchored at the marker, so the dashed line connects
    to the balloon without doubling back."""
    store = client.store
    _seed_flight_pred_alert(store)  # S1's live fix is (45.1, 7.2)
    store.save_prediction(Prediction(
        serial="S1", launch_day=date(2026, 6, 7),
        predicted_at=datetime(2026, 6, 7, 0, 12, tzinfo=timezone.utc),
        land_lat=45.5, land_lon=7.6,
        land_eta=datetime(2026, 6, 7, 0, 40, tzinfo=timezone.utc),
        source=PredictionSource.MEASURED, uncertainty_radius_km=2.5,
        path=[(45.08, 7.15, 8500.0), (45.3, 7.4, 4000.0), (45.5, 7.6, 200.0)]))

    fc = client.get("/api/map").json()
    path = [f for f in fc["features"] if f["properties"]["kind"] == "path"][0]
    coords = path["geometry"]["coordinates"]
    assert coords[0] == [7.2, 45.1]  # stale start replaced by the live fix
    assert coords[1:] == [[7.4, 45.3], [7.6, 45.5]]


def test_map_path_trims_flown_points(client):
    """A fast sonde overtakes several stored path points between prediction
    runs. Anchoring the marker to the stale head used to draw a V doubling
    back to points already behind the sonde; instead everything up to the
    point nearest the sonde (by ground distance + altitude) is trimmed."""
    store = client.store
    _seed_flight_pred_alert(store)  # S1's live fix is (45.1, 7.2) at 8000 m
    store.save_prediction(Prediction(
        serial="S1", launch_day=date(2026, 6, 7),
        predicted_at=datetime(2026, 6, 7, 0, 12, tzinfo=timezone.utc),
        land_lat=45.5, land_lon=7.6,
        land_eta=datetime(2026, 6, 7, 0, 40, tzinfo=timezone.utc),
        source=PredictionSource.MEASURED, uncertainty_radius_km=2.5,
        path=[(44.9, 6.9, 12000.0), (45.0, 7.05, 10000.0),
              (45.09, 7.19, 8100.0),  # nearest to the sonde - already passed
              (45.3, 7.4, 4000.0), (45.5, 7.6, 200.0)]))

    fc = client.get("/api/map").json()
    path = [f for f in fc["features"] if f["properties"]["kind"] == "path"][0]
    coords = path["geometry"]["coordinates"]
    # flown-past points gone; the line leaves the marker forward only
    assert coords == [[7.2, 45.1], [7.4, 45.3], [7.6, 45.5]]


def test_accuracy_endpoint(client):
    store = client.store
    store.record_landing("ACC1", date(2026, 6, 7), land_lat=45.50, land_lon=7.60,
                         land_alt=210.0, landed_at=datetime(2026, 6, 7, 0, 40, tzinfo=timezone.utc),
                         detected_by="telemetry")
    # two predictions: a far early one, a near final one
    for minute, lat, alt in [(10, 45.9, 9000.0), (39, 45.51, 500.0)]:
        store.save_prediction(Prediction(
            serial="ACC1", launch_day=date(2026, 6, 7),
            predicted_at=datetime(2026, 6, 7, 0, minute, tzinfo=timezone.utc),
            land_lat=lat, land_lon=7.60,
            land_eta=datetime(2026, 6, 7, 0, 40, tzinfo=timezone.utc),
            source=PredictionSource.MEASURED, uncertainty_radius_km=5.0,
            alt_at_pred=alt))

    # ...and an estimate from before the burst, on the way up through 3 km:
    # tens of km off, and none of the descent numbers' business
    store.save_prediction(Prediction(
        serial="ACC1", launch_day=date(2026, 6, 7),
        predicted_at=datetime(2026, 6, 7, 0, 2, tzinfo=timezone.utc),
        land_lat=45.9, land_lon=8.0,
        land_eta=datetime(2026, 6, 7, 0, 40, tzinfo=timezone.utc),
        source=PredictionSource.MEASURED, uncertainty_radius_km=5.0,
        alt_at_pred=3000.0, kind="preburst"))

    body = client.get("/api/accuracy").json()
    assert body["summary"]["n_flights"] == 1
    assert body["summary"]["n_predictions"] == 2
    assert body["summary"]["mean_final_error_km"] is not None
    pre = body["summary"]["preburst"]
    assert pre["n_predictions"] == 1
    assert pre["bucket_counts"]["2-5km"] == 1
    assert pre["bucket_median_error_km"]["2-5km"] > 30.0
    assert body["summary"]["bucket_counts"]["2-5km"] == 0
    assert body["summary"]["bucket_median_error_km"]["0-2km"] is not None
    # error is bucketed by altitude-at-prediction (the convergence view the UI shows):
    # one prediction at 9000 m → 5-10km bucket, one at 500 m → 0-2km bucket
    assert body["summary"]["bucket_counts"]["5-10km"] == 1
    assert body["summary"]["bucket_counts"]["0-2km"] == 1
    assert body["summary"]["bucket_mean_error_km"]["0-2km"] is not None
    flights = body["flights"]
    assert len(flights) == 1 and flights[0]["serial"] == "ACC1"
    # final (newest) prediction was the close one → small final error
    assert flights[0]["final_error_km"] < 2.0
    # launch_day rides along so the dashboard can link to the history view
    assert flights[0]["launch_day"] == "2026-06-07"


def test_accuracy_endpoint_empty(client):
    body = client.get("/api/accuracy").json()
    assert body["summary"] is None and body["flights"] == []


def test_accuracy_pagination(client):
    store = client.store
    day = date(2026, 6, 7)
    # 3 scored flights, landing times a minute apart (newest-first ordering)
    for i in range(3):
        serial = f"ACC{i}"
        store.record_landing(serial, day, land_lat=45.5, land_lon=7.6, land_alt=210.0,
                             landed_at=datetime(2026, 6, 7, 0, i, tzinfo=timezone.utc),
                             detected_by="telemetry")
        store.save_prediction(Prediction(
            serial=serial, launch_day=day,
            predicted_at=datetime(2026, 6, 7, 0, i, tzinfo=timezone.utc),
            land_lat=45.6, land_lon=7.6,
            land_eta=datetime(2026, 6, 7, 0, 40, tzinfo=timezone.utc),
            source=PredictionSource.MEASURED, uncertainty_radius_km=5.0, alt_at_pred=500.0))

    page1 = client.get("/api/accuracy?limit=2&offset=0").json()
    # summary spans all 3 flights even though the page shows 2; total is the full count
    assert page1["summary"]["n_flights"] == 3
    assert page1["total"] == 3 and page1["offset"] == 0
    assert [f["serial"] for f in page1["flights"]] == ["ACC2", "ACC1"]

    page2 = client.get("/api/accuracy?limit=2&offset=2").json()
    assert page2["summary"]["n_flights"] == 3  # unchanged by paging
    assert [f["serial"] for f in page2["flights"]] == ["ACC0"]


def test_accuracy_clear_endpoint(client):
    store = client.store
    day = date(2026, 6, 7)

    def _pred(serial):
        return Prediction(
            serial=serial, launch_day=day,
            predicted_at=datetime(2026, 6, 7, 0, 10, tzinfo=timezone.utc),
            land_lat=45.5, land_lon=7.6,
            land_eta=datetime(2026, 6, 7, 0, 40, tzinfo=timezone.utc),
            source=PredictionSource.MEASURED, uncertainty_radius_km=5.0,
            alt_at_pred=5000.0, path=[(45.6, 7.5, 5000.0), (45.5, 7.6, 200.0)])

    store.upsert_flight({"serial": "ACC1", "launch_day": day.isoformat(),
                         "state": "LANDED", "type": "RS41"})
    store.upsert_flight({"serial": "ACT1", "launch_day": day.isoformat(),
                         "state": "DESCENT", "type": "RS41"})
    store.save_prediction(_pred("ACC1"))
    store.save_prediction(_pred("ACT1"))
    store.record_landing("ACC1", day, land_lat=45.5, land_lon=7.6, land_alt=210.0,
                         landed_at=datetime(2026, 6, 7, 0, 40, tzinfo=timezone.utc),
                         detected_by="telemetry")
    assert client.get("/api/accuracy").json()["summary"] is not None

    r = client.delete("/api/accuracy")
    assert r.status_code == 200
    assert r.json()["deleted"] == {"landings": 1, "predictions": 1}

    body = client.get("/api/accuracy").json()
    assert body["summary"] is None and body["flights"] == []
    # only the finished flight's records were wiped; the active flight keeps
    # its current prediction + predicted path for the live map
    assert store.latest_prediction("ACC1", day) is None
    assert store.latest_prediction("ACT1", day) is not None
    assert [p["serial"] for p in store.latest_paths_for_active()] == ["ACT1"]


# ---- per-flight prediction history ----------------------------------------
def _save_pred(store, serial, day, minute, lat, lon, alt=None):
    store.save_prediction(Prediction(
        serial=serial, launch_day=day,
        predicted_at=datetime(2026, 6, 7, 0, minute, tzinfo=timezone.utc),
        land_lat=lat, land_lon=lon,
        land_eta=datetime(2026, 6, 7, 0, 40, tzinfo=timezone.utc),
        source=PredictionSource.MEASURED, uncertainty_radius_km=2.5,
        alt_at_pred=alt))


def test_history_unknown_flight_404_bad_date_422(client):
    assert client.get("/api/flights/NOPE/2026-06-07/history").status_code == 404
    assert client.get("/api/flights/S1/not-a-date/history").status_code == 422


def test_history_flying_drifts_vs_latest_prediction(client):
    store = client.store
    _seed_flight_pred_alert(store)  # DESCENT flight S1, first pred at (45.5, 7.6)
    day = date(2026, 6, 7)
    _save_pred(store, "S1", day, 20, 45.52, 7.62, alt=5000.0)
    _save_pred(store, "S1", day, 30, 45.55, 7.65, alt=2000.0)

    body = client.get("/api/flights/S1/2026-06-07/history").json()
    assert body["distance_reference"] == "latest_prediction"
    assert body["landing"] is None
    assert body["track"] == []  # active flight: its track is already on the map
    preds = body["predictions"]
    assert len(preds) == 3
    assert [p["predicted_at"] for p in preds] == sorted(p["predicted_at"] for p in preds)
    # latest prediction measured against itself → 0; earlier ones drift from it
    assert preds[-1]["distance_km"] == pytest.approx(0.0)
    assert preds[0]["distance_km"] == pytest.approx(
        haversine_km(45.5, 7.6, 45.55, 7.65))


def test_history_landed_scores_vs_actual_landing(client):
    store = client.store
    day = date(2026, 6, 7)
    store.upsert_flight({"serial": "L1", "launch_day": day.isoformat(),
                         "state": "LANDED", "type": "RS41", "burst_alt": 9500.0})
    _save_pred(store, "L1", day, 10, 45.9, 7.6, alt=9000.0)
    _save_pred(store, "L1", day, 39, 45.51, 7.6, alt=500.0)
    store.record_landing("L1", day, land_lat=45.5, land_lon=7.6, land_alt=210.0,
                         landed_at=datetime(2026, 6, 7, 0, 40, tzinfo=timezone.utc),
                         detected_by="telemetry")
    for t, lat, lon, alt in [(0.0, 45.0, 7.0, 200.0), (60.0, 45.3, 7.3, 9000.0),
                             (120.0, 45.5, 7.6, 300.0)]:
        store.append_track_point("L1", day, t, lat, lon, alt)

    body = client.get("/api/flights/L1/2026-06-07/history").json()
    assert body["distance_reference"] == "landing"
    assert body["landing"]["land_lat"] == 45.5
    # landed flight ships its flown track (nothing else draws it on the map)
    assert body["track"][0] == [45.0, 7.0, 200.0]
    # ... and its observed burst point: the apogee breadcrumb, at the
    # recorded burst altitude
    assert body["burst"] == {"lat": 45.3, "lon": 7.3, "alt": 9500.0}
    preds = body["predictions"]
    assert preds[0]["distance_km"] == pytest.approx(haversine_km(45.9, 7.6, 45.5, 7.6))
    assert preds[-1]["distance_km"] == pytest.approx(haversine_km(45.51, 7.6, 45.5, 7.6))


def test_history_flight_without_predictions(client):
    client.store.upsert_flight({"serial": "N1", "launch_day": "2026-06-07",
                                "state": "ASCENT", "type": "RS41"})
    body = client.get("/api/flights/N1/2026-06-07/history").json()
    assert body["predictions"] == []
    assert body["distance_reference"] is None
    assert body["landing"] is None
    assert body["burst"] is None   # no track shipped, no recorded burst


def test_history_etag_lets_unchanged_polls_revalidate(client):
    """The dashboard re-polls an open history panel every 15 s; unchanged data
    must come back as a bodyless 304, and any change must invalidate the ETag."""
    store = client.store
    day = date(2026, 6, 7)
    store.upsert_flight({"serial": "E1", "launch_day": day.isoformat(),
                         "state": "DESCENT", "type": "RS41"})
    _save_pred(store, "E1", day, 10, 45.9, 7.6, alt=9000.0)

    r1 = client.get("/api/flights/E1/2026-06-07/history")
    assert r1.status_code == 200
    etag = r1.headers["etag"]
    # no-cache = cache-but-revalidate, so the browser polls with If-None-Match
    assert r1.headers["cache-control"] == "private, no-cache"

    r2 = client.get("/api/flights/E1/2026-06-07/history",
                    headers={"If-None-Match": etag})
    assert r2.status_code == 304
    assert r2.content == b""

    # a new prediction changes the payload → full 200 under a new ETag
    _save_pred(store, "E1", day, 20, 45.5, 7.7, alt=5000.0)
    r3 = client.get("/api/flights/E1/2026-06-07/history",
                    headers={"If-None-Match": etag})
    assert r3.status_code == 200
    assert r3.headers["etag"] != etag
    assert len(r3.json()["predictions"]) == 2


# ---- SSE doorbell endpoint (/api/events) ----------------------------------
# This Starlette's TestClient buffers the *whole* response before returning
# (it runs the ASGI app to completion), so an infinite SSE stream would hang a
# plain client.get("/api/events"). We therefore drive the GET on a worker thread
# and let the generator terminate by closing the bus, then read the buffered
# body. (The live-socket streaming path is what the design doc verified against
# real uvicorn; this asserts the wire format + wiring without a real socket.)
def _drain_events(client, bus, publishes, settle=0.2):
    box = {}

    def run():
        box["r"] = client.get("/api/events")

    t = threading.Thread(target=run)
    t.start()
    deadline = time.time() + 5
    while not bus._clients and time.time() < deadline:  # wait until the generator registers
        time.sleep(0.005)
    publishes()
    time.sleep(settle)          # let the debounce flush + delivery happen
    bus.close()                 # wake the generator so it exits and the body completes
    t.join(timeout=5)
    assert not t.is_alive(), "SSE generator did not terminate on bus.close()"
    return box["r"].text


def _sse_app():
    store = Store(":memory:")
    bus = EventBus(debounce=0.01)   # tighter than prod so tests don't wait a second
    app = create_app(Config(), store, bus=bus)
    return app, store, bus


def test_events_requires_a_session():
    """/api/events lives under /api/*, so the RequireSession guard 401s an
    unauthenticated open before the generator ever starts (a fast, non-streaming
    response - no hang)."""
    store = Store(":memory:")
    try:
        with TestClient(create_app(Config(), store)) as c:  # deliberately no login()
            assert c.get("/api/events").status_code == 401
    finally:
        store.close()


def test_events_delivers_doorbell_with_a_data_line():
    app, store, bus = _sse_app()
    try:
        with TestClient(app) as c:
            login(c, store)
            body = _drain_events(c, bus, lambda: bus.publish("flights"))
    finally:
        store.close()
    assert "event: stats" in body     # liveness frame emitted on connect
    assert "event: flights" in body   # the published doorbell arrived
    assert "data: {}" in body         # every doorbell carries data={} (else it never fires)


def test_events_unregisters_the_client_on_disconnect():
    app, store, bus = _sse_app()
    try:
        with TestClient(app) as c:
            login(c, store)
            _drain_events(c, bus, lambda: bus.publish("flights"))
            assert bus._clients == set()   # the generator's finally ran unregister
    finally:
        store.close()


def test_events_app_keepalive_ticks_stats(monkeypatch):
    """With nothing changing, the endpoint still emits a periodic `event: stats`
    every STATS_TICK so the dashboard's "last frame age" line advances."""
    monkeypatch.setattr("tallyho.web.STATS_TICK", 0.1)
    app, store, bus = _sse_app()
    try:
        with TestClient(app) as c:
            login(c, store)
            body = _drain_events(c, bus, lambda: None, settle=0.45)
    finally:
        store.close()
    assert body.count("event: stats") >= 3   # connect frame + several timeout ticks


def test_events_fastapi_ping_keepalive(monkeypatch):
    """FastAPI's own `: ping` keepalive fires through our endpoint. The ping loop
    reads fastapi.routing._PING_INTERVAL (routing imports the name at module
    load), NOT fastapi.sse._PING_INTERVAL - patching the latter is a no-op."""
    monkeypatch.setattr("fastapi.routing._PING_INTERVAL", 0.1)
    monkeypatch.setattr("tallyho.web.STATS_TICK", 100.0)  # keep our stream silent so pings show
    app, store, bus = _sse_app()
    try:
        with TestClient(app) as c:
            login(c, store)
            body = _drain_events(c, bus, lambda: None, settle=0.35)
    finally:
        store.close()
    assert ": ping" in body


# ---- future-launch outlook --------------------------------------------------

def _seed_outlook(store, probs=None):
    from datetime import timedelta
    now = datetime.now(timezone.utc)
    launch = now + timedelta(hours=12)
    store.replace_outlook([{
        "site_id": "94120", "site_name": "Testville",
        "site_lat": 45.0, "site_lon": 7.0, "launch_time": launch,
        "land_lat": 45.1, "land_lon": 7.4,
        "land_eta": launch + timedelta(hours=2), "radius_km": 25.0,
        "burst_lat": 45.05, "burst_lon": 7.2, "burst_alt": 30000.0,
        "path": [[45.0, 7.0, 0.0], [45.05, 7.2, 30000.0], [45.1, 7.4, 0.0]],
        "probs": probs or {}, "n_members": 6,
        "gfs_cycle": now - timedelta(hours=6), "computed_at": now}])


def test_api_outlook_resolves_subscriber_names(client):
    sid = client.store.add_subscriber(Subscriber(
        name="alice", lat=45.0, lon=7.3, radius_km=100.0,
        ntfy_server="https://ntfy.sh", ntfy_topic="alice"))
    _seed_outlook(client.store, probs={sid: 0.42})
    data = client.get("/api/outlook").json()
    assert data["busy"] is False            # no worker wired = never busy
    assert data["progress"] is None
    assert data["total"] == 1               # sites, not launches
    assert data["gfs_cycle"] and data["computed_at"]   # uniform per refresh
    [site] = data["sites"]
    assert site["site_id"] == "94120" and site["site_name"] == "Testville"
    assert site["site_lat"] == 45.0 and site["site_lon"] == 7.0
    assert site["n_launches"] == 1 and site["p_max"] == 0.42
    [r] = site["rows"]
    assert r["probs"] == [{"id": sid, "name": "alice", "p": 0.42}]
    assert r["p_max"] == 0.42
    assert "path" not in r                      # the map carries trajectories
    assert "site_id" not in r                   # site fields live on the group
    assert r["launch_time"] and r["land_eta"]


def _seed_outlook_many(store, n):
    """n outlook rows an hour apart (soonest first: S0, S1, ...)."""
    from datetime import timedelta
    now = datetime.now(timezone.utc)
    store.replace_outlook([{
        "site_id": f"S{i}", "site_name": f"Site {i}",
        "site_lat": 45.0, "site_lon": 7.0,
        "launch_time": now + timedelta(hours=i + 1),
        "land_lat": 45.1, "land_lon": 7.4,
        "land_eta": now + timedelta(hours=i + 3), "radius_km": 25.0,
        "path": [[45.0, 7.0, 0.0], [45.05, 7.2, 30000.0], [45.1, 7.4, 0.0]],
        "probs": {}, "n_members": 6,
        "gfs_cycle": now, "computed_at": now} for i in range(n)])


def _seed_outlook_sites(store):
    """Three sites with interleaved launches (soonest first: B +1h, C +2h,
    A +3h; B's +6h row is later than everything on C and A's first, so any
    time-interleave or group split shows immediately)."""
    from datetime import timedelta
    now = datetime.now(timezone.utc)
    store.replace_outlook([{
        "site_id": sid, "site_name": f"Site {sid}",
        "site_lat": 45.0, "site_lon": 7.0,
        "launch_time": now + timedelta(hours=h),
        "land_lat": 45.1, "land_lon": 7.4,
        "land_eta": now + timedelta(hours=h + 2), "radius_km": 25.0,
        "path": [[45.0, 7.0, 0.0], [45.1, 7.4, 0.0]],
        "probs": {}, "n_members": 6,
        "gfs_cycle": now, "computed_at": now}
        for sid, h in [("A", 3), ("A", 5), ("B", 1), ("B", 6), ("C", 2)]])


def test_api_outlook_pages_by_site(client):
    # a wide watch area can hold thousands of launches - the table ships a
    # page of complete *sites* at a time (soonest launch first), so groups
    # never split across pages
    _seed_outlook_sites(client.store)
    data = client.get("/api/outlook?limit=2").json()
    assert data["total"] == 3 and data["limit"] == 2 and data["offset"] == 0
    assert [s["site_id"] for s in data["sites"]] == ["B", "C"]
    assert [s["n_launches"] for s in data["sites"]] == [2, 1]   # B whole
    b = data["sites"][0]["rows"]
    assert b[0]["launch_time"] < b[1]["launch_time"]
    last = client.get("/api/outlook?limit=2&offset=2").json()
    assert [s["site_id"] for s in last["sites"]] == ["A"]
    assert last["sites"][0]["n_launches"] == 2
    assert client.get("/api/outlook").json()["limit"] == 5      # default


def test_api_map_includes_outlook_features(client):
    _seed_outlook(client.store)
    fc = client.get("/api/map").json()
    kinds = {}
    for f in fc["features"]:
        kinds.setdefault(f["properties"]["kind"], []).append(f)
    assert len(kinds["outlook"]) == 1
    o = kinds["outlook"][0]
    assert o["geometry"]["coordinates"] == [7.4, 45.1]   # [lon, lat]
    assert o["properties"]["site_name"] == "Testville"
    assert o["properties"]["radius_km"] == 25.0
    path = kinds["outlook_path"][0]
    assert path["geometry"]["type"] == "LineString"
    assert path["geometry"]["coordinates"][0] == [7.0, 45.0]
    # the path names its launch + chance, so the map can pair it with the marker
    assert path["properties"]["launch_time"] == o["properties"]["launch_time"]
    assert path["properties"]["p_max"] == o["properties"]["p_max"]


def test_api_map_caps_outlook_features(client):
    # thousands of outlook polylines would swamp Leaflet - the map ships only
    # the soonest N launches
    _seed_outlook_many(client.store, 5)
    fc = client.get("/api/map?outlook_limit=2").json()
    kinds = {}
    for f in fc["features"]:
        kinds.setdefault(f["properties"]["kind"], []).append(f)
    assert [o["properties"]["site_id"] for o in kinds["outlook"]] == ["S0", "S1"]
    assert len(kinds["outlook_path"]) == 2


def test_api_outlook_refresh_calls_daemon_callback():
    calls = []
    cfg = Config()
    cfg.outlook.enabled = True
    store = Store(":memory:")
    try:
        c = TestClient(create_app(cfg, store, outlook_refresh=lambda: calls.append(1)))
        c.store = store
        login(c, store)
        r = c.post("/api/outlook/refresh")
        assert r.status_code == 200
        assert r.json() == {"requested": True, "busy": True}
        assert calls == [1]
    finally:
        store.close()


def test_api_outlook_refresh_noops_while_busy():
    calls = []
    cfg = Config()
    cfg.outlook.enabled = True
    store = Store(":memory:")
    try:
        c = TestClient(create_app(cfg, store,
                                  outlook_refresh=lambda: calls.append(1),
                                  outlook_status=lambda: {
                                      "busy": True,
                                      "progress": {"stage": "predict",
                                                   "done": 3, "total": 12}}))
        c.store = store
        login(c, store)
        r = c.post("/api/outlook/refresh")
        assert r.status_code == 200
        assert r.json() == {"requested": False, "busy": True}
        assert calls == []                       # in-flight refresh: no re-kick
        got = c.get("/api/outlook").json()
        assert got["busy"] is True               # button disabled
        # the stage tag passes straight through to the dashboard
        assert got["progress"] == {"stage": "predict", "done": 3, "total": 12}
    finally:
        store.close()


def test_api_outlook_refresh_rejects_disabled_and_standalone(client):
    # client fixture: outlook disabled, no callback wired
    r = client.post("/api/outlook/refresh")
    assert r.status_code == 409 and "disabled" in r.json()["detail"]
    cfg = Config()
    cfg.outlook.enabled = True
    store = Store(":memory:")
    try:
        c = TestClient(create_app(cfg, store))       # enabled, but no worker
        c.store = store
        login(c, store)
        r = c.post("/api/outlook/refresh")
        assert r.status_code == 409 and "daemon" in r.json()["detail"]
    finally:
        store.close()


# ---- ntfy destinations: validation + token binding ---------------------------
@pytest.mark.parametrize("server", [
    "file:///etc/passwd", "ftp://ntfy.sh", "ntfy.sh", "https://", "https://u:p@ntfy.sh",
    "https://ntfy.sh/?x=1", "javascript:alert(1)"])
def test_bad_ntfy_server_rejected_everywhere(sink_client, server):
    sink = RecordingSink(ok=True)
    c = sink_client(sink)
    assert c.post("/api/subscribers", json=_payload(ntfy_server=server)).status_code == 422
    assert c.post("/api/test-ntfy", json={"ntfy_server": server,
                                          "ntfy_topic": "t"}).status_code == 422
    assert c.put("/api/tokens/x", json={"token": "tk", "server": server}).status_code == 422
    assert sink.sent == []


@pytest.mark.parametrize("topic", ["../v1/account", "a/b", "t?x=1", "has space", "x" * 65])
def test_bad_ntfy_topic_rejected(sink_client, topic):
    c = sink_client(RecordingSink(ok=True))
    assert c.post("/api/subscribers", json=_payload(ntfy_topic=topic)).status_code == 422
    assert c.post("/api/test-ntfy", json={"ntfy_server": "https://ntfy.sh",
                                          "ntfy_topic": topic}).status_code == 422


def test_blank_topic_still_means_watch_only(client):
    assert client.post("/api/subscribers", json=_payload(ntfy_topic="")).status_code == 201


def test_token_cannot_be_steered_to_another_server(sink_client):
    """A saved token only ever goes to the origin it was saved for - not via a
    test send, not via a watched location pointed elsewhere."""
    sink = RecordingSink(ok=True)
    c = sink_client(sink)
    c.put("/api/tokens/home", json={"token": "tk_value", "server": "https://ntfy.example.com"})
    r = c.post("/api/test-ntfy", json={"ntfy_server": "https://attacker.example",
                                       "ntfy_topic": "t", "ntfy_token_ref": "home"})
    assert r.status_code == 422 and "ntfy.example.com" in r.json()["detail"]
    assert sink.sent == []
    r = c.post("/api/subscribers", json=_payload(ntfy_server="https://attacker.example",
                                                 ntfy_token_ref="home"))
    assert r.status_code == 422
    # the right server (any path under its origin) is fine
    r = c.post("/api/subscribers", json=_payload(ntfy_server="https://ntfy.example.com/",
                                                 ntfy_token_ref="home"))
    assert r.status_code == 201
    sid = r.json()["id"]
    r = c.put(f"/api/subscribers/{sid}", json=_payload(
        ntfy_server="https://attacker.example", ntfy_token_ref="home"))
    assert r.status_code == 422


def test_unbound_legacy_token_must_be_resaved(client):
    client.store._conn.execute(
        "INSERT INTO ntfy_tokens (name, token, updated_at, server) "
        "VALUES ('old', 'tk_old', '2026-01-01T00:00:00+00:00', NULL)")
    r = client.post("/api/subscribers", json=_payload(ntfy_token_ref="old"))
    assert r.status_code == 422 and "re-save" in r.json()["detail"]
    assert client.get("/api/tokens").json()[0]["server"] is None


def test_list_limits_are_clamped(client):
    assert client.get("/api/alerts?limit=1000000").json()["limit"] == 500
    assert client.get("/api/alerts?limit=-5&offset=-3").json()["offset"] == 0
    assert client.get("/api/flights?limit=99999999").status_code == 200


def test_get_endpoints_read_through_a_separate_connection(tmp_path):
    """File-backed stores hand the web UI a read-only second connection, so a
    long write transaction (a history-replay batch) can't block the
    dashboard - and the dashboard can't block ingest."""
    store = Store(tmp_path / "t.db")
    c = TestClient(create_app(Config(), store))
    login(c, store)
    seen = threading.Event()

    def hold_write_lock():
        with store.batch():           # holds the store's write lock
            seen.set()
            time.sleep(1.0)

    t = threading.Thread(target=hold_write_lock)
    t.start()
    seen.wait(5)
    t0 = time.monotonic()
    assert c.get("/api/map").status_code == 200
    assert time.monotonic() - t0 < 0.8   # didn't wait out the batch
    t.join()
    store.close()


# ---- per-location alert preferences ------------------------------------------
def test_subscriber_alert_preferences_round_trip(client):
    r = client.post("/api/subscribers", json=_payload(ntfy_token_ref=None))
    assert r.status_code == 201
    body = r.json()
    # defaults: every kind, no quiet hours, the global outlook threshold
    assert body["alert_types"] == ["outlook", "inbound", "update", "landed"]
    assert body["quiet_start"] is None and body["outlook_min_p"] is None
    sid = body["id"]
    r = client.put(f"/api/subscribers/{sid}", json=_payload(
        ntfy_token_ref=None, alert_types=["landed", "inbound"],
        quiet_start="22:30", quiet_end="07:00", outlook_min_p=0.4))
    assert r.status_code == 200, r.text
    got = client.get(f"/api/subscribers/{sid}").json()
    assert got["alert_types"] == ["inbound", "landed"]     # canonical order
    assert (got["quiet_start"], got["quiet_end"]) == ("22:30", "07:00")
    assert got["outlook_min_p"] == 0.4
    # blank strings clear quiet hours; [] = push nothing
    client.put(f"/api/subscribers/{sid}", json=_payload(
        ntfy_token_ref=None, alert_types=[], quiet_start="", quiet_end=""))
    got = client.get(f"/api/subscribers/{sid}").json()
    assert got["alert_types"] == [] and got["quiet_start"] is None


@pytest.mark.parametrize("over", [
    {"alert_types": ["sms"]},
    {"quiet_start": "25:00", "quiet_end": "07:00"},
    {"quiet_start": "7am", "quiet_end": "08:00"},
    {"quiet_start": "22:00"},                    # one without the other
    {"outlook_min_p": 1.5},
])
def test_subscriber_alert_preferences_validated(client, over):
    r = client.post("/api/subscribers", json=_payload(ntfy_token_ref=None, **over))
    assert r.status_code == 422, r.text


def test_alerts_carry_delivery_and_outlook_launch(client):
    from datetime import date, datetime, timezone

    from tallyho.models import AlertType

    st = client.store
    sid = st.add_subscriber(Subscriber(name="home", lat=45, lon=7, radius_km=30,
                                       ntfy_server="https://ntfy.sh", ntfy_topic="t"))
    now = datetime(2026, 6, 7, 12, tzinfo=timezone.utc)
    st.record_alert(sid, "10410@11:15", date(2026, 6, 8), AlertType.OUTLOOK, 40.0,
                    45.3, 7.2, now, delivery="pending",
                    detail={"site_id": "10410", "site_name": "Essen",
                            "launch_time": "2026-06-08T11:15:00+00:00", "p": 0.69})
    st.record_alert(sid, "S1", date(2026, 6, 7), AlertType.INBOUND, 4.0, 45, 7, now,
                    delivery="pending")
    st.set_alert_delivery([(sid, "S1", date(2026, 6, 7), "INBOUND")], "failed",
                          "HTTP 403 from the ntfy server")
    items = {a["alert_type"]: a for a in client.get("/api/alerts").json()["items"]}
    assert items["OUTLOOK"]["site_name"] == "Essen"
    assert items["OUTLOOK"]["launch_time"] == "2026-06-08T11:15:00+00:00"
    assert items["OUTLOOK"]["delivery"] == "pending"
    assert items["INBOUND"]["delivery"] == "failed"
    assert "403" in items["INBOUND"]["delivery_detail"]
    assert items["INBOUND"]["site_name"] is None


def test_outlook_reports_enabled_and_threshold(client):
    body = client.get("/api/outlook").json()
    assert body["enabled"] is False
    assert body["notify_probability"] == 0.15


def test_settings_sections_flag_advanced(client):
    secs = {s["name"]: s for s in client.get("/api/settings").json()["sections"]}
    assert secs["tracker"]["advanced"] is True
    assert secs["notify"]["advanced"] is False and secs[None]["advanced"] is False
    log_level = next(f for f in secs[None]["fields"] if f["key"] == "log_level")
    assert log_level["kind"] == "enum" and "DEBUG" in log_level["choices"]
