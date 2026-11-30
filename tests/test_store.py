"""Tests for SQLite persistence."""

import dataclasses
from datetime import date, datetime, timedelta, timezone

import pytest

import tallyho.store
from tallyho.models import AlertType, Prediction, PredictionSource, Subscriber
from tallyho.store import Store


@pytest.fixture
def store():
    s = Store(":memory:")
    yield s
    s.close()


def test_subscriber_crud(store):
    sid = store.add_subscriber(Subscriber(
        name="alice", lat=45.0, lon=7.0, radius_km=30,
        ntfy_server="https://ntfy.sh", ntfy_topic="alice-sondes",
        ntfy_token_ref="NTFY_ALICE",
    ))
    subs = store.list_subscribers()
    assert len(subs) == 1
    assert subs[0].name == "alice"
    assert subs[0].id == sid
    assert subs[0].ntfy_token_ref == "NTFY_ALICE"  # reference, not a token
    assert subs[0].units == "metric"               # default display units
    store.set_subscriber_active(sid, False)
    assert store.list_subscribers(active_only=True) == []
    assert len(store.list_subscribers(active_only=False)) == 1


def test_subscriber_update_get_delete(store):
    sid = store.add_subscriber(Subscriber(
        name="alice", lat=45.0, lon=7.0, radius_km=30,
        ntfy_server="https://ntfy.sh", ntfy_topic="alice-sondes",
    ))
    created = store.get_subscriber(sid)
    assert created is not None and created.created_at is not None

    ok = store.update_subscriber(Subscriber(
        id=sid, name="alice2", lat=46.0, lon=8.0, radius_km=40,
        ntfy_server="https://ntfy.example", ntfy_topic="alice-2",
        ntfy_token_ref="NTFY_ALICE", units="imperial", active=False,
    ))
    assert ok is True
    got = store.get_subscriber(sid)
    assert got.name == "alice2" and got.radius_km == 40 and got.active is False
    assert got.ntfy_token_ref == "NTFY_ALICE"
    assert got.units == "imperial"
    assert got.created_at == created.created_at   # update leaves created_at intact

    # updating / deleting a missing id reports False
    assert store.update_subscriber(dataclasses.replace(got, id=9999)) is False
    assert store.delete_subscriber(9999) is False
    assert store.set_subscriber_active(9999, True) is False

    assert store.delete_subscriber(sid) is True
    assert store.get_subscriber(sid) is None
    assert store.list_subscribers(active_only=False) == []


def test_recent_flights_and_alerts(store):
    store.add_subscriber(Subscriber(
        name="bob", lat=45.0, lon=7.0, radius_km=20,
        ntfy_server="https://ntfy.sh", ntfy_topic="bob"))
    store.upsert_flight({
        "serial": "S1", "launch_day": "2026-06-07", "type": "RS41", "state": "DESCENT",
        "first_seen": "2026-06-07T00:00:00+00:00", "last_seen": "2026-06-07T00:10:00+00:00",
        "launch_lat": 45.0, "launch_lon": 7.0, "burst_alt": 30000.0, "max_alt": 30000.0,
        "last_lat": 45.1, "last_lon": 7.1, "last_alt": 8000.0,
    })
    store.upsert_flight({
        "serial": "S0", "launch_day": "2026-06-06", "type": "RS41", "state": "LANDED",
        "first_seen": "2026-06-06T00:00:00+00:00", "last_seen": "2026-06-06T00:30:00+00:00",
        "launch_lat": 45.0, "launch_lon": 7.0, "burst_alt": 30000.0, "max_alt": 30000.0,
        "last_lat": 45.2, "last_lon": 7.2, "last_alt": 200.0,
    })
    assert len(store.recent_flights(include_landed=True)) == 2
    active = store.recent_flights(include_landed=False)
    assert [f["serial"] for f in active] == ["S1"]

    store.record_alert(subscriber_id=1, serial="S1", launch_day=date(2026, 6, 7),
                       alert_type=AlertType.INBOUND, distance_km=8.0,
                       land_lat=45.1, land_lon=7.1,
                       sent_at=datetime(2026, 6, 7, 0, 11, tzinfo=timezone.utc))
    alerts = store.recent_alerts()
    assert len(alerts) == 1
    assert alerts[0]["subscriber_name"] == "bob"
    assert alerts[0]["flight_type"] == "RS41"


def test_latest_predictions_for_active(store):
    store.upsert_flight({
        "serial": "S1", "launch_day": "2026-06-07", "type": "RS41", "state": "DESCENT",
        "first_seen": None, "last_seen": "2026-06-07T00:10:00+00:00",
        "launch_lat": 45.0, "launch_lon": 7.0, "burst_alt": 30000.0, "max_alt": 30000.0,
        "last_lat": 45.1, "last_lon": 7.1, "last_alt": 8000.0,
    })
    store.upsert_flight({
        "serial": "S0", "launch_day": "2026-06-06", "type": "RS41", "state": "LANDED",
        "first_seen": None, "last_seen": "2026-06-06T00:30:00+00:00",
        "launch_lat": 45.0, "launch_lon": 7.0, "burst_alt": 30000.0, "max_alt": 30000.0,
        "last_lat": 45.2, "last_lon": 7.2, "last_alt": 200.0,
    })
    for serial, day, when, lat in [
        ("S1", date(2026, 6, 7), 1, 45.5), ("S1", date(2026, 6, 7), 5, 45.6),
        ("S0", date(2026, 6, 6), 1, 44.0),  # landed - must be excluded
    ]:
        store.save_prediction(Prediction(
            serial=serial, launch_day=day,
            predicted_at=datetime(2026, 6, 7, 1, when, tzinfo=timezone.utc),
            land_lat=lat, land_lon=7.5,
            land_eta=datetime(2026, 6, 7, 1, 30, tzinfo=timezone.utc),
            source=PredictionSource.MEASURED, uncertainty_radius_km=2.0))
    rows = store.latest_predictions_for_active()
    assert len(rows) == 1
    assert rows[0]["serial"] == "S1" and rows[0]["land_lat"] == 45.6  # newest only


def test_flight_upsert_and_get(store):
    row = {
        "serial": "S1", "launch_day": "2026-06-07", "type": "RS41",
        "state": "ASCENT", "first_seen": "2026-06-07T00:00:00+00:00",
        "last_seen": "2026-06-07T00:10:00+00:00", "launch_lat": 45.0,
        "launch_lon": 7.0, "burst_alt": None, "max_alt": 10000.0,
        "last_lat": 45.1, "last_lon": 7.1, "last_alt": 10000.0,
    }
    store.upsert_flight(row)
    row["state"] = "DESCENT"
    row["burst_alt"] = 30000.0
    store.upsert_flight(row)
    got = store.get_flight("S1", date(2026, 6, 7))
    assert got["state"] == "DESCENT"
    assert got["burst_alt"] == 30000.0
    assert len(store.active_flights()) == 1


def test_delete_flight_erases_all_rows_for_one_key(store):
    day, other_day = date(2026, 6, 7), date(2026, 6, 8)
    for d in (day, other_day):
        store.upsert_flight({
            "serial": "S1", "launch_day": d.isoformat(), "type": "RS41",
            "state": "ASCENT", "first_seen": None, "last_seen": None,
            "launch_lat": 45.0, "launch_lon": 7.0, "burst_alt": None,
            "max_alt": 5000.0, "last_lat": 45.1, "last_lon": 7.1, "last_alt": 5000.0,
        })
        store.save_profile("S1", d, {"bins": []})
        store.save_descent_samples("S1", d, [[0.0, 5000.0, 10.0, 0.7]])
        store.append_track_point("S1", d, 0.0, 45.0, 7.0, 5000.0)
        store.save_prediction(Prediction(
            serial="S1", launch_day=d,
            predicted_at=datetime(2026, 6, 7, 1, 0, tzinfo=timezone.utc),
            land_lat=45.5, land_lon=7.5,
            land_eta=datetime(2026, 6, 7, 1, 30, tzinfo=timezone.utc),
            source=PredictionSource.MEASURED, uncertainty_radius_km=2.0,
        ))

    store.delete_flight("S1", day)
    assert store.get_flight("S1", day) is None
    assert store.load_profile("S1", day) is None
    assert store.load_descent_samples("S1", day) is None
    assert store.track_for("S1", day) == []
    assert store.latest_prediction("S1", day) is None
    # the other launch_day of the same serial is untouched
    assert store.get_flight("S1", other_day) is not None
    assert store.load_profile("S1", other_day) is not None
    assert store.latest_prediction("S1", other_day) is not None


def test_batch_coalesces_commits_and_change_pings(store):
    pings = []
    store.on_change = pings.append
    day = date(2026, 6, 7)
    row = {
        "serial": "B1", "launch_day": day.isoformat(), "type": "RS41",
        "state": "ASCENT", "first_seen": None, "last_seen": None,
        "launch_lat": 45.0, "launch_lon": 7.0, "burst_alt": None,
        "max_alt": 5000.0, "last_lat": 45.1, "last_lon": 7.1, "last_alt": 5000.0,
    }
    with store.batch():
        for i in range(50):
            store.upsert_flight(row)
            store.append_track_point("B1", day, float(i), 45.0, 7.0, 5000.0)
        store.record_landing("B1", day, 45.2, 7.2, 200.0,
                             datetime(2026, 6, 7, 2, 0, tzinfo=timezone.utc), "telemetry")
        assert pings == []                     # everything deferred...
    assert sorted(pings) == ["accuracy", "flights"]   # ...then once per name
    assert store.get_flight("B1", day) is not None
    assert len(store.track_for("B1", day)) == 50

    # a raising body still commits what it wrote (rows match in-memory state)
    pings.clear()
    with pytest.raises(RuntimeError):
        with store.batch():
            store.upsert_flight(dict(row, state="DESCENT"))
            raise RuntimeError("mid-batch failure")
    assert store.get_flight("B1", day)["state"] == "DESCENT"
    assert pings == ["flights"]

    # nested batches defer to the outermost exit
    pings.clear()
    with store.batch():
        with store.batch():
            store.upsert_flight(row)
        assert pings == []
    assert pings == ["flights"]


def test_profile_roundtrip(store):
    prof = {"bin_size_m": 150.0, "bins": [{"alt": 1000, "u": 5, "v": 1, "rho": 0.9, "n": 3}]}
    store.save_profile("S1", date(2026, 6, 7), prof)
    loaded = store.load_profile("S1", date(2026, 6, 7))
    assert loaded == prof
    assert store.load_profile("missing", date(2026, 6, 7)) is None


def test_prediction_save_latest(store):
    p = Prediction(
        serial="S1", launch_day=date(2026, 6, 7),
        predicted_at=datetime(2026, 6, 7, 1, 0, tzinfo=timezone.utc),
        land_lat=45.5, land_lon=7.5,
        land_eta=datetime(2026, 6, 7, 1, 30, tzinfo=timezone.utc),
        source=PredictionSource.MEASURED, uncertainty_radius_km=2.0,
    )
    store.save_prediction(p)
    p2 = dataclasses.replace(
        p, predicted_at=datetime(2026, 6, 7, 1, 5, tzinfo=timezone.utc), land_lat=45.6
    )
    store.save_prediction(p2)
    latest = store.latest_prediction("S1", date(2026, 6, 7))
    assert latest["land_lat"] == 45.6


def test_fresh_db_stamped_with_current_schema_version(tmp_path):
    s = Store(tmp_path / "new.db")
    try:
        v = s._conn.execute("PRAGMA user_version").fetchone()[0]
        assert v == tallyho.store._SCHEMA_VERSION
    finally:
        s.close()


def test_pre_versioning_db_adopted_as_baseline(tmp_path):
    # A DB shaped like the current schema but never stamped (user_version 0)
    # must be adopted in place, keeping its data.
    db = tmp_path / "legacy.db"
    s = Store(db)
    s.add_subscriber(Subscriber(
        name="old", lat=45.0, lon=7.0, radius_km=30,
        ntfy_server="https://ntfy.sh", ntfy_topic="old-sondes"))
    s._conn.execute("PRAGMA user_version = 0")
    s._conn.commit()
    s.close()

    s = Store(db)
    try:
        assert s._conn.execute("PRAGMA user_version").fetchone()[0] \
            == tallyho.store._SCHEMA_VERSION
        assert s.list_subscribers()[0].name == "old"
    finally:
        s.close()


def test_pending_migrations_replay_in_order(tmp_path, monkeypatch):
    db = tmp_path / "t.db"
    Store(db).close()  # created at the current version

    # Pretend the app has since moved two versions ahead: one SQL migration,
    # one Python callable.
    base = tallyho.store._SCHEMA_VERSION

    def add_mig_b(conn):
        conn.execute("CREATE TABLE mig_b (x)")

    monkeypatch.setattr(tallyho.store, "_SCHEMA_VERSION", base + 2)
    monkeypatch.setattr(tallyho.store, "_MIGRATIONS", {
        base + 1: "CREATE TABLE mig_a (x)",
        base + 2: add_mig_b,
    })
    s = Store(db)
    try:
        tables = {r["name"] for r in s._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"mig_a", "mig_b"} <= tables
        assert s._conn.execute("PRAGMA user_version").fetchone()[0] == base + 2
    finally:
        s.close()


def test_db_from_newer_build_refused(tmp_path):
    import sqlite3
    db = tmp_path / "t.db"
    Store(db).close()
    conn = sqlite3.connect(db)
    conn.execute("PRAGMA user_version = 9999")
    conn.close()
    with pytest.raises(RuntimeError, match="schema version 9999"):
        Store(db)


def test_v2_migration_adds_path_burst_columns(tmp_path):
    """A database whose prediction_paths still has the v1 shape must gain the
    burst-point columns on open - whether it is stamped v1 or predates
    versioning entirely (user_version 0: adopted at the v1 baseline, then the
    migration replays)."""
    for stamp in (1, 0):
        db = tmp_path / f"stamp{stamp}.db"
        s = Store(db)
        s._conn.executescript(
            "DROP TABLE prediction_paths;"
            "CREATE TABLE prediction_paths ("
            "  serial TEXT NOT NULL, launch_day TEXT NOT NULL,"
            "  predicted_at TEXT NOT NULL, source TEXT NOT NULL,"
            "  land_eta TEXT, path_json TEXT NOT NULL,"
            "  PRIMARY KEY (serial, launch_day))")
        s._conn.execute(f"PRAGMA user_version = {stamp}")
        s._conn.commit()
        s.close()

        s = Store(db)
        try:
            cols = {r[1] for r in s._conn.execute(
                "PRAGMA table_info(prediction_paths)")}
            assert {"burst_lat", "burst_lon", "burst_alt"} <= cols
            assert s._conn.execute("PRAGMA user_version").fetchone()[0] \
                == tallyho.store._SCHEMA_VERSION
        finally:
            s.close()


def test_prediction_path_saved_and_excludes_landed(store):
    store.upsert_flight({
        "serial": "P1", "launch_day": "2026-06-07", "type": "RS41", "state": "DESCENT",
        "first_seen": None, "last_seen": "2026-06-07T00:10:00+00:00",
        "launch_lat": 45.0, "launch_lon": 7.0, "burst_alt": None, "max_alt": 30000.0,
        "last_lat": 45.1, "last_lon": 7.2, "last_alt": 8000.0,
    })
    store.upsert_flight({
        "serial": "P0", "launch_day": "2026-06-06", "type": "RS41", "state": "LANDED",
        "first_seen": None, "last_seen": "2026-06-06T00:30:00+00:00",
        "launch_lat": 45.0, "launch_lon": 7.0, "burst_alt": None, "max_alt": 30000.0,
        "last_lat": 45.2, "last_lon": 7.2, "last_alt": 200.0,
    })
    store.save_prediction(Prediction(
        serial="P1", launch_day=date(2026, 6, 7),
        predicted_at=datetime(2026, 6, 7, 0, 11, tzinfo=timezone.utc),
        land_lat=45.5, land_lon=7.6,
        land_eta=datetime(2026, 6, 7, 0, 40, tzinfo=timezone.utc),
        source=PredictionSource.MEASURED, uncertainty_radius_km=2.0,
        burst_lat=45.2, burst_lon=7.3, burst_alt=31000.0,
        path=[(45.1, 7.2, 8000.0), (45.3, 7.4, 4000.0), (45.5, 7.6, 200.0)]))
    # landed flight has a path too, but it must be excluded from the active map
    store.save_prediction(Prediction(
        serial="P0", launch_day=date(2026, 6, 6),
        predicted_at=datetime(2026, 6, 6, 0, 20, tzinfo=timezone.utc),
        land_lat=45.2, land_lon=7.2,
        land_eta=datetime(2026, 6, 6, 0, 30, tzinfo=timezone.utc),
        source=PredictionSource.GFS, uncertainty_radius_km=3.0,
        path=[(45.0, 7.0, 9000.0), (45.2, 7.2, 200.0)]))
    rows = store.latest_paths_for_active()
    assert len(rows) == 1
    assert rows[0]["serial"] == "P1"
    assert rows[0]["path"] == [[45.1, 7.2, 8000.0], [45.3, 7.4, 4000.0], [45.5, 7.6, 200.0]]
    # the predicted burst point rides along with the path
    assert (rows[0]["burst_lat"], rows[0]["burst_lon"], rows[0]["burst_alt"]) \
        == (45.2, 7.3, 31000.0)


def test_prediction_path_upserts_latest(store):
    store.upsert_flight({
        "serial": "P1", "launch_day": "2026-06-07", "type": "RS41", "state": "DESCENT",
        "first_seen": None, "last_seen": "2026-06-07T00:10:00+00:00",
        "launch_lat": 45.0, "launch_lon": 7.0, "burst_alt": None, "max_alt": 30000.0,
        "last_lat": 45.1, "last_lon": 7.2, "last_alt": 8000.0,
    })
    base = dict(serial="P1", launch_day=date(2026, 6, 7),
                land_lat=45.5, land_lon=7.6,
                land_eta=datetime(2026, 6, 7, 0, 40, tzinfo=timezone.utc),
                source=PredictionSource.MEASURED, uncertainty_radius_km=2.0)
    store.save_prediction(Prediction(
        predicted_at=datetime(2026, 6, 7, 0, 11, tzinfo=timezone.utc),
        burst_lat=45.2, burst_lon=7.3, burst_alt=31000.0,
        path=[(1.0, 1.0, 5000.0), (2.0, 2.0, 0.0)], **base))
    store.save_prediction(Prediction(
        predicted_at=datetime(2026, 6, 7, 0, 12, tzinfo=timezone.utc),
        path=[(9.0, 9.0, 5000.0), (8.0, 8.0, 0.0)], **base))
    rows = store.latest_paths_for_active()
    assert len(rows) == 1                          # one row per flight (upsert)
    assert rows[0]["path"][0] == [9.0, 9.0, 5000.0]  # newest path won
    # the descent path replaced the pre-burst one: its burst point is gone too
    assert rows[0]["burst_lat"] is None and rows[0]["burst_alt"] is None


def test_landing_record_and_accuracy_inputs(store):
    day = date(2026, 6, 7)
    store.record_landing("L1", day, land_lat=45.50, land_lon=7.60, land_alt=210.0,
                         landed_at=datetime(2026, 6, 7, 0, 40, tzinfo=timezone.utc),
                         detected_by="telemetry")
    got = store.get_landing("L1", day)
    assert got["land_lat"] == 45.50 and got["detected_by"] == "telemetry"
    # upsert refines an earlier fix
    store.record_landing("L1", day, land_lat=45.51, land_lon=7.61, land_alt=205.0,
                         landed_at=datetime(2026, 6, 7, 0, 41, tzinfo=timezone.utc),
                         detected_by="timeout")
    assert store.get_landing("L1", day)["land_lat"] == 45.51
    assert len(store.recent_landings()) == 1


def test_predictions_for_orders_and_alt_at_pred(store):
    day = date(2026, 6, 7)
    for minute, alt in [(12, 6000.0), (10, 9000.0), (11, 7500.0)]:
        store.save_prediction(Prediction(
            serial="A1", launch_day=day,
            predicted_at=datetime(2026, 6, 7, 0, minute, tzinfo=timezone.utc),
            land_lat=45.5, land_lon=7.5,
            land_eta=datetime(2026, 6, 7, 0, 40, tzinfo=timezone.utc),
            source=PredictionSource.MEASURED, uncertainty_radius_km=2.0,
            alt_at_pred=alt))
    rows = store.predictions_for("A1", day)
    assert [r["alt_at_pred"] for r in rows] == [9000.0, 7500.0, 6000.0]  # oldest first


def test_alert_dedup(store):
    args = dict(subscriber_id=1, serial="S1", launch_day=date(2026, 6, 7),
                alert_type=AlertType.INBOUND, distance_km=5.0,
                land_lat=45.5, land_lon=7.5,
                sent_at=datetime(2026, 6, 7, 1, 0, tzinfo=timezone.utc))
    assert store.record_alert(**args) is True
    assert store.record_alert(**args) is False   # duplicate
    # different alert_type is allowed
    args2 = {**args, "alert_type": AlertType.LANDED}
    assert store.record_alert(**args2) is True
    last = store.last_alert_at(1, "S1", date(2026, 6, 7), AlertType.INBOUND)
    assert last == datetime(2026, 6, 7, 1, 0, tzinfo=timezone.utc)


def test_clear_alerts_keeps_airborne_dedup_rows(store):
    day = date(2026, 6, 7)
    store.upsert_flight({"serial": "AIR1", "launch_day": day.isoformat(),
                         "state": "DESCENT", "type": "RS41"})
    store.upsert_flight({"serial": "DOWN1", "launch_day": day.isoformat(),
                         "state": "LANDED", "type": "RS41"})
    sent = datetime(2026, 6, 7, 1, 0, tzinfo=timezone.utc)
    for serial in ("AIR1", "DOWN1"):
        store.record_alert(subscriber_id=1, serial=serial, launch_day=day,
                           alert_type=AlertType.INBOUND, distance_km=5.0,
                           land_lat=45.5, land_lon=7.5, sent_at=sent)
    # an orphan alert whose flight row is gone is also cleared
    store.record_alert(subscriber_id=1, serial="GONE1", launch_day=day,
                       alert_type=AlertType.LANDED, distance_km=5.0,
                       land_lat=45.5, land_lon=7.5, sent_at=sent)

    assert store.clear_alerts() == 2
    remaining = store.recent_alerts()
    assert [a["serial"] for a in remaining] == ["AIR1"]
    # the airborne flight's de-dup row survived, so its INBOUND won't re-send
    assert store.record_alert(subscriber_id=1, serial="AIR1", launch_day=day,
                              alert_type=AlertType.INBOUND, distance_km=5.0,
                              land_lat=45.5, land_lon=7.5, sent_at=sent) is False


def test_climatology_like_escapes_wildcards(store):
    """Sonde types come from external telemetry, so LIKE metacharacters in them
    must match literally - a spoofed type of '%' or '_' must not broaden the
    climatology scans to other families."""
    day = "2026-06-07"
    for serial, stype, burst, b in [("W1", "RS41", 30000.0, 0.02),
                                    ("W2", "DFM09", 26000.0, 0.05)]:
        store.upsert_flight({
            "serial": serial, "launch_day": day, "type": stype, "state": "LANDED",
            "launch_lat": 45.0, "launch_lon": 7.0, "burst_alt": burst,
            "descent_b": b, "max_alt": burst,
            "last_lat": 45.2, "last_lon": 7.2, "last_alt": 200.0,
        })
    # wildcards match nothing (no type literally starts with '%' or '_FM09')
    assert store.site_burst_alts(45.0, 7.0, sonde_type="%") == []
    assert store.type_descent_bs("%") == []
    assert store.type_descent_bs("_FM09") == []
    # legitimate prefixes still match their family
    assert store.site_burst_alts(45.0, 7.0, sonde_type="RS41-SGP") == [30000.0]
    assert store.type_descent_bs("DFM") == [0.05]


def test_flown_track_append_and_query(store):
    day = date(2026, 6, 7)
    pts = [(100.0, 45.0, 7.0, 200.0), (130.0, 45.1, 7.1, 5000.0),
           (160.0, 45.2, 7.2, 9000.0)]
    for t, lat, lon, alt in pts:
        store.append_track_point("T1", day, t, lat, lon, alt)
    # idempotent on (serial, launch_day, t) - a replayed frame doesn't double up
    store.append_track_point("T1", day, 100.0, 45.0, 7.0, 200.0)

    track = store.track_for("T1", day)
    assert [r["t"] for r in track] == [100.0, 130.0, 160.0]  # oldest first
    assert track[0]["lat"] == 45.0 and track[0]["alt"] == 200.0


def test_latest_tracks_for_active_excludes_landed(store):
    day = date(2026, 6, 7)
    for serial, state in [("UP", "DESCENT"), ("DOWN", "LANDED")]:
        store.upsert_flight({
            "serial": serial, "launch_day": day.isoformat(), "type": "RS41",
            "state": state, "first_seen": None, "last_seen": None,
            "launch_lat": 45.0, "launch_lon": 7.0, "burst_alt": None, "max_alt": None,
            "last_lat": 45.2, "last_lon": 7.2, "last_alt": 9000.0,
        })
        store.append_track_point(serial, day, 100.0, 45.0, 7.0, 200.0)
        store.append_track_point(serial, day, 160.0, 45.2, 7.2, 9000.0)

    tracks = store.latest_tracks_for_active()
    assert {t["serial"] for t in tracks} == {"UP"}  # the LANDED flight is excluded
    assert tracks[0]["track"] == [[45.0, 7.0, 200.0], [45.2, 7.2, 9000.0]]


# ---- ntfy tokens ------------------------------------------------------------
def test_ntfy_token_roundtrip(store):
    assert store.get_ntfy_token("home") is None
    store.set_ntfy_token("home", "tk_secret_abcd", "https://ntfy.sh")
    assert store.get_ntfy_token("home") == {"token": "tk_secret_abcd",
                                            "server": "https://ntfy.sh"}

    toks = store.list_ntfy_tokens()
    assert len(toks) == 1
    assert toks[0]["name"] == "home"
    assert toks[0]["hint"] == "…abcd"        # last 4 only
    assert toks[0]["server"] == "https://ntfy.sh"
    assert toks[0]["refs"] == 0
    assert "token" not in toks[0]            # listing never carries the value

    # same name = replace; the server is stored as its canonical origin
    store.set_ntfy_token("home", "tk_rotated_wxyz", "HTTPS://Push.Example.com:443/x/")
    assert store.get_ntfy_token("home") == {"token": "tk_rotated_wxyz",
                                            "server": "https://push.example.com"}
    assert len(store.list_ntfy_tokens()) == 1

    assert store.delete_ntfy_token("home") is True
    assert store.delete_ntfy_token("home") is False
    assert store.get_ntfy_token("home") is None


def test_ntfy_token_needs_a_valid_server(store):
    for bad in ("", "ntfy.sh", "file:///x", "https://u:p@h"):
        with pytest.raises(ValueError):
            store.set_ntfy_token("home", "tk", bad)
    assert store.get_ntfy_token("home") is None


def test_ntfy_token_ref_counting(store):
    store.set_ntfy_token("home", "tk_x", "https://ntfy.sh")
    assert store.ntfy_token_refs("home") == 0
    store.add_subscriber(Subscriber(
        name="alice", lat=45.0, lon=7.0, radius_km=30,
        ntfy_server="https://ntfy.sh", ntfy_topic="alice-sondes",
        ntfy_token_ref="home"))
    assert store.ntfy_token_refs("home") == 1
    assert store.list_ntfy_tokens()[0]["refs"] == 1


def test_v4_migration_binds_tokens_to_their_subscribers_server(tmp_path):
    """Upgrading a v3 database: a token takes the origin most of its watched
    locations already send to (live alerts keep their auth); an unreferenced
    one stays unbound. Sessions + the new indexes appear."""
    db = tmp_path / "old.db"
    s = Store(db)
    s._conn.executescript("""
        DROP TABLE ntfy_tokens;
        CREATE TABLE ntfy_tokens (name TEXT PRIMARY KEY, token TEXT NOT NULL,
                                  updated_at TEXT NOT NULL);
        DROP TABLE sessions;
        DROP INDEX idx_flights_active;
        DROP INDEX idx_alerts_flight;
        INSERT INTO ntfy_tokens VALUES ('home', 'tk_h', '2026-01-01'), ('lone', 'tk_l', '2026-01-01');
        PRAGMA user_version = 3;
    """)
    for server in ("https://push.example.com/", "https://push.example.com", "https://ntfy.sh"):
        s.add_subscriber(Subscriber(name="x", lat=45.0, lon=7.0, radius_km=30,
                                    ntfy_server=server, ntfy_topic="t",
                                    ntfy_token_ref="home"))
    s._conn.commit()
    s.close()

    s = Store(db)
    try:
        assert s._conn.execute("PRAGMA user_version").fetchone()[0] == tallyho.store._SCHEMA_VERSION
        assert s.get_ntfy_token("home") == {"token": "tk_h", "server": "https://push.example.com"}
        assert s.get_ntfy_token("lone") == {"token": "tk_l", "server": None}
        names = {r[0] for r in s._conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'index')")}
        assert {"sessions", "idx_flights_active", "idx_alerts_flight"} <= names
    finally:
        s.close()


def test_v5_migration_adds_alert_preferences_and_delivery(tmp_path):
    """Upgrading a v4 database: subscribers gain alert preferences (existing
    locations default to every alert kind), alerts gain delivery status +
    detail (legacy rows stay NULL = unknown), and the digest table appears."""
    db = tmp_path / "v4.db"
    s = Store(db)
    s._conn.executescript("""
        DROP TABLE subscribers;
        CREATE TABLE subscribers (
            id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
            lat REAL NOT NULL, lon REAL NOT NULL, radius_km REAL NOT NULL,
            ntfy_server TEXT NOT NULL, ntfy_topic TEXT NOT NULL,
            ntfy_token_ref TEXT, units TEXT NOT NULL DEFAULT 'metric',
            active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL);
        INSERT INTO subscribers (name, lat, lon, radius_km, ntfy_server,
            ntfy_topic, created_at) VALUES ('home', 45, 7, 30, 'https://ntfy.sh',
            't', '2026-01-01T00:00:00+00:00');
        DROP TABLE alerts;
        CREATE TABLE alerts (
            subscriber_id INTEGER NOT NULL, serial TEXT NOT NULL,
            launch_day TEXT NOT NULL, alert_type TEXT NOT NULL,
            distance_km REAL, land_lat REAL, land_lon REAL, sent_at TEXT NOT NULL,
            UNIQUE (subscriber_id, serial, launch_day, alert_type));
        INSERT INTO alerts VALUES (1, 'S1', '2026-01-01', 'INBOUND', 4, 45, 7,
                                   '2026-01-01T12:00:00+00:00');
        DROP TABLE outlook_digest;
        PRAGMA user_version = 4;
    """)
    s._conn.commit()
    s.close()

    s = Store(db)
    try:
        assert s._conn.execute("PRAGMA user_version").fetchone()[0] == \
            tallyho.store._SCHEMA_VERSION
        sub = s.list_subscribers()[0]
        assert sub.alert_types == ("outlook", "inbound", "update", "landed")
        assert sub.quiet_start is None and sub.outlook_min_p is None
        a = s.recent_alerts()[0]
        assert a["delivery"] is None and a["site_name"] is None
        s.set_outlook_digest(sub.id, {"k": {"p": 0.5}}, datetime.now(timezone.utc))
        assert s.get_outlook_digest(sub.id)["items"] == {"k": {"p": 0.5}}
        # preferences persist through update + the "every kind" NULL encoding
        sub.alert_types, sub.quiet_start, sub.quiet_end = ("landed",), "22:00", "06:00"
        s.update_subscriber(sub)
        got = s.get_subscriber(sub.id)
        assert got.alert_types == ("landed",) and got.quiet_end == "06:00"
        # deleting the location drops its digest state
        s.delete_subscriber(sub.id)
        assert s.get_outlook_digest(sub.id) is None
    finally:
        s.close()


# ---- sessions + accounts ----------------------------------------------------
def test_sessions_lifecycle(store):
    later = datetime.now(timezone.utc) + timedelta(days=1)
    store.add_user("admin", "h1")
    store.create_session("a", "admin", later)
    store.create_session("b", "admin", later)
    store.create_session("old", "admin", datetime.now(timezone.utc) - timedelta(seconds=1))
    assert store.get_session("a")["username"] == "admin"
    assert store.get_session("old") is None            # expired = gone
    assert store.get_session("nope") is None
    assert store.prune_sessions() == 1
    store.delete_session("a")
    assert store.get_session("a") is None
    store.create_session("c", "admin", later)
    assert store.delete_sessions("admin", keep="c") == 1   # "b" revoked, "c" kept
    assert store.get_session("b") is None and store.get_session("c") is not None
    assert store.set_user_password("admin", "h2") and store.get_user_hash("admin") == "h2"
    assert not store.set_user_password("ghost", "h")
    assert store.list_usernames() == ["admin"]


# ---- history retention + re-keying ------------------------------------------
def _finished_flight(store, serial, day, last_seen, state="LANDED"):
    store.upsert_flight({"serial": serial, "launch_day": day.isoformat(),
                         "state": state, "last_seen": last_seen.isoformat(),
                         "burst_alt": 31000.0})
    store.save_prediction(Prediction(
        serial=serial, launch_day=day, predicted_at=last_seen, land_lat=45.0,
        land_lon=7.0, land_eta=last_seen, source=PredictionSource.MEASURED,
        uncertainty_radius_km=1.0, path=[(45.0, 7.0, 1000.0), (45.0, 7.0, 0.0)]))
    store.append_track_point(serial, day, last_seen.timestamp(), 45.0, 7.0, 100.0)
    store.record_alert(1, serial, day, AlertType.INBOUND, 3.0, 45.0, 7.0, last_seen)
    store.record_landing(serial=serial, launch_day=day, land_lat=45.0, land_lon=7.0,
                         land_alt=100.0, landed_at=last_seen, detected_by="telemetry")


def test_prune_history_drops_old_time_series_keeps_summaries(store):
    now = datetime(2026, 11, 1, tzinfo=timezone.utc)
    _finished_flight(store, "OLD", date(2026, 1, 1), now - timedelta(days=200))
    _finished_flight(store, "NEW", date(2026, 10, 30), now - timedelta(days=2))
    _finished_flight(store, "AIR", date(2026, 1, 2), now - timedelta(days=199), state="DESCENT")
    assert store.prune_history(now - timedelta(days=90)) == 1
    assert store.predictions_for("OLD", date(2026, 1, 1)) == []
    assert store.track_for("OLD", date(2026, 1, 1)) == []
    assert store.get_alert(1, "OLD", date(2026, 1, 1), AlertType.INBOUND) is None
    # summaries stay (climatology + recent landings), as do newer/active flights
    assert store.get_flight("OLD", date(2026, 1, 1))["burst_alt"] == 31000.0
    assert store.get_landing("OLD", date(2026, 1, 1)) is not None
    assert store.predictions_for("NEW", date(2026, 10, 30))
    assert store.predictions_for("AIR", date(2026, 1, 2))
    assert store.prune_history(now - timedelta(days=90)) == 0   # idempotent


def test_prune_history_is_bounded_per_call(store):
    now = datetime(2026, 11, 1, tzinfo=timezone.utc)
    for i in range(5):
        _finished_flight(store, f"F{i}", date(2026, 1, 1 + i), now - timedelta(days=300))
    assert store.prune_history(now, max_flights=2) == 2
    assert store.prune_history(now, max_flights=2) == 2
    assert store.prune_history(now, max_flights=2) == 1


def test_rekey_flight_records_moves_alerts_and_landing(store):
    old, new = date(2026, 6, 8), date(2026, 6, 7)
    t = datetime(2026, 6, 8, 0, 30, tzinfo=timezone.utc)
    store.record_alert(1, "S1", old, AlertType.INBOUND, 3.0, 45.0, 7.0, t)
    store.record_alert(2, "S1", old, AlertType.INBOUND, 3.0, 45.0, 7.0, t)
    store.record_alert(2, "S1", new, AlertType.INBOUND, 9.0, 45.0, 7.0, t)   # already there
    store.rekey_flight_records("S1", old, new)
    assert store.get_alert(1, "S1", new, AlertType.INBOUND) is not None
    assert store.get_alert(2, "S1", new, AlertType.INBOUND)["distance_km"] == 9.0
    assert store.get_alert(1, "S1", old, AlertType.INBOUND) is None
    assert store._conn.execute("SELECT COUNT(*) FROM alerts WHERE launch_day=?",
                               (old.isoformat(),)).fetchone()[0] == 0


# ---- map queries, reader, file permissions ----------------------------------
def test_latest_predictions_for_active_picks_newest_per_flight(store):
    day = date(2026, 6, 7)
    t = datetime(2026, 6, 7, 12, tzinfo=timezone.utc)
    for serial, state in (("A", "DESCENT"), ("B", "ASCENT"), ("L", "LANDED")):
        store.upsert_flight({"serial": serial, "launch_day": day.isoformat(), "state": state})
        for k in range(3):
            store.save_prediction(Prediction(
                serial=serial, launch_day=day, predicted_at=t + timedelta(minutes=k),
                land_lat=45.0 + k, land_lon=7.0, land_eta=t,
                source=PredictionSource.MEASURED, uncertainty_radius_km=1.0))
    rows = {r["serial"]: r for r in store.latest_predictions_for_active()}
    assert set(rows) == {"A", "B"}
    assert all(r["land_lat"] == 47.0 for r in rows.values())
    plan = " ".join(r[-1] for r in store._conn.execute(
        "EXPLAIN QUERY PLAN SELECT p.* FROM flights f CROSS JOIN predictions p "
        "ON p.rowid = (SELECT p2.rowid FROM predictions p2 WHERE p2.serial=f.serial "
        "AND p2.launch_day=f.launch_day ORDER BY p2.predicted_at DESC LIMIT 1) "
        "WHERE f.state != 'LANDED'"))
    assert "idx_flights_active" in plan and "SCAN p " not in plan + " "


def test_reader_is_read_only_and_sees_commits(tmp_path):
    import sqlite3

    s = Store(tmp_path / "t.db")
    r = s.reader()
    try:
        assert r is not s
        s.add_user("admin", "h")
        assert r.count_users() == 1                    # committed rows visible
        with pytest.raises(sqlite3.OperationalError):
            r.add_user("x", "h")                       # mode=ro
    finally:
        r.close()
        s.close()
    mem = Store(":memory:")
    assert mem.reader() is mem                         # nothing to share
    mem.close()


def test_database_files_are_owner_only(tmp_path):
    import os
    import stat

    db = tmp_path / "t.db"
    db.write_bytes(b"")
    os.chmod(db, 0o644)                                # a pre-existing, world-readable file
    s = Store(db)
    s.set_kv("k", "v")
    try:
        for f in (db, tmp_path / "t.db-wal"):
            assert stat.S_IMODE(os.stat(f).st_mode) == 0o600, f
    finally:
        s.close()
    fresh = tmp_path / "fresh.db"
    Store(fresh).close()
    assert stat.S_IMODE(os.stat(fresh).st_mode) == 0o600


# ---- future-launch outlook --------------------------------------------------

def _outlook_row(site_id="94120", hours_ahead=12.0, probs=None):
    now = datetime.now(timezone.utc)
    launch = now + timedelta(hours=hours_ahead)
    return {"site_id": site_id, "site_name": "Testville",
            "site_lat": 45.0, "site_lon": 7.0, "launch_time": launch,
            "land_lat": 45.1, "land_lon": 7.4,
            "land_eta": launch + timedelta(hours=2), "radius_km": 25.0,
            "burst_lat": 45.05, "burst_lon": 7.2, "burst_alt": 30000.0,
            "path": [[45.0, 7.0, 0.0], [45.1, 7.4, 0.0]],
            "probs": probs or {1: 0.4}, "n_members": 6,
            "gfs_cycle": now - timedelta(hours=6), "computed_at": now}


def test_outlook_replace_and_list(store):
    events = []
    store.on_change = events.append
    store.replace_outlook([_outlook_row(hours_ahead=6.0),
                           _outlook_row(hours_ahead=18.0)])
    assert "outlook" in events
    rows = store.list_outlook()
    assert len(rows) == 2
    r = rows[0]
    assert r["probs"] == {1: 0.4}                     # int keys back from JSON
    assert r["path"] == [[45.0, 7.0, 0.0], [45.1, 7.4, 0.0]]
    assert r["launch_time"].tzinfo is not None
    # wholesale replace: the old horizon is gone, one transaction
    store.replace_outlook([_outlook_row(site_id="other", hours_ahead=30.0)])
    rows = store.list_outlook()
    assert [r["site_id"] for r in rows] == ["other"]


def test_outlook_list_drops_past_launches(store):
    store.replace_outlook([_outlook_row(hours_ahead=-3.0),   # already launched
                           _outlook_row(hours_ahead=3.0)])
    rows = store.list_outlook()
    assert len(rows) == 1 and rows[0]["launch_time"] > datetime.now(timezone.utc)
    # a recent launch inside the grace window is kept
    assert len(store.list_outlook(include_past_hours=6.0)) == 2


def test_outlook_list_pages_and_counts(store):
    store.replace_outlook([_outlook_row(site_id=f"S{i}", hours_ahead=float(i + 1))
                           for i in range(5)])
    assert store.count_outlook() == 5
    page = store.list_outlook(limit=2, offset=2)
    assert [r["site_id"] for r in page] == ["S2", "S3"]   # soonest first
    assert store.list_outlook(limit=2, offset=4)[0]["site_id"] == "S4"
    # the count honours the same already-launched cutoff as the listing
    store.replace_outlook([_outlook_row(hours_ahead=-3.0),
                           _outlook_row(site_id="up", hours_ahead=3.0)])
    assert store.count_outlook() == 1
    assert store.count_outlook(include_past_hours=6.0) == 2


def _seed_outlook_sites(store):
    """Three sites with interleaved launch times - soonest-launch order is
    B (+2h), C (+3h), A (+5h), and B's +7h row falls between other sites'
    launches so any time-interleave or group split shows immediately."""
    store.replace_outlook([_outlook_row(site_id="A", hours_ahead=5.0),
                           _outlook_row(site_id="A", hours_ahead=9.0),
                           _outlook_row(site_id="B", hours_ahead=2.0),
                           _outlook_row(site_id="B", hours_ahead=7.0),
                           _outlook_row(site_id="C", hours_ahead=3.0)])


def test_outlook_grouped_orders_sites_by_soonest(store):
    _seed_outlook_sites(store)
    groups = store.list_outlook_grouped()
    assert [g["site_id"] for g in groups] == ["B", "C", "A"]
    assert [len(g["rows"]) for g in groups] == [2, 1, 2]
    assert groups[0]["site_name"] == "Testville"
    b = groups[0]["rows"]
    assert b[0]["launch_time"] < b[1]["launch_time"]  # chronological in-site
    # rows come decoded exactly like list_outlook's
    assert b[0]["probs"] == {1: 0.4}
    assert b[0]["launch_time"].tzinfo is not None


def test_outlook_grouped_pages_whole_sites(store):
    _seed_outlook_sites(store)
    assert store.count_outlook_sites() == 3
    page = store.list_outlook_grouped(limit=2)
    assert [g["site_id"] for g in page] == ["B", "C"]
    assert [len(g["rows"]) for g in page] == [2, 1]    # B whole, no split
    rest = store.list_outlook_grouped(limit=2, offset=2)
    assert [g["site_id"] for g in rest] == ["A"]
    assert len(rest[0]["rows"]) == 2


def test_outlook_grouped_cutoff_and_ties(store):
    b = _outlook_row(site_id="b", hours_ahead=2.0)
    a = _outlook_row(site_id="a", hours_ahead=2.0)
    a["launch_time"] = b["launch_time"]     # exact synoptic-hour tie
    store.replace_outlook([_outlook_row(site_id="gone", hours_ahead=-3.0),
                           _outlook_row(site_id="mixed", hours_ahead=-2.0),
                           _outlook_row(site_id="mixed", hours_ahead=4.0),
                           b, a])
    groups = store.list_outlook_grouped()
    # the past-only site vanishes; "mixed" orders by its soonest *upcoming*
    # launch; the identical +2h next launches tie-break by site_id
    assert [g["site_id"] for g in groups] == ["a", "b", "mixed"]
    # the kept mixed site drops its already-launched row
    assert [len(g["rows"]) for g in groups] == [1, 1, 1]
    assert store.count_outlook_sites() == 3
    assert store.count_outlook_sites(include_past_hours=6.0) == 4


def test_migration_v2_to_v3_adds_outlook(tmp_path):
    path = tmp_path / "tally.db"
    s = Store(path)
    s.close()
    # rewind the file to v2 (pre-outlook)
    import sqlite3
    conn = sqlite3.connect(path)
    conn.execute("DROP TABLE outlook")
    conn.execute("PRAGMA user_version = 2")
    conn.commit()
    conn.close()
    s = Store(path)                                   # reopens + migrates
    s.replace_outlook([_outlook_row()])
    assert len(s.list_outlook()) == 1
    s.close()


def test_launch_sites_groups_and_thresholds(store):
    for i in range(4):
        store.upsert_flight({"serial": f"A{i}", "launch_day": f"2026-07-{10+i:02d}",
                             "state": "LANDED", "launch_lat": 45.02,
                             "launch_lon": 7.01, "type": "RS41"})
    store.upsert_flight({"serial": "B0", "launch_day": "2026-07-10",
                         "state": "LANDED", "launch_lat": 46.5,
                         "launch_lon": 8.0, "type": "RS41"})
    sites = store.launch_sites(min_flights=4)
    assert len(sites) == 1                            # the lone launch is noise
    assert sites[0]["lat"] == pytest.approx(45.02)
    assert sites[0]["n"] == 4
    assert len(store.launch_sites(min_flights=1)) == 2


def test_clear_alerts_keeps_future_outlook_dedup(store):
    now = datetime.now(timezone.utc)
    future_day = (now + timedelta(days=1)).date()
    past_day = (now - timedelta(days=30)).date()
    store.record_alert(subscriber_id=1, serial="94120@23:15",
                       launch_day=future_day, alert_type=AlertType.OUTLOOK,
                       distance_km=10.0, land_lat=45.1, land_lon=7.4, sent_at=now)
    store.record_alert(subscriber_id=1, serial="94120@23:15",
                       launch_day=past_day, alert_type=AlertType.OUTLOOK,
                       distance_km=10.0, land_lat=45.1, land_lon=7.4, sent_at=now)
    assert store.clear_alerts() == 1                  # only the past one goes
    # the future launch's de-dup row survived: no re-send
    assert store.record_alert(subscriber_id=1, serial="94120@23:15",
                              launch_day=future_day, alert_type=AlertType.OUTLOOK,
                              distance_km=10.0, land_lat=45.1, land_lon=7.4,
                              sent_at=now) is False


def test_coalesce_defers_commits_and_pings_without_locking(store):
    import threading

    pings = []
    store.on_change = pings.append
    day = date(2026, 6, 7)
    row = {
        "serial": "C1", "launch_day": day.isoformat(), "type": "RS41",
        "state": "ASCENT", "first_seen": None, "last_seen": None,
        "launch_lat": 45.0, "launch_lon": 7.0, "burst_alt": None,
        "max_alt": 5000.0, "last_lat": 45.1, "last_lon": 7.1, "last_alt": 5000.0,
    }
    with store.coalesce():
        for i in range(50):
            store.upsert_flight(row)
            store.append_track_point("C1", day, float(i), 45.0, 7.0, 5000.0)
        assert pings == []                     # deferred, like batch()...
        # ...but unlike batch(), the store lock is free mid-coalesce: a
        # concurrent reader completes instead of blocking until exit
        done = threading.Event()
        t = threading.Thread(
            target=lambda: (store.list_subscribers(), done.set()), daemon=True)
        t.start()
        t.join(timeout=2.0)
        assert done.is_set()
    assert pings == ["flights"]                # one ping per name at exit
    assert len(store.track_for("C1", day)) == 50


def test_batch_nests_inside_coalesce(store):
    pings = []
    store.on_change = pings.append
    day = date(2026, 6, 7)
    row = {
        "serial": "C2", "launch_day": day.isoformat(), "type": "RS41",
        "state": "ASCENT", "first_seen": None, "last_seen": None,
        "launch_lat": 45.0, "launch_lon": 7.0, "burst_alt": None,
        "max_alt": 5000.0, "last_lat": 45.1, "last_lon": 7.1, "last_alt": 5000.0,
    }
    with store.coalesce():
        with store.batch():
            store.upsert_flight(row)
        assert pings == []       # the inner batch defers to the outer coalesce
    assert pings == ["flights"]
    assert store.get_flight("C2", day) is not None


def test_v6_migration_learns_exponents_and_labels_prediction_kinds(tmp_path):
    """Upgrading a v5 database: flights gain the density exponent, backfilled
    from their saved descent samples (so the chute prior starts learned), and
    predictions gain their kind - whatever was predicted before the recorded
    burst was a pre-burst estimate."""
    import json

    from windfall.atmosphere import isa_density

    db = tmp_path / "v5.db"
    s = Store(db)
    burst_t = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc).timestamp()
    samples, alt, t = [], 30000.0, burst_t
    while alt > 500.0:
        rho = isa_density(alt)
        v = 11.0 * rho ** -0.33
        samples.append([t, alt, v, rho])
        alt -= v
        t += 1.0
    s._conn.executescript("""
        DROP TABLE flights;
        CREATE TABLE flights (
            serial TEXT NOT NULL, launch_day TEXT NOT NULL, type TEXT,
            state TEXT NOT NULL, first_seen TEXT, last_seen TEXT,
            launch_lat REAL, launch_lon REAL, burst_alt REAL, burst_t REAL,
            descent_b REAL, max_alt REAL, last_lat REAL, last_lon REAL,
            last_alt REAL, PRIMARY KEY (serial, launch_day));
        DROP TABLE predictions;
        CREATE TABLE predictions (
            serial TEXT NOT NULL, launch_day TEXT NOT NULL,
            predicted_at TEXT NOT NULL, land_lat REAL NOT NULL,
            land_lon REAL NOT NULL, land_eta TEXT NOT NULL, source TEXT NOT NULL,
            uncertainty_radius_km REAL NOT NULL, alt_at_pred REAL);
    """)
    s._conn.execute(
        "INSERT INTO flights (serial, launch_day, type, state, burst_alt, burst_t,"
        " descent_b) VALUES ('LANDED1', '2026-11-20', 'RS41', 'LANDED', 30000, ?, 11.0)",
        (burst_t,))
    s._conn.execute(
        "INSERT INTO descent_samples VALUES ('LANDED1', '2026-11-20', ?)",
        (json.dumps(samples),))
    # heard only on the way down (no burst on record), and one still climbing
    s._conn.execute("INSERT INTO flights (serial, launch_day, type, state) "
                    "VALUES ('LATE1', '2026-11-20', 'RS41', 'LANDED')")
    s._conn.execute("INSERT INTO flights (serial, launch_day, type, state) "
                    "VALUES ('UP1', '2026-11-21', 'RS41', 'ASCENT')")
    # an unreadable checkpoint must not fail the upgrade
    s._conn.execute("INSERT INTO flights (serial, launch_day, type, state, descent_b) "
                    "VALUES ('BAD1', '2026-11-20', 'RS41', 'LANDED', 6.0)")
    s._conn.execute("INSERT INTO descent_samples VALUES ('BAD1', '2026-11-20', '[[1,2]]')")

    def pred(serial, day, when):
        s._conn.execute(
            "INSERT INTO predictions VALUES (?, ?, ?, 45, 7, ?, 'measured', 3.0, 9000)",
            (serial, day, when.isoformat(), when.isoformat()))

    burst_dt = datetime.fromtimestamp(burst_t, timezone.utc)
    pred("LANDED1", "2026-11-20", burst_dt - timedelta(minutes=30))
    pred("LANDED1", "2026-11-20", burst_dt - timedelta(seconds=5))
    pred("LANDED1", "2026-11-20", burst_dt + timedelta(seconds=5))
    pred("LANDED1", "2026-11-20", burst_dt + timedelta(minutes=20))
    pred("LATE1", "2026-11-20", burst_dt)
    pred("UP1", "2026-11-21", burst_dt)
    # LANDED1's saved track: a 5 m/s climb to burst, then the fall
    for i in range(0, 5901, 20):
        s._conn.execute("INSERT INTO flight_track VALUES ('LANDED1', '2026-11-20', ?, 45, 7, ?)",
                        (burst_t - 5900 + i, 500.0 + 5.0 * i))
    for i in range(20, 400, 20):
        s._conn.execute("INSERT INTO flight_track VALUES ('LANDED1', '2026-11-20', ?, 45, 7, ?)",
                        (burst_t + i, 30000.0 - 40.0 * i))
    s._conn.execute("PRAGMA user_version = 5")
    s._conn.commit()
    s.close()

    s = Store(db)
    try:
        assert s._conn.execute("PRAGMA user_version").fetchone()[0] == \
            tallyho.store._SCHEMA_VERSION
        assert s.get_flight("LANDED1", date(2026, 11, 20))["descent_alpha"] == \
            pytest.approx(0.33, abs=0.01)
        assert s.get_flight("BAD1", date(2026, 11, 20))["descent_alpha"] is None
        assert s.type_descent_alphas("RS41") == [pytest.approx(0.33, abs=0.01)]
        # the climb is rebuilt from the saved track: one mark per km, 5 m/s
        from windfall.climb import band_rates
        marks = json.loads(s.get_flight("LANDED1", date(2026, 11, 20))["climb_marks"])
        assert len(marks) == 31 and marks[0][0] == 500.0 and marks[-1][0] == 30000.0
        assert all(r == pytest.approx(5.0) for r in band_rates(marks).values())
        assert s.get_flight("LATE1", date(2026, 11, 20))["climb_marks"] is None
        assert len(s.climb_history("RS41")) == 1
        # the variant column arrives empty (it was never stored) and writable
        assert s.get_flight("LANDED1", date(2026, 11, 20))["subtype"] is None
        s.upsert_flight({"serial": "NEW1", "launch_day": "2026-11-30", "type": "RS41",
                         "subtype": "RS41-NG", "state": "LANDED", "descent_b": 4.0})
        assert s.get_flight("NEW1", date(2026, 11, 30))["subtype"] == "RS41-NG"
        kinds = [p["kind"] for p in s.predictions_for("LANDED1", date(2026, 11, 20))]
        assert kinds == ["preburst", "preburst", "descent", "descent"]
        assert [p["kind"] for p in s.predictions_for("LATE1", date(2026, 11, 20))] == ["descent"]
        assert [p["kind"] for p in s.predictions_for("UP1", date(2026, 11, 21))] == ["preburst"]
    finally:
        s.close()


def test_prediction_kind_and_flight_exponent_round_trip():
    from windfall.models import Prediction, PredictionSource

    s = Store(":memory:")
    now = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)
    for kind in ("preburst", "descent"):
        s.save_prediction(Prediction(
            serial="S1", launch_day=date(2026, 11, 29), predicted_at=now,
            land_lat=45.0, land_lon=7.0, land_eta=now, kind=kind,
            source=PredictionSource.MEASURED, uncertainty_radius_km=2.0))
        now += timedelta(seconds=10)
    assert [p["kind"] for p in s.predictions_for("S1", date(2026, 11, 29))] == \
        ["preburst", "descent"]
    s.upsert_flight({"serial": "S1", "launch_day": "2026-11-29", "type": "RS41-SG",
                     "state": "LANDED", "descent_b": 11.0, "descent_alpha": 0.33})
    assert s.get_flight("S1", date(2026, 11, 29))["descent_alpha"] == 0.33
    assert s.type_descent_alphas("RS41") == [0.33]


def _chute_row(serial, day, b, alpha=None, subtype=None, lat=None, lon=None,
               burst=None, sonde_type="RS41"):
    return {"serial": serial, "launch_day": day, "type": sonde_type, "subtype": subtype,
            "state": "LANDED", "launch_lat": lat, "launch_lon": lon, "burst_alt": burst,
            "descent_b": b, "descent_alpha": alpha, "last_seen": day + "T12:00:00+00:00"}


def test_chute_history_narrows_by_site_and_variant():
    """The learned chute's raw material: (b, alpha) pairs newest first, for a
    whole type, one variant of it, or the flights launched from one site."""
    s = Store(":memory:")
    s.upsert_flight(_chute_row("A1", "2026-11-01", 13.0, 0.34, "RS41-SG", 45.0, 7.0, 33500))
    s.upsert_flight(_chute_row("A2", "2026-11-02", 12.0, None, "RS41-SG", 45.01, 7.02, 34000))
    s.upsert_flight(_chute_row("B1", "2026-11-03", 3.0, 0.50, "RS41-NG", 48.0, 11.0, 33000))
    s.upsert_flight(_chute_row("C1", "2026-11-04", 12.5, 0.36, "RS41-SG"))     # heard mid-air
    s.upsert_flight(_chute_row("OLD", "2026-10-01", 11.0, 0.35, None, 45.0, 7.0))  # pre-upgrade row
    s.upsert_flight(_chute_row("D1", "2026-11-05", 6.0, 0.40, "DFM17", 50.0, 20.0, 21000,
                               sonde_type="DFM"))
    s.upsert_flight(_chute_row("NOB", "2026-11-06", None, None, "RS41-SG", 45.0, 7.0))

    assert s.chute_history("RS41") == [(12.5, 0.36), (3.0, 0.50), (12.0, None),
                                       (13.0, 0.34), (11.0, 0.35)]
    assert s.chute_history("RS41", subtype="RS41-NG") == [(3.0, 0.50)]
    assert s.chute_history("RS41", subtype="RS41-SG") == [(12.5, 0.36), (12.0, None), (13.0, 0.34)]
    # the site's flights, variant on record or not
    assert s.chute_history("RS41", lat=45.0, lon=7.0) == [(12.0, None), (13.0, 0.34), (11.0, 0.35)]
    assert s.chute_history("RS41", lat=45.0, lon=7.0, limit=1) == [(12.0, None)]
    assert s.chute_history("RS41", lat=10.0, lon=10.0) == []
    assert s.chute_history("DFM") == [(6.0, 0.40)]
    # LIKE metacharacters in a type from telemetry match literally
    assert s.chute_history("%") == []

    assert s.type_burst_alts("RS41") == [33000, 34000, 33500]
    assert s.type_burst_alts("RS41", subtype="RS41-NG") == [33000]
    assert s.type_burst_alts("DFM") == [21000]


def test_climb_history_narrows_by_site_and_variant():
    import json

    s = Store(":memory:")
    marks = [[500.0 + 1000.0 * k, 200.0 * k] for k in range(6)]
    for i, (serial, sub, lat, lon) in enumerate([
            ("A1", "RS41-SG", 45.0, 7.0), ("A2", "RS41-SG", 45.0, 7.0),
            ("B1", "RS41-NG", 48.0, 11.0), ("C1", "RS41-SG", None, None)]):
        row = _chute_row(serial, f"2026-11-{i + 1:02d}", 10.0, subtype=sub, lat=lat, lon=lon)
        s.upsert_flight({**row, "climb_marks": json.dumps(marks)})
    s.upsert_flight(_chute_row("NONE", "2026-11-09", 10.0, subtype="RS41-SG", lat=45.0, lon=7.0))
    s.upsert_flight({**_chute_row("JUNK", "2026-11-10", 10.0), "climb_marks": "{broken"})
    assert len(s.climb_history("RS41")) == 4 and s.climb_history("RS41")[0] == marks
    assert len(s.climb_history("RS41", subtype="RS41-SG")) == 3
    assert len(s.climb_history("RS41", lat=45.0, lon=7.0)) == 2
    assert len(s.climb_history("RS41", limit=2)) == 1      # the newest row is the unreadable one
    assert s.climb_history("DFM") == []
    assert json.loads(s.get_flight("A1", date(2026, 11, 1))["climb_marks"]) == marks
