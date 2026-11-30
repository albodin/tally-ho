"""Live store-backed accuracy scoring: each recorded landing is
scored against the predictions the daemon saved - the engine's replay metrics
driven by the app's SQLite store."""

from tallyho.app import App
from tallyho.models import Subscriber
from tallyho.notify import FakeNtfySink
from tallyho.store import Store
from windfall.replay import accuracy_from_store, aggregate
from windfall.telemetry import parse_frame
from tests.conftest import fast_ensemble_cfg, simulate_flight


def test_accuracy_from_store_scores_live_landing():
    store = Store(":memory:")
    try:
        store.add_subscriber(Subscriber(
            name="a", lat=45.0, lon=7.0, radius_km=40,
            ntfy_server="https://ntfy.sh", ntfy_topic="a"))
        app = App(fast_ensemble_cfg(), store=store, sink=FakeNtfySink())
        f = simulate_flight(serial="LIVE1", burst_alt=28000)
        app.on_frames([parse_frame(m) for m in f.frames])

        results = accuracy_from_store(store)
        assert len(results) == 1
        r = results[0]
        assert r.serial == "LIVE1"
        # store-scored results carry the flight key for API consumers (offline
        # replay_flight results leave launch_day None)
        assert r.launch_day == store.recent_landings()[0]["launch_day"]
        assert r.n_predictions > 0
        # the live predictor's final error against the recorded landing is small
        assert r.final_error_km is not None and r.final_error_km < 2.0

        metrics = aggregate(results)
        assert metrics.n_flights == 1
        assert 0.0 <= metrics.calibration_rate <= 1.0
        assert "mean final error" in metrics.report()
    finally:
        store.close()


def test_accuracy_from_store_empty():
    store = Store(":memory:")
    try:
        assert accuracy_from_store(store) == []
    finally:
        store.close()


def test_accuracy_skips_truth_older_than_predictions():
    # A truth row hours older than the flight's last prediction is
    # self-contradictory - predictions are only made mid-air, so the flight
    # demonstrably kept flying after the recorded "landing" (a bogus
    # pre-launch row minted at the pad scored 45 good descent predictions as
    # 75-96 km misses). Such flights must not poison the metrics.
    from datetime import date, datetime, timedelta, timezone

    from windfall.models import Prediction, PredictionSource

    store = Store(":memory:")
    try:
        day = date(2026, 7, 12)
        landed_at = datetime(2026, 7, 12, 23, 27, tzinfo=timezone.utc)
        store.record_landing("SUS1", day, land_lat=39.12, land_lon=-108.52,
                             land_alt=1460.0, landed_at=landed_at,
                             detected_by="telemetry")
        for i in range(3):
            store.save_prediction(Prediction(
                serial="SUS1", launch_day=day,
                predicted_at=landed_at + timedelta(hours=2, seconds=10 * i),
                land_lat=39.4, land_lon=-109.3,
                land_eta=landed_at + timedelta(hours=2, minutes=40),
                source=PredictionSource.MEASURED,
                uncertainty_radius_km=9.0, alt_at_pred=25000.0))
        assert accuracy_from_store(store) == []
    finally:
        store.close()


def test_sonde_lost_in_the_air_is_scored_against_its_final_prediction():
    """A timeout landing's recorded fix is the last one heard, still 1.5 km up;
    the sonde came down further downwind. Scored against that fix every
    earlier prediction is charged the remaining drift. The final prediction
    stands in for the landing - for predictions made well above it; the last
    stretch, and the flight's "final error", have no independent truth."""
    from datetime import date, datetime, timedelta, timezone

    import pytest

    from windfall.geo import haversine_km
    from windfall.models import Prediction, PredictionSource
    from windfall.replay import PROJECTED_TRUTH_MARGIN_M

    store = Store(":memory:")
    try:
        day = date(2026, 11, 20)
        t0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)

        def pred(minute, lat, alt, kind="descent"):
            store.save_prediction(Prediction(
                serial="LOST1", launch_day=day, predicted_at=t0 + timedelta(minutes=minute),
                land_lat=lat, land_lon=7.0, land_eta=t0 + timedelta(minutes=40),
                source=PredictionSource.MEASURED, uncertainty_radius_km=3.0,
                alt_at_pred=alt, kind=kind))

        pred(-60, 45.40, 4000.0, kind="preburst")     # on the way up
        pred(5, 45.10, 20000.0)
        pred(20, 45.03, 8000.0)
        pred(28, 45.01, 3000.0)                       # within the margin of the last fix
        pred(30, 45.00, 1500.0)                       # the final prediction
        # last heard at 1.5 km, 2 km short of where it was heading
        store.record_landing("LOST1", day, land_lat=44.98, land_lon=7.0,
                             land_alt=1500.0, landed_at=t0 + timedelta(minutes=30),
                             detected_by="timeout")
        (r,) = accuracy_from_store(store)
        assert r.truth_source == "projected"
        assert (r.truth_lat, r.truth_lon) == (45.00, 7.0)
        scored = [(rec.kind, rec.alt_at_pred) for rec in r.records]
        assert scored == [("preburst", 4000.0), ("descent", 20000.0), ("descent", 8000.0)]
        assert 1500.0 + PROJECTED_TRUTH_MARGIN_M > 3000.0
        assert r.records[1].error_km == pytest.approx(
            haversine_km(45.10, 7.0, 45.00, 7.0))    # vs the projection, not 44.98
        assert r.final_error_km is None
        m = aggregate([r])
        assert m.n_flights == 1 and m.n_final == 0
        assert m.bucket_counts["2-5km"] == 0 and m.bucket_counts["0-2km"] == 0

        # the same sonde later heard from the ground: real truth, scored whole
        store.record_landing("LOST1", day, land_lat=44.99, land_lon=7.0,
                             land_alt=300.0, landed_at=t0 + timedelta(minutes=30),
                             detected_by="ground")
        (r2,) = accuracy_from_store(store)
        assert r2.truth_source == "last_frame"
        assert (r2.truth_lat, r2.truth_lon) == (44.99, 7.0)
        assert len(r2.records) == 5
        assert r2.final_error_km == pytest.approx(haversine_km(45.00, 7.0, 44.99, 7.0))
        assert aggregate([r2]).n_final == 1
    finally:
        store.close()
