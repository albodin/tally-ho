"""Offline replay / accuracy harness.

Replays archived (or synthetic) flights frame-by-frame through the **exact
production predictor** - the same :class:`FlightTracker` + :class:`Predictor`
the live app uses. There is deliberately no offline/online fork, so the
accuracy and calibration numbers measured here transfer directly to production.

Ground truth is the last valid telemetry position before signal loss (≈ landing;
typically some hundreds of m above true ground in terrain/trees) - or,
better, a chaser-reported recovered position (``truth=`` override): reception is
usually lost well above ground, so the true landing sits further downwind, and
the recovery report is where the sonde physically was. :func:`backtest_corpus`
runs a whole directory of archived flights (see :mod:`windfall.history`) against
recovered truth.

Metrics:
* predicted-vs-actual landing error (km), bucketed by altitude-at-prediction;
* convergence - does error shrink as the sonde descends;
* calibration - is the reported ``uncertainty_radius_km`` honest (true error
  inside the radius at the expected rate).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Callable, Protocol

from .config import Config
from .geo import haversine_km
from .models import PRED_DESCENT, PRED_PREBURST, Frame, FlightState, Prediction
from .predictor import GFSWindSource, GroundFn, Predictor
from .telemetry import FrameError, parse_frame
from .tracker import FlightTracker

log = logging.getLogger(__name__)


class PredictionStore(Protocol):
    """What :func:`accuracy_from_store` needs from the live app's store."""

    def recent_landings(self, limit: int = 200) -> list[dict]: ...
    def predictions_for(self, serial: str, launch_day: date) -> list[dict]: ...

# Altitude buckets (m) for error reporting.
ALT_BUCKETS = [(0, 2000), (2000, 5000), (5000, 10000), (10000, 20000), (20000, 99000)]


@dataclass(slots=True)
class PredRecord:
    alt_at_pred: float
    error_km: float
    uncertainty_km: float
    sim_seconds: float
    source: str
    inside_radius: bool
    # "descent" or "preburst" (see models.Prediction.kind). Scored apart: a
    # pre-burst estimate assumes the burst altitude and the chute, and runs
    # several times the error of a descent prediction from the same altitude.
    kind: str = PRED_DESCENT


@dataclass(slots=True)
class ReplayResult:
    serial: str
    truth_lat: float
    truth_lon: float
    records: list[PredRecord] = field(default_factory=list)
    # "last_frame", "recovered" (chaser ground truth), or "projected": the
    # sonde was lost before touchdown, so the best estimate of where it came
    # down - the final prediction - stands in (see accuracy_from_store).
    truth_source: str = "last_frame"
    # ISO launch day when scored from a live store (offline replays have none) -
    # lets API consumers link a result back to its (serial, launch_day) flight.
    launch_day: str | None = None

    @property
    def final_error_km(self) -> float | None:
        """Error of the last *descent* prediction. None for a flight that was
        only ever predicted pre-burst - and for one scored against a projected
        landing, whose final prediction *is* the truth it would be scored on."""
        if self.truth_source == "projected":
            return None
        for rec in reversed(self.records):
            if rec.kind == PRED_DESCENT:
                return rec.error_km
        return None

    @property
    def n_predictions(self) -> int:
        return len(self.records)


def replay_flight(
    frames: list[Frame],
    cfg: Config | None = None,
    ground_fn: GroundFn | None = None,
    gfs_source: GFSWindSource | None = None,
    truth: tuple[float, float] | None = None,
    predict_every_s: float = 0.0,
) -> ReplayResult:
    """Replay one flight's ordered frames and record every descent prediction.

    ``truth`` overrides the landing ground truth (e.g. a chaser-reported
    recovered position); default is the last telemetry position.
    ``predict_every_s`` throttles descent predictions by sonde time, mirroring
    the daemon's ``predict.descent_predict_seconds`` - real archived flights
    are ~1 Hz and per-frame ensembles would make corpus runs take hours.
    0 (default) keeps the historical per-frame behaviour."""
    cfg = cfg or Config()
    tracker = FlightTracker(cfg, store=None, ground_fn=ground_fn)
    predictor = Predictor(cfg, ground_fn=ground_fn, gfs_source=gfs_source)

    if truth is None:
        result = ReplayResult(serial=frames[0].serial,
                              truth_lat=frames[-1].lat, truth_lon=frames[-1].lon)
    else:
        result = ReplayResult(serial=frames[0].serial, truth_lat=truth[0],
                              truth_lon=truth[1], truth_source="recovered")
    last_pred_t: float | None = None
    for f in frames:
        flight, _events = tracker.update(f)
        if flight.state == FlightState.DESCENT:
            if last_pred_t is not None and f.t - last_pred_t < predict_every_s:
                continue
            last_pred_t = f.t
            pred = predictor.predict(flight)
            if pred is not None:
                err = haversine_km(pred.land_lat, pred.land_lon,
                                   result.truth_lat, result.truth_lon)
                result.records.append(PredRecord(
                    alt_at_pred=flight.last_alt,
                    error_km=err,
                    uncertainty_km=pred.uncertainty_radius_km,
                    sim_seconds=(pred.land_eta - pred.predicted_at).total_seconds(),
                    source=pred.source.value,
                    inside_radius=err <= pred.uncertainty_radius_km,
                ))
    return result


def parse_raw_frames(raw: list[dict]) -> list[Frame]:
    """Raw telemetry dicts -> time-sorted Frames, skipping unparseable ones
    (real archive data has a few)."""
    frames = []
    for m in raw:
        try:
            frames.append(parse_frame(m))
        except FrameError:
            continue
    frames.sort(key=lambda f: f.t)
    return frames


def replay_messages(raw: list[dict], **kw) -> ReplayResult | None:
    """Replay from raw telemetry dicts; None if nothing parses."""
    frames = parse_raw_frames(raw)
    if not frames:
        return None
    return replay_flight(frames, **kw)


def backtest_corpus(
    corpus_dir,
    cfg: Config | None = None,
    ground_fn: GroundFn | None = None,
    gfs_source: GFSWindSource | None = None,
    limit: int | None = None,
) -> list[ReplayResult]:
    """Replay every archived flight in a corpus directory (built by
    ``windfall fetch-corpus`` / :func:`windfall.history.download_corpus`) through
    the production predictor, scored against the *recovered* position when the
    report carries one (falling back to last-heard). Pure offline given the
    cached corpus - vary config/code and re-run to compare. Descent predictions
    run at the daemon's ``predict.descent_predict_seconds`` cadence, not per
    frame: archived flights are ~1 Hz and this is what production would do.

    Flights load, replay and free one at a time - a whole corpus of raw frame
    dicts at once is tens of GB."""
    from .history import corpus_paths, load_corpus_file

    cfg = cfg or Config()
    results: list[ReplayResult] = []
    for path in corpus_paths(corpus_dir):
        if limit is not None and len(results) >= limit:
            break
        cf = load_corpus_file(path)
        if cf is None:
            continue
        frames = parse_raw_frames(cf.frames)
        if not frames:
            continue
        truth = cf.truth
        del cf
        results.append(replay_flight(
            frames, cfg=cfg, ground_fn=ground_fn, gfs_source=gfs_source,
            truth=truth, predict_every_s=cfg.predict.descent_predict_seconds))
    return results


# ---- parallel corpus backtest -----------------------------------------------
# Flights are independent, so a corpus replays embarrassingly parallel across
# worker processes. The eager-object API of backtest_corpus can't cross process
# boundaries (ground_fn/gfs_source hold rasterio datasets and GRIB cube caches),
# so each worker rebuilds its sources from the picklable Config - and parses its
# own corpus JSON, which is itself a large share of single-threaded runtime.

_PAR: dict = {}      # per-worker-process state, set once by _par_init


def _par_init(cfg: Config, with_dem: bool, with_gfs: bool) -> None:
    _PAR["cfg"] = cfg
    _PAR["ground_fn"] = None
    _PAR["gfs"] = None
    if with_dem:
        from .dem import make_ground_model
        _PAR["ground_fn"] = make_ground_model(cfg.dem)
    if with_gfs:
        from .hrrr import make_wind_source
        _PAR["gfs"] = make_wind_source(cfg)


def _par_replay(path_str: str) -> ReplayResult | None:
    from .history import load_corpus_file
    from pathlib import Path

    cf = load_corpus_file(Path(path_str))
    if cf is None:
        return None
    cfg = _PAR["cfg"]
    frames = parse_raw_frames(cf.frames)
    if not frames:
        return None
    truth = cf.truth
    # Frames are compact slots objects; the raw JSON tree is 10-20x the file
    # size as dicts. Release it before the replay holds memory for minutes.
    del cf
    return replay_flight(frames, cfg=cfg, ground_fn=_PAR["ground_fn"],
                         gfs_source=_PAR["gfs"], truth=truth,
                         predict_every_s=cfg.predict.descent_predict_seconds)


def backtest_corpus_parallel(
    corpus_dir,
    cfg: Config | None = None,
    *,
    with_dem: bool = False,
    with_gfs: bool = True,
    limit: int | None = None,
    jobs: int = 2,
) -> list[ReplayResult]:
    """:func:`backtest_corpus` across ``jobs`` worker processes.

    Same scoring, same cadence; only the execution differs. ``limit`` bounds
    the *files attempted* (not parseable results - workers discover
    parseability). A flight that errors is logged and skipped, not fatal."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from .history import corpus_paths

    cfg = cfg or Config()
    paths = corpus_paths(corpus_dir)
    if limit is not None:
        paths = paths[:limit]
    if not paths:
        return []
    results: list[ReplayResult] = []
    with ProcessPoolExecutor(max_workers=jobs, initializer=_par_init,
                             initargs=(cfg, with_dem, with_gfs)) as pool:
        futures = {pool.submit(_par_replay, str(p)): p for p in paths}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                res = fut.result()
            except Exception:
                log.exception("replay failed for %s (%d/%d)", futures[fut], i, len(paths))
                continue
            if res is None:
                log.warning("skipped %s (%d/%d)", futures[fut], i, len(paths))
                continue
            results.append(res)
            log.info("replayed %s: final %s (%d/%d)", res.serial,
                     f"{res.final_error_km:.2f} km" if res.final_error_km is not None
                     else "-", i, len(paths))
    return results


@dataclass
class Metrics:
    n_flights: int
    n_predictions: int
    mean_final_error_km: float
    bucket_mean_error_km: dict[str, float]
    bucket_counts: dict[str, int]
    calibration_rate: float          # fraction of predictions with error <= radius
    # Multiply every published radius by this to make exactly TARGET_COVERAGE of
    # predictions fall inside it - the one-number calibration knob. ~1.0 means
    # the radii are honest; >1 under-confident radii, <1 over-confident.
    radius_scale_for_target: float = float("nan")
    # Conditional calibration: (coverage, r-scale) per altitude bucket and per
    # wind source, so a single global r-scale can't hide a regime that is badly
    # over- or under-confident (the flat-looking overall number that motivated
    # the per-flight wind stats).
    bucket_calibration: dict[str, tuple[float, float]] = field(default_factory=dict)
    source_calibration: dict[str, tuple[float, float, int]] = field(default_factory=dict)
    # Reliability: empirical coverage when the published radius is scaled by
    # each factor. A ~1σ (68%) radius should read ~0.68 at ×1.0 and grow with
    # scale in the right shape; a cliff or a plateau means the radius shape (not
    # just its size) is wrong.
    reliability: dict[str, float] = field(default_factory=dict)
    # Flights behind mean_final_error_km: those followed to the ground (or
    # recovered). A sonde lost in the air has no independent final truth.
    n_final: int = 0
    # Median error per altitude bucket - one flight with a half-burst balloon
    # can own a bucket's mean.
    bucket_median_error_km: dict[str, float] = field(default_factory=dict)
    # Everything above scores DESCENT predictions only. Pre-burst estimates
    # (the sonde still climbing; burst altitude and chute assumed) are a
    # different, far looser problem, scored here by altitude-at-prediction on
    # the way UP. Mixing the two made every bucket read as the pre-burst error.
    n_preburst: int = 0
    preburst_bucket_mean_error_km: dict[str, float] = field(default_factory=dict)
    preburst_bucket_median_error_km: dict[str, float] = field(default_factory=dict)
    preburst_bucket_counts: dict[str, int] = field(default_factory=dict)
    preburst_calibration_rate: float = float("nan")
    preburst_radius_scale_for_target: float = float("nan")

    def report(self) -> str:
        lines = [
            f"flights={self.n_flights} descent predictions={self.n_predictions}",
            f"mean final error = {self.mean_final_error_km:.2f} km "
            f"({self.n_final} flights followed to the ground)",
            f"calibration (error<=radius) = {self.calibration_rate * 100:.0f}% "
            f"(target {TARGET_COVERAGE * 100:.0f}%)",
            f"radius scale for {TARGET_COVERAGE * 100:.0f}% coverage = "
            f"{self.radius_scale_for_target:.2f}",
            "descent error by altitude-at-prediction (mean / median):",
        ]
        for key in self.bucket_mean_error_km:
            cov, rsc = self.bucket_calibration.get(key, (float("nan"), float("nan")))
            med = self.bucket_median_error_km.get(key, float("nan"))
            lines.append(
                f"  {key:>12}: {self.bucket_mean_error_km[key]:6.2f} / {med:5.2f} km "
                f"(n={self.bucket_counts[key]:>5})  cover {cov * 100:3.0f}%  "
                f"r-scale {rsc:.2f}"
            )
        if self.n_preburst:
            lines.append(
                f"pre-burst estimates: {self.n_preburst}, calibration "
                f"{self.preburst_calibration_rate * 100:.0f}%, radius scale "
                f"{self.preburst_radius_scale_for_target:.2f}; error by altitude "
                "on the way up (mean / median):")
            for key in self.preburst_bucket_mean_error_km:
                n = self.preburst_bucket_counts.get(key, 0)
                if not n:
                    continue
                lines.append(
                    f"  {key:>12}: {self.preburst_bucket_mean_error_km[key]:6.2f} / "
                    f"{self.preburst_bucket_median_error_km[key]:5.2f} km (n={n:>5})")
        if self.source_calibration:
            lines.append("calibration by wind source:")
            for src, (cov, rsc, n) in self.source_calibration.items():
                lines.append(f"  {src:>12}: cover {cov * 100:3.0f}%  "
                             f"r-scale {rsc:.2f}  (n={n})")
        if self.reliability:
            curve = "  ".join(f"{k}:{v * 100:.0f}%"
                              for k, v in self.reliability.items())
            lines.append(f"reliability (coverage at radius×scale): {curve}")
        return "\n".join(lines)


# The published radius is meant to be a ~68% (1-sigma) bound.
TARGET_COVERAGE = 0.68
# Scale factors for the reliability curve.
RELIABILITY_SCALES = (0.5, 1.0, 1.5, 2.0)


def _calib(ratios: list[float]) -> tuple[float, float]:
    """(coverage, r-scale-for-target) for one group of error/radius ratios."""
    if not ratios:
        return (float("nan"), float("nan"))
    cover = sum(1 for x in ratios if x <= 1.0) / len(ratios)
    return (cover, _coverage_scale(sorted(ratios), TARGET_COVERAGE))


def _median(vals: list[float]) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else 0.5 * (s[mid - 1] + s[mid])


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else float("nan")


def aggregate(results: list[ReplayResult]) -> Metrics:
    """Aggregate per-flight replays into accuracy/calibration metrics.

    The headline numbers, altitude buckets and calibration cover *descent*
    predictions; pre-burst estimates get their own buckets (see
    :class:`Metrics`)."""
    finals = [r.final_error_km for r in results if r.final_error_km is not None]
    bucket_err: dict[str, list[float]] = {_bucket_key(b): [] for b in ALT_BUCKETS}
    bucket_ratios: dict[str, list[float]] = {_bucket_key(b): [] for b in ALT_BUCKETS}
    pre_err: dict[str, list[float]] = {_bucket_key(b): [] for b in ALT_BUCKETS}
    pre_ratios: list[float] = []
    pre_inside = 0
    n_pre = 0
    source_ratios: dict[str, list[float]] = {}
    inside = 0
    total = 0
    ratios: list[float] = []
    for r in results:
        for rec in r.records:
            bkey = _bucket_for(rec.alt_at_pred)
            if rec.kind == PRED_PREBURST:
                n_pre += 1
                pre_inside += int(rec.inside_radius)
                pre_err[bkey].append(rec.error_km)
                if rec.uncertainty_km > 0:
                    pre_ratios.append(rec.error_km / rec.uncertainty_km)
                continue
            total += 1
            inside += int(rec.inside_radius)
            bucket_err[bkey].append(rec.error_km)
            if rec.uncertainty_km > 0:
                ratio = rec.error_km / rec.uncertainty_km
                ratios.append(ratio)
                bucket_ratios[bkey].append(ratio)
                source_ratios.setdefault(rec.source, []).append(ratio)
    reliability = {
        f"x{s:g}": (sum(1 for x in ratios if x <= s) / len(ratios) if ratios else float("nan"))
        for s in RELIABILITY_SCALES
    }
    return Metrics(
        n_flights=len(results),
        n_predictions=total,
        mean_final_error_km=_mean(finals),
        n_final=len(finals),
        bucket_mean_error_km={k: _mean(v) for k, v in bucket_err.items()},
        bucket_counts={k: len(v) for k, v in bucket_err.items()},
        calibration_rate=(inside / total) if total else float("nan"),
        radius_scale_for_target=_coverage_scale(ratios, TARGET_COVERAGE),
        bucket_calibration={k: _calib(v) for k, v in bucket_ratios.items()},
        source_calibration={k: (*_calib(v), len(v)) for k, v in source_ratios.items()},
        reliability=reliability,
        bucket_median_error_km={k: _median(v) for k, v in bucket_err.items()},
        n_preburst=n_pre,
        preburst_bucket_mean_error_km={k: _mean(v) for k, v in pre_err.items()},
        preburst_bucket_median_error_km={k: _median(v) for k, v in pre_err.items()},
        preburst_bucket_counts={k: len(v) for k, v in pre_err.items()},
        preburst_calibration_rate=(pre_inside / n_pre) if n_pre else float("nan"),
        preburst_radius_scale_for_target=_coverage_scale(pre_ratios, TARGET_COVERAGE),
    )


def _coverage_scale(ratios: list[float], target: float) -> float:
    """The factor every radius would need so ``target`` of predictions land
    inside it - i.e. the ``target`` quantile of error/radius ratios."""
    if not ratios:
        return float("nan")
    s = sorted(ratios)
    pos = target * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


# A landing-truth row this much older than the flight's *last* prediction is
# self-contradictory - predictions are only made mid-air, so the flight was
# demonstrably still flying after the recorded "landing". Seen when a bogus
# truth row was minted pre-launch (GPS settling at the pad): scoring 45 good
# descent predictions against the launch pad read as 75-96 km misses.
_TRUTH_BEFORE_PREDICTION_SLACK_S = 900.0


# A sonde lost before touchdown (a "timeout" landing) has no fix on the ground:
# the recorded position is the last one heard, up to a couple of km up, and the
# real landing sits further downwind. Scored against that fix, every earlier
# prediction is charged the remaining drift as "error" (roughly doubling the
# apparent low-altitude error). The
# final prediction - made from that last fix - is a far closer stand-in for
# where it actually came down. But it is only independent of predictions made
# well above it, so descent predictions within this much altitude of the last
# fix are left unscored for such flights.
PROJECTED_TRUTH_MARGIN_M = 3000.0


def accuracy_from_store(store: PredictionStore, limit: int = 200) -> list[ReplayResult]:
    """Build per-flight :class:`ReplayResult`s from *live* captured data: each
    recorded actual landing is the truth, scored against every prediction the
    daemon saved for that flight. Reuses the exact replay metrics, so
    'how correct were we?' on real flights reads the same as the offline harness.

    A landing closed out by silence in mid-air is scored against the flight's
    final prediction instead of the last-heard fix (``truth_source =
    "projected"``; see :data:`PROJECTED_TRUTH_MARGIN_M`).
    """
    results: list[ReplayResult] = []
    for lnd in store.recent_landings(limit=limit):
        launch_day = date.fromisoformat(lnd["launch_day"])
        preds = store.predictions_for(lnd["serial"], launch_day)
        if not preds:
            continue
        if lnd.get("landed_at"):
            landed_at = datetime.fromisoformat(lnd["landed_at"])
            last_pred = max(datetime.fromisoformat(p["predicted_at"]) for p in preds)
            lag = (last_pred - landed_at).total_seconds()
            if lag > _TRUTH_BEFORE_PREDICTION_SLACK_S:
                log.warning("skipping %s: predictions ran %.0f min past the "
                            "recorded landing - the truth row is suspect",
                            lnd["serial"], lag / 60.0)
                continue
        truth_lat, truth_lon = lnd["land_lat"], lnd["land_lon"]
        res = ReplayResult(serial=lnd["serial"], truth_lat=truth_lat,
                           truth_lon=truth_lon, launch_day=lnd["launch_day"])
        min_alt: float | None = None
        if lnd.get("detected_by") == "timeout":
            final = next((p for p in reversed(preds)
                          if (p.get("kind") or PRED_DESCENT) == PRED_DESCENT), None)
            if final is not None:
                truth_lat, truth_lon = final["land_lat"], final["land_lon"]
                res.truth_lat, res.truth_lon = truth_lat, truth_lon
                res.truth_source = "projected"
                base = lnd.get("land_alt")
                if base is None:
                    base = final["alt_at_pred"] or 0.0
                min_alt = base + PROJECTED_TRUTH_MARGIN_M
        for p in preds:
            kind = p.get("kind") or PRED_DESCENT
            alt = p["alt_at_pred"] if p["alt_at_pred"] is not None else 0.0
            if min_alt is not None and kind == PRED_DESCENT and alt < min_alt:
                continue
            err = haversine_km(p["land_lat"], p["land_lon"], truth_lat, truth_lon)
            sim = (datetime.fromisoformat(p["land_eta"])
                   - datetime.fromisoformat(p["predicted_at"])).total_seconds()
            res.records.append(PredRecord(
                alt_at_pred=alt,
                error_km=err,
                uncertainty_km=p["uncertainty_radius_km"],
                sim_seconds=sim,
                source=p["source"],
                inside_radius=err <= p["uncertainty_radius_km"],
                kind=kind,
            ))
        results.append(res)
    return results


def _bucket_key(b: tuple[int, int]) -> str:
    lo, hi = b
    return f"{lo // 1000}-{hi // 1000}km"


def _bucket_for(alt: float) -> str:
    for lo, hi in ALT_BUCKETS:
        if lo <= alt < hi:
            return _bucket_key((lo, hi))
    return _bucket_key(ALT_BUCKETS[-1])


# ---- ablation --------------------------------------------------------------
# Run the same corpus once per wind-assembly variant so each component's
# contribution is measured, not assumed. If a component buys nothing, drop it.


@dataclass(slots=True)
class AblationMode:
    name: str
    description: str
    wants_gfs: bool                       # mode gets the GFS source (if available)
    configure: Callable[[Config], None]   # in-place tweak of a copied config


def _measured_only(cfg: Config) -> None:
    pass                                   # GFS withheld via wants_gfs=False


def _model_only(cfg: Config) -> None:
    cfg.predict.use_measured_winds = False


def _blend(cfg: Config) -> None:
    cfg.profile.correction_mode = "blend"
    cfg.profile.descent_refresh_enabled = False


def _blend_refresh(cfg: Config) -> None:
    cfg.profile.correction_mode = "blend"


def _bias_refresh(cfg: Config) -> None:
    cfg.profile.correction_mode = "bias"   # production default


def _gfs_only(cfg: Config) -> None:
    # quantifies HRRR-over-GFS: identical to blend+refresh when no HRRR cache
    cfg.hrrr.enabled = False


ABLATION_MODES: list[AblationMode] = [
    AblationMode("measured-only", "ascent column only, no model winds",
                 False, _measured_only),
    AblationMode("model-only", "model (GFS) winds only, measured column ignored",
                 True, _model_only),
    AblationMode("blend", "model + measured ascent column (no live refresh)",
                 True, _blend),
    AblationMode("blend+refresh", "model + measured column, refreshed during descent",
                 True, _blend_refresh),
    AblationMode("bias+refresh", "model shifted by the measured-minus-model bias",
                 True, _bias_refresh),
    AblationMode("gfs-only", "blend+refresh with HRRR disabled (GFS only)",
                 True, _gfs_only),
]


@dataclass(slots=True)
class AblationOutcome:
    mode: AblationMode
    metrics: Metrics
    results: list[ReplayResult]
    gfs_available: bool


def run_ablation(
    corpus_dir,
    cfg: Config | None = None,
    ground_fn: GroundFn | None = None,
    modes: list[str] | None = None,
    limit: int | None = None,
    gfs_factory: Callable[[Config], GFSWindSource | None] | None = None,
    jobs: int = 1,
    with_dem: bool = False,
) -> dict[str, AblationOutcome] | None:
    """Backtest the corpus once per ablation mode.

    Each mode runs on a deep copy of ``cfg`` so the variants stay independent.
    ``gfs_factory`` builds the model wind source per mode (default: the GFS
    cache at ``cfg.gfs.path``); modes that want model winds but find none still
    run - their record counts expose the degradation honestly. Returns None if
    the corpus is empty.

    ``jobs > 1`` replays each mode via :func:`backtest_corpus_parallel`; the
    sources are then rebuilt per worker from config, so injected ``ground_fn``/
    ``gfs_factory`` objects can't be honoured - pass ``with_dem`` instead.
    """
    import copy

    cfg = cfg or Config()
    if jobs > 1 and (ground_fn is not None or gfs_factory is not None):
        raise ValueError("jobs > 1 rebuilds sources from config per worker; "
                         "use with_dem= instead of ground_fn/gfs_factory")
    wanted = ABLATION_MODES if modes is None else [
        m for m in ABLATION_MODES if m.name in set(modes)]
    if modes is not None and len(wanted) != len(set(modes)):
        known = {m.name for m in ABLATION_MODES}
        raise ValueError(f"unknown ablation mode(s): {sorted(set(modes) - known)}")

    if gfs_factory is None:
        def gfs_factory(c: Config):
            from .hrrr import make_wind_source
            return make_wind_source(c)

    outcomes: dict[str, AblationOutcome] = {}
    for mode in wanted:
        mode_cfg = copy.deepcopy(cfg)
        mode.configure(mode_cfg)
        gfs = gfs_factory(mode_cfg) if mode.wants_gfs else None
        if jobs > 1:
            log.info("ablation mode %s (%d jobs)", mode.name, jobs)
            results = backtest_corpus_parallel(
                corpus_dir, cfg=mode_cfg, with_dem=with_dem,
                with_gfs=mode.wants_gfs, limit=limit, jobs=jobs)
        else:
            results = backtest_corpus(corpus_dir, cfg=mode_cfg, ground_fn=ground_fn,
                                      gfs_source=gfs, limit=limit)
        if not results:
            return None
        outcomes[mode.name] = AblationOutcome(
            mode=mode, metrics=aggregate(results), results=results,
            gfs_available=gfs is not None)
    return outcomes


def ablation_report(outcomes: dict[str, AblationOutcome]) -> str:
    """Human-readable comparison: headline numbers per mode, then the
    per-flight final-error matrix (modes as columns)."""
    name_w = max(len(n) for n in outcomes) + 2
    lines = ["ablation over the wind-assembly pipeline:", ""]
    header = (f"{'mode':<{name_w}} {'flights':>7} {'preds':>6} "
              f"{'final err':>10} {'calib':>6} {'r-scale':>8}  notes")
    lines.append(header)
    lines.append("-" * len(header))
    for name, o in outcomes.items():
        m = o.metrics
        note = o.mode.description
        if o.mode.wants_gfs and not o.gfs_available:
            note += " [NO GFS DATA - degraded]"
        lines.append(
            f"{name:<{name_w}} {m.n_flights:>7} {m.n_predictions:>6} "
            f"{m.mean_final_error_km:>8.2f}km {m.calibration_rate:>5.0%} "
            f"{m.radius_scale_for_target:>8.2f}  {note}")

    serials: list[str] = []
    for o in outcomes.values():
        for r in o.results:
            if r.serial not in serials:
                serials.append(r.serial)
    mode_names = list(outcomes)
    lines.append("")
    lines.append("per-flight final error (km):")
    lines.append("  " + f"{'serial':>12} " + " ".join(f"{n:>14}" for n in mode_names))
    for s in serials:
        cells = []
        for n in mode_names:
            err = next((r.final_error_km for r in outcomes[n].results
                        if r.serial == s), None)
            cells.append(f"{err:>14.2f}" if err is not None else f"{'-':>14}")
        lines.append("  " + f"{s:>12} " + " ".join(cells))
    return "\n".join(lines)
