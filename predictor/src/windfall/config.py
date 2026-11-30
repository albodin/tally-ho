"""Prediction-engine configuration.

Config comes from a TOML file plus environment-variable overrides
(``WINDFALL_<SECTION>_<KEY>`` when running standalone). The tally-ho app embeds
this config by subclassing :class:`Config` with its service-level sections and
its own env prefix, so the engine's knobs are tuned identically in both worlds.
"""

from __future__ import annotations

import logging
import os
import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


@dataclass(slots=True)
class TrackerConfig:
    burst_drop_m: float = 300.0            # alt below running max to call burst
    burst_consecutive: int = 3             # consecutive negative-rate frames
    # A flight may only enter DESCENT once its apogee is this far above the
    # ground. A sonde cold-starting on the launch pad can emit a sustained
    # fake "descent" (GPS altitude settling downward), which used to walk the
    # state machine to DESCENT → LANDED and mint a landing-truth row + LANDED
    # alert *at the launch site* (26004618, 2026-07-12). Genuine flights -
    # watched from launch or first heard already falling - are far above this.
    # Note: with no DEM wired the ground is flat 0 m, so at high-elevation
    # sites this gate degrades to an MSL check.
    min_airborne_agl_m: float = 1000.0
    # Record a landing-truth row (accuracy ground truth) only when the flight
    # actually fell this far. Defense in depth behind min_airborne_agl_m: a
    # "landing" whose fix is within this of the flight's apogee never saw a
    # real descent, and a poisoned truth row silently corrupts calibration.
    landing_truth_min_fall_m: float = 1000.0
    # A burst altitude is only *recorded* (and fed to the per-site prior) once the
    # flight has been observed to genuinely climb this far above its first fix. A
    # sonde first heard already descending (launched out of range, drifted into
    # reception on the way down) never gains this, so it is tracked as DESCENT but
    # keeps ``burst_alt = None`` - we never saw its burst, so it must not poison
    # the climatology with a bogus low "burst" at the first-heard altitude.
    ascent_min_gain_m: float = 500.0
    # Undo a called burst if the sonde later climbs back this far above the
    # recorded burst altitude: a strong downdraft (or a GPS spike poisoning
    # max_alt) can briefly fake the drop, but a real burst never re-ascends. The
    # revert clears burst_alt so the *real* burst higher up is the one recorded.
    burst_revert_climb_m: float = 500.0
    float_rate_abs_mps: float = 1.0        # |vert rate| below this = floaty
    float_min_alt_m: float = 12_000.0      # only consider FLOAT above this band
    float_window_seconds: float = 300.0    # sustained window to declare FLOAT
    landed_alt_above_ground_m: float = 300.0  # near-ground band for LANDED
    landed_timeout_seconds: float = 180.0  # telemetry gap while low → LANDED
    # A DESCENT flight that drops below the radio horizon *above* the low band
    # (common in hills, where the last fix is 2-3 km up) is on the ground within
    # minutes; after this gap it is closed out - without a landing-truth record,
    # since the last fix was nowhere near the ground.
    descent_lost_timeout_seconds: float = 600.0
    # An ASCENT flight silent this long is down: the radio horizon only grows on
    # the way up, so losing an ascending sonde for good means the tracker missed
    # the rest of the flight (it was stopped with sondes aloft, or the sonde
    # died). 90 min covers a worst-case remaining climb + descent; without this,
    # such flights sat "mid-air" until stale_flight_seconds. Closed out as
    # EXPIRED - the mid-ascent last fix is nowhere near the landing. FLOAT is
    # exempt (floaters legitimately stay up for hours) and keeps the stale sweep.
    ascent_lost_timeout_seconds: float = 5400.0
    # A flight silent this long is over no matter its altitude (drifted out of
    # receiver range mid-air). It is closed out WITHOUT a landing record and
    # evicted from memory, so it stops showing as active forever.
    stale_flight_seconds: float = 6 * 3600.0
    # Claim a launch site only when the first frame is this close to the ground
    # (AGL when a DEM is wired, MSL over the flat fallback). A sonde first heard
    # already high launched out of range - its launch site is unknown, and
    # pinning the map's 🚀 to the first-heard position would be wrong.
    launch_max_agl_m: float = 1500.0
    new_ascent_climb_m: float = 500.0      # climb above the LANDING alt to declare a fresh flight
    # ...sustained for this many consecutive frames. A landed sonde keeps pinging
    # from the ground for hours with noisy GPS fixes; one (or two) high fixes must
    # not resurrect it into a ghost ASCENT flight - a real relaunch keeps climbing.
    new_ascent_consecutive: int = 3
    # A timeout landing is provisional - silence while low is usually touchdown
    # cutting the link, but sometimes just a reception gap. Frames heard later
    # at least this far BELOW the declared landing altitude...
    redescent_drop_m: float = 150.0
    # ...for this many consecutive frames mean the sonde is still falling:
    # DESCENT reopens and the real landing supersedes the provisional one.
    # Sustained for the same reason as new_ascent_consecutive - noisy ground
    # fixes must not reopen a real landing.
    redescent_consecutive: int = 3
    # A timeout-landed sonde still pinging is reporting better landing truth
    # than the fix recorded at the close-out (the last frame heard BEFORE the
    # silence, possibly hundreds of metres short). Refresh the recorded
    # landing once a later fix moves this far horizontally, or this much
    # lower, from the recorded one - thresholds sized above ordinary ground
    # GPS wander so noise doesn't churn the row. (Used by the app; refinement
    # never re-alerts.)
    landing_refine_move_m: float = 50.0
    landing_refine_alt_m: float = 30.0
    # Flown-track breadcrumb capture (the actual path, launch → now, for the map).
    # A frame is appended to the track once it has moved enough since the last
    # kept point - downsamples the dense telemetry so the stored trail stays small.
    track_min_move_m: float = 250.0        # ...this far horizontally, OR
    track_min_alt_m: float = 200.0         # ...this much in altitude, OR
    track_min_interval_s: float = 30.0     # ...at least this long since the last point
    # Vertical rate from a least-squares fit of altitude vs time over a short
    # sliding window rather than a single frame pair - GPS altitude noise on
    # 1 Hz pairs is 1-3 m/s, comparable to the descent rate near the ground.
    # Feeds burst/float/landed detection and the ballistic descent samples.
    vrate_window_seconds: float = 25.0
    vrate_min_points: int = 3              # fall back to the frame pair below this
    vrate_min_span_seconds: float = 4.0    # ...or when the window spans less time
    # Frame-level teleport gate. The wind profile is already
    # protected by the segment plausibility gate, but the state machine was not:
    # one corrupt frame (DFM teleports in the wild) poisons ``max_alt`` forever,
    # degrading burst detection to rate-only and recording a garbage burst_alt
    # into climatology. A frame implying an impossible speed from the last
    # accepted fix is rejected outright; after ``glitch_accept_after``
    # *consecutive* rejections the new position is accepted as real (the sonde
    # genuinely is where it says - we were wrong, stop fighting the data).
    glitch_horizontal_mps: float = 250.0   # max plausible ground speed (jet ~120)
    glitch_vertical_mps: float = 150.0     # max plausible |vrate| (fall peaks ~75)
    glitch_accept_after: int = 5


@dataclass(slots=True)
class ProfileConfig:
    bin_size_m: float = 150.0
    max_horizontal_mps: float = 200.0     # plausibility gate
    # Max |vertical rate| for a valid segment. Must clear real post-burst fall
    # rates (40-70 m/s in thin air) or descent live-refresh silently rejects the
    # very bins it should be updating right after burst; real GPS teleports
    # imply hundreds of m/s, so the glitch margin survives the higher bound.
    max_alt_step_mps: float = 90.0
    min_dt_seconds: float = 0.5           # ignore segments shorter than this
    # Measured→GFS blending. The ascent column is gospel
    # near where/when it was sampled; as the descending payload drifts away or
    # the sample ages, trust shifts toward GFS. Only active when a 4-D GFS wind
    # field is available; weight = exp(-(distance/D + age/A)).
    gfs_blend_enabled: bool = True
    gfs_blend_distance_km: float = 60.0   # e-folding horizontal distance of trust
    gfs_blend_age_s: float = 5400.0       # e-folding age of trust (1.5 h)
    # Below this height above ground the measured column is ignored outright in
    # favour of model winds: boundary-layer winds at the landing
    # zone are terrain-local, and the launch-site measurement misleads there.
    # Only active when a ground model and a 4-D model field are both wired.
    gfs_blend_min_agl_m: float = 3000.0
    # An interior altitude gap in the measured profile wider than this (e.g. a
    # reception dropout) is filled from GFS instead of lerping across it.
    interior_gap_fill_m: float = 600.0
    # How the measured column corrects the model field:
    #   "bias"  - correct: wind = model + w·(measured - model at the place/time
    #             the layer was actually sampled). Preserves the model's own
    #             spatial structure; the measurement only shifts it. The shift
    #             is a property of the forecast, so it is trusted much further
    #             than the measured wind itself (the bias_* constants below).
    #   "blend" - replace: wind = w·measured + (1-w)·model, w decaying with the
    #             gfs_blend_* constants above and cut off below the AGL floor.
    # Measured on real descents, the bias form cut the wind part of the
    # landing error ~18% from above 10 km, ~5% lower down.
    correction_mode: str = "bias"
    # Bias mode's weight w = bias_weight · exp(-(distance/bias_distance_km +
    # age/bias_age_s)). The measured best weight on the ascent's
    # measured-minus-model offset was ~0.75 nearby, ~0.5 at 100-200 km and two
    # hours' separation - far wider than the blend's 60 km / 1.5 h.
    bias_weight: float = 0.8              # never the full offset: part of it is noise
    bias_distance_km: float = 250.0
    bias_age_s: float = 14400.0
    # Below gfs_blend_min_agl_m above ground the weight tapers linearly to this
    # fraction of itself at the surface (boundary-layer flow is terrain-local,
    # but the offset keeps some signal there). 0 = no correction at the ground.
    bias_floor_weight: float = 0.4
    # Live refresh: descent telemetry is itself a wind
    # measurement - closer to the landing zone and newer than the ascent column.
    # When enabled, descent frame pairs keep updating the profile bins they
    # re-cross, with the old bin contents down-weighted so the fresher, nearer
    # sample dominates quickly.
    descent_refresh_enabled: bool = True
    # Effective prior weight of an already-populated bin when a descent sample
    # refreshes it - the old vector average counts as at most this many samples.
    descent_refresh_n_cap: int = 8


@dataclass(slots=True)
class DescentConfig:
    transient_seconds: float = 45.0       # discard post-burst transient
    transient_drop_m: float = 1000.0      # ...or first ~1 km of descent
    b_min: float = 2.0                    # ballistic constant clamp
    b_max: float = 30.0
    recency_halflife_s: float = 120.0     # weight recent descent points more
    min_fit_points: int = 4               # below this, use single-point shortcut
    default_b: float = 5.5                # ballistic constant for pre-burst/no-data
    # Density exponent of the fall-speed law v = b·rho^-alpha, used until the
    # receiver has learned its own per-family value from finished flights
    # (see windfall.climatology). Constant drag would be 0.5; real sondes shed
    # drag as the air thickens and measure ~0.4 (0.33-0.50 by family) - at 0.5
    # a constant fitted at 25-30 km is ~40% too small for the lower air and
    # the landing runs 10-20 km long. 0.5 restores the old constant-drag model.
    density_exponent: float = 0.4
    # How far a flight's exponent typically sits from that value (1-sigma),
    # before anything is learned. Sizes both how readily the flight's own
    # evidence moves the exponent and the ETA spread of the ensemble. 0 pins
    # the exponent (no per-flight refinement, no spread).
    density_exponent_sigma: float = 0.13
    # A flight's own exponent so far (slope of ln v on ln rho) only loosely
    # predicts the rest of its fall; this is that looseness (1-sigma), i.e.
    # how much the per-flight slope is trusted against the prior. 0 ignores
    # the flight's own slope.
    exponent_slope_sigma: float = 0.15
    # Descent character sometimes changes mid-fall (balloon remnants detach,
    # the chute finally inflates ~5-10 km down where air thickens). When the
    # recent per-point ballistic constants step away from the older ones by
    # more than this relative jump, the fit resets to post-change samples only.
    regime_change_rel: float = 0.25
    regime_recent_points: int = 12        # window defining "recent" for the test
    # Pseudo-count shrink of the fitted ballistic constant toward the learned
    # prior: B* = (prior_strength·μ0 + n_points·B̂) / (prior_strength + n_points).
    # Off by default since 2026-12: the exponent refinement already weighs the
    # speed seen now against the family's chutes (with the right lever arm for
    # the altitude), and shrinking B on top of it counted the prior twice -
    # on real flights it cost accuracy in the first minutes after burst.
    # 6.0 restores the old behaviour.
    prior_strength: float = 0.0
    # Whose past flights count as "this chute": "site" = flights launched from
    # the same site (falling back to the same sonde variant, then the same
    # type, while the narrower history is too short), "subtype" = the variant,
    # "type" = every variant of the type pooled (the pre-2026-12 behaviour).
    # Sites rig the same type differently enough to fall at very different
    # speeds.
    chute_scope: str = "site"
    # Use how a family's ballistic constant and exponent move together across
    # flights (a chute that fails to open is both faster and scales less with
    # density). false treats them as independent.
    chute_correlation: bool = True


@dataclass(slots=True)
class IntegratorConfig:
    # Step of the best-guess track. 2 s lands within 10 m of 1 s on real
    # flights (the midpoint scheme's error is far below the wind's) at half
    # the per-prediction cost.
    dt_seconds: float = 2.0
    max_iterations: int = 200_000         # runaway guard
    max_sim_seconds: float = 6 * 3600.0


@dataclass(slots=True)
class EnsembleConfig:
    # Monte Carlo landing ensemble. The error sources are
    # explicit, so sample them: ballistic constant (fit residual), burst altitude
    # and ascent rate (pre-burst), and a vertically-correlated wind error. Each
    # member runs the production integrator; the ensemble mean is the landing
    # estimate and the spread quantile is the uncertainty radius.
    enabled: bool = True
    n_members: int = 100                  # descent ensemble size
    n_members_preburst: int = 60          # pre-burst sweep runs for every sonde aloft
    # Member step. The ring is a spread statistic: at 4 s its size and its
    # coverage of real landings are unchanged from 2 s (within 1%), for 1.7x
    # less time per ensemble.
    dt_seconds: float = 4.0
    # Refresh the ensemble at most this often per flight (sonde time); between
    # refreshes the cached mean-offset/radius rides on the per-frame
    # deterministic prediction. Keeps per-frame descent predictions cheap.
    min_interval_seconds: float = 60.0
    wind_sigma_measured_mps: float = 1.2  # wind error inside the measured column
    wind_sigma_extrapolated_mps: float = 3.0  # ...in extrapolated/GFS air
    wind_corr_length_m: float = 1500.0    # vertical correlation length of wind error
    # Per-member CONSTANT wind offset (m/s per component), drawn once per member.
    # The AR(1) noise above decorrelates over ~wind_corr_length_m and averages
    # out over a 25 km descent, so it cannot represent the *systematic* model
    # bias every member shares - which is exactly the error mode that made the
    # published radii cover only 52% instead of 68% on the full-corpus backtest
    # (2026-06-10). Calibration knob: tune against `windfall backtest`.
    wind_bias_sigma_mps: float = 1.5
    # Size the wind spread from THIS flight's ascent measured-minus-model
    # residual instead of the three global sigmas above, whenever a measured
    # column and a model field are both present. The residual Δ(z) = measured −
    # model is a free, same-day measurement of the forecast error for this exact
    # flight; a calm well-forecast day then gets a tight ensemble and a
    # high-disagreement day a wide one - per-flight, not corpus-average. Falls
    # back to the constants below the bin count / when no model field exists.
    wind_stats_enabled: bool = True
    wind_stats_min_bins: int = 8          # residual samples needed to trust it
    wind_stats_extrap_k: float = 1.5      # extrapolated-column error vs measured residual
    wind_stats_sigma_floor_mps: float = 0.5   # never claim better than this
    # In "bias" correction mode the residual has already been added back to the
    # model inside the measured column, so the wind error left there is a
    # fraction of the residual the spread is sized from - this fraction. At 1.0
    # (the residual itself) descent rings ran about twice the width their own
    # coverage target needs; at 0.4 every altitude band covers at least its
    # 68% target on real landings. No effect in "blend" mode or outside the
    # column.
    wind_corrected_scale: float = 0.4
    wind_stats_sigma_cap_mps: float = 15.0
    b_sigma_rel_fit: float = 0.05         # relative B spread floor for a real fit
    b_sigma_rel_shortcut: float = 0.18    # ...for the single-point shortcut
    b_sigma_rel_preburst: float = 0.30    # ...for the assumed pre-burst chute
    burst_alt_sigma_m: float = 1500.0     # pre-burst: burst-altitude spread
    ascent_rate_sigma_rel: float = 0.10   # pre-burst: ascent-rate spread
    quantile: float = 0.68                # radius = this quantile of member spread
    # What the published landing point is. "track": the single best-guess
    # trajectory, with the ring measured around it. "mean": the members' mean
    # (the ring around that) - the behaviour before 2026-11. Fall-time errors
    # are skewed, so the mean sits downwind of the most likely landing; scored
    # on real landings the track was closer at every altitude.
    point_estimate: str = "track"
    seed: int | None = None               # fixed RNG seed (None → stable per flight)
    # Run the descent AND pre-burst ensembles through the vectorised
    # (batch-across-members) integrators (windfall.ensemble_vec). Statistically
    # equivalent to the scalar ensembles but NOT bit-identical (the RNG draw
    # order differs). Corpus-validated: descent 2026-07-14 (mean final error
    # 0.255 vs 0.267 km, calibration 76.3% vs 76.6%, per-flight landings within
    # a Monte-Carlo ~45 m median), pre-burst 2026-07-16 (see the CHANGELOG
    # entry). Set False to fall back to the scalar reference.
    vectorized: bool = True
    # With the vectorised ensemble on a GFS/blend field: sample the model column
    # once per step at the member centroid and share it across all members,
    # instead of once per ~5 km position bucket. The dropped horizontal variation
    # across the member cloud (~10 km vs the 0.25°/~28 km GFS grid) is far
    # smaller than the wind noise the ensemble adds on purpose, and this is what
    # makes the GFS path as fast as the measured one. Set False for the exact
    # per-bucket sampling (the A/B reference).
    gfs_shared_column: bool = True


@dataclass(slots=True)
class UncertaintyConfig:
    # Heuristic uncertainty radius. Constants are calibration
    # knobs - tune against the replay harness.
    base_km: float = 0.2                  # irreducible floor near ground
    per_hour_measured_km: float = 1.5     # km of error per hour of measured flight
    per_hour_extrapolated_km: float = 6.0  # ...per hour of extrapolated/GFS column
    fit_residual_km_per_mps: float = 0.15  # descent-fit residual contribution
    # Multiplier on every published radius (ensemble and heuristic alike). The
    # backtest reports `radius scale for 68% coverage` - the measured value
    # drops straight in here, closing the calibration loop the harness was
    # already measuring but nothing consumed.
    radius_scale: float = 1.0


@dataclass(slots=True)
class PredictConfig:
    # Pre-burst landing estimates for sondes still ascending/floating.
    # Informational only - alerts stay gated on DESCENT. Refreshed for
    # every active flight on the maintenance tick (see ``predict_active_seconds``).
    preburst_enabled: bool = True
    predict_active_seconds: float = 30.0  # cadence of the airborne-flight sweep
    path_max_points: int = 64             # max sampled points in a predicted path
    # Re-predict a DESCENT flight at most this often (sonde time). Telemetry is
    # ~1 Hz but the answer barely moves frame-to-frame; predicting every frame
    # just burns the ingest thread and bloats the predictions table. The burst
    # transition itself always predicts immediately.
    descent_predict_seconds: float = 10.0
    # Publish a pre-burst estimate only when the wind column ahead is known:
    # GFS reachable above the measured range, OR the measured column already
    # covers at least this fraction of the estimated-burst column. Without
    # this gate, an early-ascent sonde's whole flight gets advected by its
    # topmost (boundary-layer) wind clamped over 30 km of column - errors of
    # 100+ km published with a straight face. No path beats a junk path.
    preburst_min_coverage: float = 0.7
    # Climb at the launch site's learned rate profile (balloons slow through
    # the upper troposphere and speed up in the stratosphere, 15-20% each way,
    # the same way flight after flight) instead of holding the rate seen so
    # far to burst. false = the old constant rate.
    climb_profile: bool = True
    # How far this flight's own pace moves that profile: the profile is scaled
    # by (rate seen over the last climb_window_m / the profile's rate there)
    # raised to this power. 0 flies the site's typical climb regardless of
    # this balloon; 1 trusts one noisy stretch of climb completely.
    climb_ratio_power: float = 0.5
    climb_window_m: float = 5000.0
    # Ablation switch: when False the measured ascent column is
    # ignored entirely and predictions run on model (GFS) winds alone - the
    # baseline that tells you what the ascent correction actually buys.
    use_measured_winds: bool = True
    # Prediction workers in the host app (0 = auto: half the CPU cores,
    # capped at 4). One busy worker no longer queues every other flight behind
    # it - idle workers take the next flight's request. Each flight's own
    # requests stay serialized regardless of pool size.
    workers: int = 0
    # How the workers execute. "threads": one process, cheap, shares caches
    # and hot-applied settings; parallel wherever numpy/GRIB work releases the
    # GIL, but the pure-Python integration steps take turns. "processes":
    # each worker is its own interpreter - fully parallel on N cores - at the
    # cost of settings frozen at start and spawn overhead. With the mmap
    # stores on (gfs.cube_store / dem.tile_store) the processes share one
    # physical copy of the cubes and tiles, and their cache budgets are
    # pre-split so the pool total stays within the configured MBs. Switch
    # when prediction load visibly outruns threads.
    pool: str = "threads"


@dataclass(slots=True)
class DEMConfig:
    path: str = "dem"                     # directory of DEM tiles
    enabled: bool = True                  # if False or unavailable → flat-ground fallback
    # "glo30": Copernicus GLO-30 tiles, resolved by their global naming scheme.
    # "tiles": any GeoTIFF set, indexed by each file's bounds (drop USGS 3DEP
    #          10 m 1°x1° tiles - or any geographic-CRS rasters - in `path`).
    # "auto":  GLO-30 names if present, else the bounds index.
    source: str = "auto"
    # Auto-download the GLO-30 tiles covering the capture ROI on an in-app timer
    # thread (like GFS/HRRR). Terrain is static: once the ROI's tiles are on
    # disk every pass is a free existence check, and only a subscriber edit that
    # grows the ROI fetches more. Set False to manage tiles yourself (pre-seeded
    # read-only mount, scripts/prefetch_dem.sh, or a 3DEP set).
    download_in_process: bool = True
    download_check_seconds: float = 300.0  # re-check cadence (ROI can grow)
    # Parallel tile fetches per pass (clamped 1..16).
    download_workers: int = 4
    download_url: str = "https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif"
    # Terrain is read as whole tiles held in RAM and sampled with numpy. A
    # rasterio windowed read costs ~180 us *per point*; the same bilinear
    # against a resident tile is ~0.5 us, and one tile read (~80 ms, 52 MB for
    # a GLO-30 1°x1° tile) pays for itself after ~7 ensemble steps - an
    # ensemble asks for ~100k elevations per prediction. This bounds the
    # resident set, evicted least-recently-used. 0 disables it, restoring
    # per-point reads for hosts with no memory to spare.
    tile_cache_mb: float = 2048.0
    # Keep each decoded tile as a raw ``<tile>.tif.dem/`` sidecar next to the
    # GeoTIFF and serve it memory-mapped: every process shares one physical
    # copy (a worker pool no longer multiplies tiles by its size), the pages
    # are reclaimable page cache instead of anonymous RAM, and mapped tiles
    # cost nothing against tile_cache_mb. Costs ~52 MB disk per GLO-30 tile;
    # degrades to plain RAM tiles on a read-only DEM mount. See
    # :mod:`windfall.mmstore`.
    tile_store: bool = True


@dataclass(slots=True)
class GFSConfig:
    path: str = "gfs"                     # shared volume of downloaded GRIB
    enabled: bool = False                 # off until a downloaded cycle exists
    # How often to look for a newer forecast cycle. GFS runs every 6 h and
    # publishes ~3.5-4 h later, at no fixed minute; checking only every 6 h
    # from whenever the daemon happened to start left the newest cycle unused
    # for up to 6 h - and, started at the wrong phase, flew the hours past
    # f012 on winds frozen at the old cycle's last forecast hour. A check that
    # finds nothing new is one small request.
    download_cadence_hours: float = 0.5
    download_in_process: bool = True      # run the downloader as an in-app timer
                                          # thread (no separate container)
    # Concurrent forecast-hour fetches per cycle (clamped 1..16, like the DEM
    # tile workers): each hour is an independent ranged download to its own
    # file, and one at a time leaves most of the pipe idle.
    download_workers: int = 4
    # Hourly forecast steps so any prediction time has a tight bracketing pair
    # (the wind field interpolates between the two nearest valid hours).
    download_fxx: list = field(default_factory=lambda: list(range(13)))
    # Wind + geopotential height + temperature (temperature → real GFS density),
    # isobaric ("mb") levels only - surface/10m/tropopause messages are dead
    # weight. Non-capturing group keeps pandas' str.contains warning quiet.
    download_levels: str = r":(?:UGRD|VGRD|HGT|TMP):\d+(?:\.\d+)? mb:"
    # A cycle only becomes usable this long after its run time - GFS lands on
    # the open-data bucket ~3.5-4 h after the hour. Keeps backtests honest
    # (no forecast that wasn't published yet); a no-op for live caches.
    publication_latency_hours: float = 3.8
    # A prediction flies through this many hours of forecast past its own
    # time: the bracketing pair of files plus the same cycle's later hours,
    # time-interpolated. With only the pair (0) the wind freezes at the second
    # file's valid time - at most an hour ahead - for the rest of the flight.
    lookahead_hours: float = 3.0
    # Half-width (degrees) of the subgrid loaded around the flight: downloaded
    # files are level-subset but spatially GLOBAL (GRIB byte ranges are
    # per-message), and a full 0.25° cube is ~1 GB as float arrays - the
    # window is a few MB. 5° ≈ 550 km, far beyond any drift.
    # Ignored while global_cubes is on.
    window_deg: float = 5.0
    # Cache one decoded cube per FILE (the whole grid) instead of one per file
    # and ~1° flight bucket. Reading costs the same either way - cfgrib scans
    # every message header in the file whatever window comes out - so windowed
    # cubes buy memory at the price of a full re-scan for every site more than
    # ~1° from the last one. Across many sites that multiplies the dominant
    # cost: one real outlook sweep (61 sites, 868 launches) touched 2,367
    # (file, bucket) keys over 57 files - 41x the necessary decoding, ~63 min
    # of CPU instead of ~1.5. Set false only where cube_cache_mb has to stay
    # under a few hundred MB.
    global_cubes: bool = True
    # Memory budget for decoded in-RAM cubes, evicted least-recently-used once
    # the resident set exceeds it (on top of the lease TTL). This is the knob
    # that decides how much GRIB re-decoding a wide sweep pays: launches are
    # simulated in launch order, so even a few files resident covers the
    # working set. Size it to hold at least one bracketing PAIR: at current
    # level counts a 0.25° global cube is ~1.1 GB as float64 (~275 MB at
    # 0.5°); memory-mapped cube-store cubes cost nothing against it. The
    # actively-sampled pair is never evicted even over budget (trimming it
    # would just re-decode per prediction), so an undersized budget degrades
    # to a soft bound rather than thrash.
    cube_cache_mb: float = 3072.0
    # Keep each decoded global cube as a raw float32 ``<file>.cube/`` sidecar
    # next to the GRIB and serve it memory-mapped. One decode per file
    # machine-wide (concurrent misses queue on a file lock, across processes
    # too), every process shares one physical copy, the pages are reclaimable
    # page cache rather than anonymous RAM - and mapped cubes cost nothing
    # against cube_cache_mb. float32 is beyond GRIB's own packed precision, so
    # only sub-mm/sub-mm/s noise vs the float64 in-RAM path. Sidecars are
    # pruned with their GRIB. Ignored while global_cubes is off (windowed
    # cubes are keyed per flight area - small, and not shareable by name).
    cube_store: bool = True
    # After a live (latest-cycle) download, delete cached cycles older than
    # this (~1.6 GB/cycle, ~6 GB/day unpruned). 0 disables - the default, so
    # a bare CLI run can never eat a manually curated backtest archive;
    # deployments set it (docker-compose does). Pinned-date downloads
    # (fetch-gfs / --date backtest fetches) never prune.
    keep_hours: float = 0.0


@dataclass(slots=True)
class HRRRConfig:
    """HRRR - NOAA's 3 km CONUS model, hourly cycles. Far better boundary-layer
    and terrain-flow winds than GFS where it exists; its pressure-level files
    top out near 50 hPa (~20-21 km), so GFS still covers the column above.
    When both sources are enabled the predictor samples HRRR
    below the ceiling and GFS above, with a linear blend across the seam."""

    path: str = "hrrr"                    # cache of downloaded HRRR GRIB
    enabled: bool = False                 # off until a downloaded cycle exists
    ceiling_m: float = 20_000.0           # hand over to GFS above this altitude
    blend_ramp_m: float = 1_500.0         # width of the HRRR→GFS blend zone
    # Half-width (degrees) of the subgrid loaded around the flight: HRRR files
    # are full-CONUS (1799x1059 @ 3 km - gigabytes as float arrays), so only a
    # window around the query is materialised. 3° ≈ 330 km, far beyond any drift.
    window_deg: float = 3.0
    download_cadence_hours: float = 1.0   # HRRR runs hourly
    download_in_process: bool = True
    # Hourly cycles mean short forecast horizons suffice for a live descent;
    # a few hours of headroom covers publication latency (~50 min) and gaps.
    download_fxx: list = field(default_factory=lambda: [0, 1, 2, 3])
    download_levels: str = r":(?:UGRD|VGRD|HGT|TMP):\d+(?:\.\d+)? mb:"
    publication_latency_hours: float = 1.0   # HRRR publishes ~50 min after the hour
    # As gfs.lookahead_hours. Each extra hour is one more windowed cube per
    # flight area in memory (and one more decode); download_fxx must reach it.
    lookahead_hours: float = 0.0
    # Live-download cache pruning (see GFSConfig). On by default, unlike GFS:
    # full-CONUS files are ~0.5 GB per hourly cycle, so an unpruned live cache
    # grows ~12 GB/day; pinned (backtest) downloads never prune. 0 disables.
    keep_hours: float = 24.0
    # Memory budget for decoded HRRR window cubes (~50-100 MB each). Unlike
    # GFS's shared global cubes these are per flight area, so the resident
    # set is also hard-capped at twice this, active flights or not.
    cube_cache_mb: float = 1024.0


@dataclass(slots=True)
class Config:
    """Engine configuration: every knob the predictor + accuracy harness need."""

    log_level: str = "INFO"
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    profile: ProfileConfig = field(default_factory=ProfileConfig)
    descent: DescentConfig = field(default_factory=DescentConfig)
    integrator: IntegratorConfig = field(default_factory=IntegratorConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    uncertainty: UncertaintyConfig = field(default_factory=UncertaintyConfig)
    predict: PredictConfig = field(default_factory=PredictConfig)
    dem: DEMConfig = field(default_factory=DEMConfig)
    gfs: GFSConfig = field(default_factory=GFSConfig)
    hrrr: HRRRConfig = field(default_factory=HRRRConfig)


def split_worker_budgets(cfg: Any, workers: int) -> Any:
    """A deep copy of ``cfg`` for process-pool workers, with the cache budgets
    divided by ``workers`` so the pool *as a whole* stays within the configured
    ``gfs.cube_cache_mb`` / ``dem.tile_cache_mb`` instead of multiplying them
    by its size - the per-process copies were exactly how a modest config OOMed
    a many-core host. Floors keep each worker able to hold at least one cube /
    one tile (never raised above the configured value). With the mmap stores
    on, workers share cubes/tiles physically and these budgets barely fill;
    this is the backstop for stores disabled or an unwritable cache dir."""
    import copy

    out = copy.deepcopy(cfg)
    n = max(1, workers)
    out.gfs.cube_cache_mb = min(cfg.gfs.cube_cache_mb,
                                max(256.0, cfg.gfs.cube_cache_mb / n))
    out.dem.tile_cache_mb = min(cfg.dem.tile_cache_mb,
                                max(64.0, cfg.dem.tile_cache_mb / n))
    out.hrrr.cube_cache_mb = min(cfg.hrrr.cube_cache_mb,
                                 max(128.0, cfg.hrrr.cube_cache_mb / n))
    return out


def _apply(obj: Any, data: dict) -> None:
    """Recursively overlay a dict onto a dataclass instance, in place."""
    for key, value in data.items():
        if not hasattr(obj, key):
            raise ValueError(f"unknown config key: {key!r}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _apply(current, value)
        else:
            setattr(obj, key, value)


def load_config(path: str | Path | None = None, *, cls: type = Config,
                env_prefix: str = "WINDFALL_") -> Any:
    """Load config from a TOML file (if given/present), then env overrides.

    Env override format: ``<PREFIX><SECTION>_<KEY>`` (e.g.
    ``WINDFALL_INTEGRATOR_DT_SECONDS=2``). Top-level keys use
    ``<PREFIX><KEY>``. The embedding app passes its own ``cls``/``env_prefix``.
    """
    cfg = cls()
    if path is not None:
        p = Path(path)
        if p.exists():
            with p.open("rb") as fh:
                _apply(cfg, tomllib.load(fh))
    apply_env(cfg, env_prefix)
    problems = validate_config(cfg)
    if problems:
        raise ValueError("invalid config: " + "; ".join(problems))
    return cfg


# (section, key) -> (lower bound, inclusive?) for knobs where a value at or
# past the bound is nonsense rather than a tuning choice: a zero step size
# spins an integrator through its whole iteration budget per member, a zero
# e-folding distance divides by zero, a negative cache budget or member count
# means nothing. Deliberately sparse - ranges that are merely *unusual* stay
# the operator's call.
_LOWER_BOUNDS: dict[tuple[str, str], tuple[float, bool]] = {
    ("integrator", "dt_seconds"): (0.0, False),
    ("integrator", "max_iterations"): (0.0, False),
    ("integrator", "max_sim_seconds"): (0.0, False),
    ("ensemble", "dt_seconds"): (0.0, False),
    ("ensemble", "n_members"): (0.0, True),
    ("ensemble", "n_members_preburst"): (0.0, True),
    ("profile", "bin_size_m"): (0.0, False),
    ("profile", "min_dt_seconds"): (0.0, True),
    ("profile", "gfs_blend_distance_km"): (0.0, False),
    ("profile", "gfs_blend_age_s"): (0.0, False),
    ("profile", "bias_distance_km"): (0.0, False),
    ("profile", "bias_age_s"): (0.0, False),
    ("descent", "density_exponent_sigma"): (0.0, True),
    ("descent", "exponent_slope_sigma"): (0.0, True),
    ("tracker", "vrate_window_seconds"): (0.0, False),
    ("tracker", "burst_consecutive"): (1.0, True),
    ("tracker", "glitch_horizontal_mps"): (0.0, False),
    ("tracker", "glitch_vertical_mps"): (0.0, False),
    ("descent", "b_min"): (0.0, False),
    ("gfs", "window_deg"): (0.0, False),
    ("gfs", "cube_cache_mb"): (0.0, True),
    ("gfs", "keep_hours"): (0.0, True),
    ("hrrr", "window_deg"): (0.0, False),
    ("hrrr", "cube_cache_mb"): (0.0, True),
    ("hrrr", "keep_hours"): (0.0, True),
    ("dem", "tile_cache_mb"): (0.0, True),
}


def validate_config(cfg: Any) -> list[str]:
    """Human-readable problems with ``cfg`` (empty = fine). Run by
    :func:`load_config`; an embedding app that edits a live config in place
    (a settings UI) can call it on a candidate copy before applying."""
    problems: list[str] = []

    def get(section: str, key: str):
        sec = getattr(cfg, section, None)
        return getattr(sec, key, None) if sec is not None else None

    for (section, key), (lo, inclusive) in _LOWER_BOUNDS.items():
        v = get(section, key)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            problems.append(f"{section}.{key} must be a number (got {v!r})")
            continue
        ok = v >= lo if inclusive else v > lo     # NaN fails both
        if not ok:
            problems.append(f"{section}.{key} must be {'>=' if inclusive else '>'} "
                            f"{lo:g} (got {v!r})")
    b_min, b_max = get("descent", "b_min"), get("descent", "b_max")
    if isinstance(b_min, (int, float)) and isinstance(b_max, (int, float)) \
            and not b_min <= b_max:
        problems.append(f"descent.b_min ({b_min}) must not exceed descent.b_max ({b_max})")
    cs = get("descent", "chute_scope")
    if cs not in ("site", "subtype", "type"):
        problems.append(f"descent.chute_scope must be 'site', 'subtype' or 'type' (got {cs!r})")
    pe = get("ensemble", "point_estimate")
    if pe is not None and pe not in ("track", "mean"):
        problems.append(f"ensemble.point_estimate must be 'track' or 'mean' (got {pe!r})")
    q = get("ensemble", "quantile")
    if isinstance(q, (int, float)) and not 0.0 < q < 1.0:
        problems.append(f"ensemble.quantile must be between 0 and 1 (got {q!r})")
    for section in ("gfs", "hrrr"):
        fxx = get(section, "download_fxx")
        if fxx is None:
            continue
        if not isinstance(fxx, (list, tuple)) or not all(
                isinstance(h, int) and not isinstance(h, bool) and h >= 0 for h in fxx):
            problems.append(f"{section}.download_fxx must be a list of forecast hours "
                            f"(non-negative integers), got {fxx!r}")
    return problems


def apply_env(cfg: Any, prefix: str) -> None:
    section_names = {f.name for f in fields(cfg) if is_dataclass(getattr(cfg, f.name))}
    for env_key, raw in os.environ.items():
        if not env_key.startswith(prefix):
            continue
        rest = env_key[len(prefix):].lower()
        if rest == "config":
            # <PREFIX>CONFIG is the conventional config-file *path* variable,
            # consumed by the CLI before loading - not a key override
            continue
        target = cfg
        attr = rest
        for section in section_names:
            if rest.startswith(section + "_"):
                target = getattr(cfg, section)
                attr = rest[len(section) + 1:]
                break
        if not hasattr(target, attr):
            # TOML loading raises on unknown keys; env overrides can't (the
            # environment may carry unrelated vars), but a typo'd knob silently
            # doing nothing is a tuning-session footgun - make it visible.
            log.warning("ignoring env override %s: no config key %r", env_key, rest)
            continue
        setattr(target, attr, _coerce_like(getattr(target, attr), raw))


def _coerce_like(current: Any, raw: str) -> Any:
    if isinstance(current, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(current, int) and not isinstance(current, bool):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, list):
        # "0,1,2", "[0, 1, 2]" or "0 1 2" - never the raw string, which every
        # consumer would iterate character by character
        items = raw.strip().strip("[]").replace(",", " ").split()
        return [_scalar(x) for x in items]
    return raw


def _scalar(token: str) -> Any:
    for conv in (int, float):
        try:
            return conv(token)
        except ValueError:
            pass
    return token.strip("\"'")
