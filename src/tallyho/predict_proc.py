"""Process-pool side of the prediction offload.

``PredictWorker`` can run its compute in worker *processes* instead of threads
(``predict.pool = "processes"``): each worker is its own interpreter with its
own GIL, so N predictions genuinely occupy N cores - including the pure-Python
integration steps, which threads can only interleave. This module is what runs
inside those processes: :func:`init_worker` builds a full ``Predictor`` from
the pickled Config (its own DEM ground model, GFS/HRRR wind source, and
climatology on its own SQLite connection - all reading the same on-disk data
as the parent), and :func:`predict_in_worker` is the pool's call target.

What crosses the boundary: the flight snapshot out (``profile.gfs_fill`` is
stripped first - closures don't pickle, and the predictor wires its own filler
per prediction), the ``Prediction`` back. Everything else - coalescing,
per-flight ordering, drain/apply - stays in the parent.

Why threads remain the default:

* settings edits hot-applied to the parent's Config don't reach the frozen
  copy the processes were built from (thread mode reads the live object);
* DEM tiles downloaded mid-run aren't seen until the pool restarts;
* spawn + imports cost a second or two per worker.

Memory is no longer the deciding trade-off: with the mmap stores on
(``gfs.cube_store`` / ``dem.tile_store``) every process maps the same decoded
cubes and tiles - one physical copy machine-wide - and the pickled config has
its cache budgets pre-divided by the pool size
(:func:`windfall.config.split_worker_budgets`) as the backstop for anything
that still lands in per-process RAM.
"""

from __future__ import annotations

import atexit
import logging
import os
import sys

log = logging.getLogger(__name__)

_PREDICTOR = None


def init_worker(cfg) -> None:
    """Build this worker process's predictor (ProcessPoolExecutor initializer).
    Runs once per process, on spawn."""
    global _PREDICTOR
    from windfall.climatology import Climatology
    from windfall.dem import ReloadableGround
    from windfall.hrrr import make_wind_source
    from windfall.predictor import Predictor

    from .predict_worker import _WORKER_NICE
    from .store import Store

    if sys.platform == "linux":
        try:
            # a whole single-purpose process this time, not a thread
            os.setpriority(os.PRIO_PROCESS, 0, _WORKER_NICE)
        except OSError:
            pass
    ground = ReloadableGround(cfg.dem)
    _PREDICTOR = Predictor(
        cfg,
        ground_fn=ground,
        gfs_source=make_wind_source(cfg),
        climatology=Climatology(Store.open_readonly(cfg.db_path)),
    )
    # Give the DEM's rasterio handles back before the interpreter tears itself
    # down; finalization order otherwise raises where nothing can print it and
    # the worker signs off with bare "Error in sys.excepthook" pairs.
    atexit.register(_close_worker, ground)


def _close_worker(ground) -> None:
    try:
        ground.close()
    except Exception:  # noqa: BLE001 - we are on the way out either way
        pass


def predict_in_worker(snap, now):
    return _PREDICTOR.predict_for_flight(snap, now=now)
