"""Process-pool side of the outlook's launch simulations.

``outlook.pool = "processes"`` runs each hypothetical launch in a worker
*process* instead of a worker thread. The outlook is the app's one genuinely
CPU-bound batch - a horizon-wide sweep is hundreds of independent ensembles,
each thousands of numpy steps on 60-element arrays, which is exactly the shape
threads cannot spread: the arrays are too small for numpy to release the GIL
for any useful stretch, so a 12-thread pool measured ~1.2 cores of a 32-core
box. Separate interpreters have no such ceiling.

This module is what runs inside those processes. :func:`init_worker` builds the
per-process collaborators from the pickled Config - its own GFS source, DEM
ground model and climatology on its own SQLite connection, all reading the same
files as the parent - and :func:`predict_in_worker` is the pool's call target.
:func:`tallyho.outlook.predict_site_launch` does the actual work in both modes,
so a launch predicted here matches one predicted in-thread exactly.

What crosses the boundary is small: a ``LaunchSite`` and two datetimes out, a
``LaunchPrediction`` back. Everything else - the site registry, subscriber
probabilities, row building, progress, the store write - stays in the parent.

Trade-offs, the same shape as :mod:`tallyho.predict_proc`:

* with the mmap stores on (``gfs.cube_store`` / ``dem.tile_store``) every
  process maps the same decoded cubes and tiles - one physical copy
  machine-wide, and exactly one process decodes any given file while the rest
  queue on its lock. The parent still hands out chronologically contiguous
  chunks so a chunk's forecast files stay few, and the pickled config's cache
  budgets are pre-divided by the pool size
  (:func:`windfall.config.split_worker_budgets`) as the backstop for anything
  that still lands in per-process RAM;
* the config is frozen at pool construction (a pool is built per refresh, so a
  settings edit lands on the next one);
* spawn + imports cost a second or two per process, which only matters for a
  handful of launches - hence the thread path stays the default for small
  sweeps.
"""

from __future__ import annotations

import atexit
import logging
import os
import sys

log = logging.getLogger(__name__)

_CFG = None
_SOURCE = None
_GROUND = None
_CLIMATOLOGY = None


def init_worker(cfg) -> None:
    """Build this worker process's source, ground model and climatology
    (ProcessPoolExecutor initializer). Runs once per process, on spawn."""
    global _CFG, _SOURCE, _GROUND, _CLIMATOLOGY
    from windfall.climatology import Climatology
    from windfall.dem import ReloadableGround
    from windfall.gfs import HerbieGFSSource

    from .predict_worker import _WORKER_NICE
    from .store import Store

    if sys.platform == "linux":
        try:
            # a whole single-purpose process this time, not a thread
            os.setpriority(os.PRIO_PROCESS, 0, _WORKER_NICE)
        except OSError:
            pass
    _CFG = cfg
    _SOURCE = HerbieGFSSource(cfg, path=cfg.outlook.gfs_path or cfg.gfs.path,
                              product=cfg.outlook.gfs_product)
    _GROUND = ReloadableGround(cfg.dem)
    _CLIMATOLOGY = Climatology(Store.open_readonly(cfg.db_path))
    # Hand the DEM's rasterio handles back before the interpreter tears itself
    # down: left to finalization they raise where nothing can print the error,
    # and each worker signs off with bare "Error in sys.excepthook" pairs.
    atexit.register(_close_worker)


def _close_worker() -> None:
    if _GROUND is not None:
        try:
            _GROUND.close()
        except Exception:  # noqa: BLE001 - we are on the way out either way
            pass


def predict_in_worker(job):
    """Simulate one ``(site, launch, cycle)`` job. Returns the
    ``LaunchPrediction`` or None - never raises for one bad launch, which would
    take the whole sweep down with it."""
    from .outlook import predict_site_launch

    site, launch, cycle = job
    try:
        return predict_site_launch(_CFG, _SOURCE, _GROUND, _CLIMATOLOGY,
                                   site, launch, cycle)
    except Exception:  # noqa: BLE001 - one launch failing is not the sweep failing
        log.exception("outlook: launch %s at %s failed", site.site_id, launch)
        return None
