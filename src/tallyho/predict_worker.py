"""Prediction offload: run the predictor off the consumer thread.

Predictions are the consumer loop's only heavyweight work - a large event
(dozens of flights descending at once) runs integrations and Monte Carlo
ensembles near-continuously, and inline they starve frame processing until
the raw queue overflows and telemetry is dropped. Structured like
:mod:`tallyho.backfill` and :mod:`tallyho.outlook`: the computation moves to
worker threads while every store write and alert decision stays on the
consumer thread.

* ``request()`` (consumer thread) snapshots the flight - ``Flight.snapshot``,
  because the tracker keeps mutating the live object per frame - and queues it.
  Requests coalesce per (serial, launch_day, kind): a newer snapshot replaces
  an unstarted older one, so workers that can't keep up degrade prediction
  *cadence* for each flight, never ingest throughput. Descent requests are
  served before pre-burst ones - they gate alerts; the sweep is informational.
* The worker threads compute and park results.
* ``drain()`` (consumer thread) hands results to ``App.apply_predictions``,
  which re-checks the live flight before saving or alerting.

``start(workers)`` spawns a *pool*: one busy worker no longer serializes every
other flight's prediction behind it - any idle thread takes the next request,
and the numpy-heavy ensemble/GFS work releases the GIL enough for the pool to
spread across cores. With ``proc_cfg`` (``predict.pool = "processes"``) the
same threads instead proxy each request to a spawn-based ProcessPoolExecutor -
separate interpreters, no shared GIL, fully parallel even through the
pure-Python integration steps; see :mod:`tallyho.predict_proc` for what runs
in the workers and the trade-offs. Two guards keep the pool as safe as the
single thread was:

* Per-flight serialization: a (serial, launch_day) being computed is skipped
  by ``_pop`` until its worker finishes, so one flight's predictions can never
  run concurrently or complete out of order (a stale snapshot's result landing
  after a fresher one), and the predictor's per-flight ensemble cache is only
  ever hit by one thread per flight at a time.
* The predictor state shared *across* flights is thread-safe: the ensemble
  offset cache and the GFS/HRRR cube caches are internally locked, and the DEM
  ground models already were (see :mod:`windfall.dem`).

On Linux each worker also renices itself (+``_WORKER_NICE``, best-effort;
nice is per-thread there), so when prediction load saturates every core the
scheduler still favors the ingest/web/SSE threads - heavy events degrade
prediction cadence, not the rest of the app.

Until ``start()`` is called (tests, replay, embedders) ``request()`` computes
synchronously into the results list, preserving the deterministic
single-threaded pipeline - same results, same call sites.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time

from .predict_proc import predict_in_worker

log = logging.getLogger(__name__)

# Worker-thread niceness (Linux only, where nice is a per-thread attribute):
# prediction compute is the one workload that can peg every core, and it is
# always deferrable - let the OS run ingest/web first when they're runnable.
_WORKER_NICE = 10

_MAX_WORKERS = 16

# minimum spacing between process-pool rebuilds (see _replace_broken)
_POOL_REBUILD_MIN_S = 5.0


def _auto_workers() -> int:
    """Half the cores, capped at 4: enough to keep a busy event's descents
    fresh, while leaving headroom for the GIL-holding consumer/web threads."""
    return min(4, max(1, (os.cpu_count() or 2) // 2))


def renice_worker(nice: int = _WORKER_NICE) -> None:
    """Lower the calling *thread's* scheduling priority (Linux only, where
    nice is per-thread; no-op elsewhere). Deferrable compute threads - the
    prediction pool, the outlook's ensemble runs - call this so the scheduler
    favors ingest/web/SSE when every core is busy."""
    if sys.platform == "linux":
        try:
            # who=0 is the calling thread on Linux - never lower the whole
            # process's priority from here.
            os.setpriority(os.PRIO_PROCESS, 0, nice)
        except OSError:
            pass


class PredictWorker:
    """Coalescing request queue + worker thread pool around a ``predict_fn``
    (``(flight_snapshot, now) -> Prediction | None``)."""

    def __init__(self, predict_fn):
        self.predict_fn = predict_fn
        # (serial, launch_day, kind) -> (kind, flight snapshot, now)
        self._pending: dict[tuple, tuple] = {}
        # (serial, launch_day) currently computing on some worker - _pop defers
        # these keys so a flight's requests are serialized in request order
        self._active: set[tuple] = set()
        self._pending_lock = threading.Lock()
        # (serial, launch_day, kind, Prediction), completion order
        self._results: list[tuple] = []
        self._results_lock = threading.Lock()
        self._kick = threading.Event()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._executor = None            # ProcessPoolExecutor in process mode
        self._pool_args: tuple | None = None
        self._pool_lock = threading.Lock()
        self._pool_rebuilt_at = float("-inf")
        self.pool_rebuilds = 0
        self._running = False

    # ---- consumer-thread API ------------------------------------------------
    def request(self, flight, kind: str, now=None) -> None:
        """Queue a prediction for ``flight`` (``kind`` is ``"descent"`` or
        ``"preburst"``). Synchronous when the workers aren't running."""
        snap = flight.snapshot()
        if not self._running:
            # Inline mode: no try/except - tests and replay want failures loud.
            pred = self.predict_fn(snap, now)
            if pred is not None:
                with self._results_lock:
                    self._results.append((snap.serial, snap.launch_day, kind, pred))
            return
        with self._pending_lock:
            if kind == "descent":
                # burst while a pre-burst request waited: that snapshot is stale
                self._pending.pop((flight.serial, flight.launch_day, "preburst"), None)
            self._pending[(flight.serial, flight.launch_day, kind)] = (kind, snap, now)
        self._kick.set()

    def drain(self) -> list[tuple]:
        """Completed predictions since the last drain, completion order."""
        with self._results_lock:
            out, self._results = self._results, []
        return out

    # ---- worker threads -----------------------------------------------------
    def start(self, workers: int = 1, proc_cfg=None) -> bool:
        """Start ``workers`` threads (0 = auto). With ``proc_cfg`` (a Config)
        the threads proxy compute to as many worker *processes* instead -
        true parallelism across cores, at spawn/memory cost."""
        if any(t.is_alive() for t in self._threads):
            return False
        n = workers if workers > 0 else _auto_workers()
        n = max(1, min(_MAX_WORKERS, n))
        self._stop.clear()
        if proc_cfg is not None:
            self._pool_args = (n, proc_cfg)
            self._executor = self._new_executor()
        self._running = True
        self._threads = [
            threading.Thread(target=self._loop, name=f"predict-{i}", daemon=True)
            for i in range(n)
        ]
        for t in self._threads:
            t.start()
        log.info("started %d prediction worker %s", n,
                 "process(es)" if self._executor is not None else "thread(s)")
        return True

    def _new_executor(self):
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        from windfall.config import split_worker_budgets

        from . import predict_proc

        n, proc_cfg = self._pool_args
        # spawn, never fork: this process is full of threads by now
        return ProcessPoolExecutor(
            max_workers=n,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=predict_proc.init_worker,
            # workers split the cache budgets so the pool as a whole stays
            # within the configured MBs instead of multiplying them by n
            initargs=(split_worker_budgets(proc_cfg, n),),
        )

    def _replace_broken(self, broken) -> None:
        """A pool whose worker died (OOM kill, segfault) is broken for good -
        every later submit raises - so swap in a fresh one. Dispatcher threads
        race here; only the first to see a given broken pool replaces it, and
        not more often than every _POOL_REBUILD_MIN_S (a pool that dies on
        start, e.g. a failing initializer, must not spin)."""
        with self._pool_lock:
            if self._stop.is_set() or self._executor is not broken:
                return
            wait = self._pool_rebuilt_at + _POOL_REBUILD_MIN_S - time.monotonic()
            if wait > 0 and self._stop.wait(wait):
                return
            log.warning("prediction process pool broke (a worker died); "
                        "starting a new one")
            broken.shutdown(wait=False, cancel_futures=True)
            self._executor = self._new_executor()
            self._pool_rebuilt_at = time.monotonic()
            self.pool_rebuilds += 1

    def stop(self) -> None:
        self._running = False
        self._stop.set()
        self._kick.set()
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    def _loop(self) -> None:
        renice_worker()
        while not self._stop.is_set():
            if not self._kick.wait(timeout=1.0):
                continue
            self._kick.clear()
            self.run_pending()

    def run_pending(self) -> int:
        """Compute queued requests on the calling thread until none are
        eligible (queue empty, or every remaining flight busy on another
        worker) - each worker loop's body, callable directly from tests.
        Returns the number of requests processed."""
        n = 0
        while not self._stop.is_set():
            item = self._pop()
            if item is None:
                break
            key, (kind, snap, now) = item
            n += 1
            try:
                try:
                    pred = self._compute(snap, now)
                except Exception:  # noqa: BLE001 - one bad flight must not kill the worker
                    log.exception("prediction for %s failed", snap.serial)
                    pred = None
                # append BEFORE _done releases the flight: once released,
                # another worker may compute this flight's next (fresher)
                # request, and its result must land in the list after ours
                if pred is not None:
                    with self._results_lock:
                        self._results.append((snap.serial, snap.launch_day, kind, pred))
            finally:
                self._done(key)
        return n

    def _compute(self, snap, now):
        """Run one prediction: on this thread, or - in process mode - in a
        pool worker while this thread waits on the future (the thread is just
        the dispatcher; the GIL-free compute happens in the subprocess)."""
        if self._executor is None:
            return self.predict_fn(snap, now)
        from concurrent.futures.process import BrokenProcessPool

        # closures don't pickle; the worker's predictor wires its own filler
        snap.profile.gfs_fill = None
        executor = self._executor
        try:
            return executor.submit(predict_in_worker, snap, now).result()
        except BaseException as e:  # noqa: BLE001
            # CancelledError (BaseException since 3.8) during stop() must not
            # kill the dispatcher thread with an unhandled-exception traceback
            if self._stop.is_set():
                return None
            if isinstance(e, BrokenProcessPool):
                self._replace_broken(executor)
            raise RuntimeError("process-pool prediction failed") from e

    def _pop(self) -> tuple | None:
        """Claim the next eligible request: descent-first, skipping flights
        another worker is computing. Returns ``(key, request)`` or None."""
        with self._pending_lock:
            key = next((k for k in self._pending
                        if k[2] == "descent" and (k[0], k[1]) not in self._active),
                       None)
            if key is None:
                key = next((k for k in self._pending
                            if (k[0], k[1]) not in self._active), None)
            if key is None:
                return None
            self._active.add((key[0], key[1]))
            return key, self._pending.pop(key)

    def _done(self, key: tuple) -> None:
        """Release a claimed flight; re-kick if requests were deferred behind
        it (a request for the same flight queued while it computed)."""
        with self._pending_lock:
            self._active.discard((key[0], key[1]))
            deferred = bool(self._pending)
        if deferred:
            self._kick.set()
