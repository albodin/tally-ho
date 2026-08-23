"""Telemetry ingest.

Layers:

* :func:`raw_in_scope` + :class:`DropOldestQueue` - the MQTT-thread edge: a
  cheap geographic gate that sheds the global firehose before it costs a parse,
  and a bounded hand-off queue whose overflow keeps the *newest* frames.
* :class:`TelemetryProcessor` - pure pipeline (raw dict → parse → reorder/de-dup
  → callback). Fully testable offline by feeding it mocked frames.
* :class:`SondeHubStream` - thin live driver around ``pysondehub`` (lazy import).
  We drive the MQTT loop ourselves with exponential backoff + jitter and
  resubscribe on reconnect, being a polite client on a shared community broker.
"""

from __future__ import annotations

import logging
import queue
import random
import time
from typing import Callable

from .config import IngestConfig
from .dedup import ReorderBuffer
from .models import Frame
from windfall.geo import BBox, normalize_lon
from windfall.telemetry import try_parse_frame

log = logging.getLogger(__name__)

FramesCallback = Callable[[list[Frame]], None]


def raw_in_scope(msg: object, box: BBox | None,
                 tracked_serials: frozenset[str]) -> bool:
    """MQTT-thread gate: decide from the RAW dict whether a frame can matter,
    before it costs a queue slot and a full parse. The firehose is global;
    ~98% of it drops here for the price of a float() + bbox check (~40x
    cheaper than the parse it avoids).

    Tracked serials always pass - a flight already ours may drift out of the
    capture box, and LANDED husks still need late ground pings for
    landing refinement and serial-reuse detection. Otherwise the raw lat/lon
    must land inside the box. Unparseable coordinates pass: the real parser is
    the authority on malformed frames, this gate only skims off the clearly
    out-of-scope. No box (no active subscribers) admits only tracked serials,
    mirroring :func:`tallyho.geofence.in_capture_roi`."""
    if not isinstance(msg, dict):
        return False
    serial = msg.get("serial")
    if isinstance(serial, str) and serial.strip() in tracked_serials:
        return True
    if box is None:
        return False
    try:
        lat = float(msg["lat"])   # type: ignore[arg-type]
        lon = float(msg["lon"])   # type: ignore[arg-type]
    except (KeyError, TypeError, ValueError):
        return True
    return box.contains(lat, normalize_lon(lon))


class DropOldestQueue:
    """Bounded MQTT→consumer hand-off queue that evicts the OLDEST entry when
    full, so overload degrades to gaps in *history* - which the silence-recovery
    backfill re-fetches from SondeHub - instead of a stale *present*: a plain
    ``put_nowait`` drop discards the freshest positions while the consumer
    chews minutes-old ones, which is exactly backwards for the live map.

    Single producer (the MQTT callback thread) + single consumer. Drops are
    counted and logged at most once per ``warn_every_seconds``."""

    def __init__(self, maxsize: int, warn_every_seconds: float = 10.0,
                 clock=time.monotonic):
        self._q: queue.Queue = queue.Queue(maxsize=maxsize)
        self._warn_every = warn_every_seconds
        self._clock = clock
        self._last_warn: float | None = None
        self._window_drops = 0
        self.dropped_total = 0

    def put(self, msg: dict) -> None:
        """Enqueue, displacing the oldest entry if full (producer thread)."""
        while True:
            try:
                self._q.put_nowait(msg)
                return
            except queue.Full:
                pass
            try:
                self._q.get_nowait()
            except queue.Empty:      # consumer drained it meanwhile; just retry
                continue
            self._note_drop()

    def _note_drop(self) -> None:
        self.dropped_total += 1
        self._window_drops += 1
        now = self._clock()
        if self._last_warn is not None and now - self._last_warn < self._warn_every:
            return
        log.warning("ingest queue full; displaced %d oldest frame(s) in the "
                    "last %.0fs - consumer falling behind (newest frames kept)",
                    self._window_drops, self._warn_every)
        self._window_drops = 0
        self._last_warn = now

    def get(self, timeout: float | None = None) -> dict:
        return self._q.get(timeout=timeout)

    def get_nowait(self) -> dict:
        return self._q.get_nowait()

    def qsize(self) -> int:
        return self._q.qsize()


def backoff_delay(
    attempt: int,
    base: float,
    maximum: float,
    jitter: float,
    rng: random.Random | None = None,
) -> float:
    """Exponential backoff with +/- ``jitter`` fraction.

    ``attempt`` is 0-based. Deterministic when an ``rng`` is supplied (tests)."""
    rng = rng or random
    raw = min(maximum, base * (2.0 ** max(0, attempt)))
    if jitter > 0:
        factor = 1.0 + rng.uniform(-jitter, jitter)
        raw *= factor
    return max(0.0, raw)


class TelemetryProcessor:
    """Parse + de-dup + reorder. Feeds ordered frames to ``on_frames``."""

    def __init__(self, cfg: IngestConfig, on_frames: FramesCallback):
        self.cfg = cfg
        self.on_frames = on_frames
        self.buffer = ReorderBuffer(
            hold_seconds=cfg.reorder_hold_seconds,
            dedup_ttl_seconds=cfg.dedup_ttl_seconds,
        )
        self.parsed = 0
        self.rejected = 0

    def handle_raw(self, msg: dict) -> None:
        """Handle one raw telemetry dict from the stream."""
        frame = try_parse_frame(msg)
        if frame is None:
            self.rejected += 1
            return
        self.parsed += 1
        released = self.buffer.push(frame)
        if released:
            self.on_frames(released)

    def flush(self) -> None:
        released = self.buffer.flush()
        if released:
            self.on_frames(released)

    def evict_idle(self, idle_seconds: float) -> None:
        """Flush + forget serials whose frames stopped arriving (see
        :meth:`ReorderBuffer.evict_idle`); their held tail frames are processed,
        not lost. Call periodically to keep long runs memory-bounded."""
        released = self.buffer.evict_idle(idle_seconds)
        if released:
            self.on_frames(released)


class SondeHubStream:
    """Live MQTT driver around pysondehub with self-managed reconnect.

    Connection management only: each raw message is handed to ``on_raw`` (which
    the app enqueues), so all parsing/tracking runs on a single consumer
    thread (predictions compute on the app's PredictWorker thread)."""

    def __init__(self, on_raw: Callable[[dict], None], cfg: IngestConfig):
        self.on_raw = on_raw
        self.cfg = cfg
        self._stop = False

    def run_forever(self) -> None:  # pragma: no cover - needs network/broker
        """Connect and pump frames until :meth:`stop`. Reconnects with backoff."""
        try:
            import sondehub  # lazy: only needed for live ingest
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "pysondehub not installed; `pip install '.[ingest]'` for live ingest"
            ) from exc

        attempt = 0
        while not self._stop:
            stream = None
            try:
                stream = sondehub.Stream(
                    on_message=self._on_message,
                    auto_start_loop=False,
                )
                stream.loop_start()
                log.info("connected to SondeHub MQTT")
                attempt = 0  # reset backoff on a clean connect
                while not self._stop:
                    time.sleep(1.0)
            except Exception:  # noqa: BLE001 - we genuinely want to retry anything
                log.exception("SondeHub stream error; will reconnect")
            finally:
                if stream is not None:
                    try:
                        stream.loop_stop()
                        stream.disconnect()
                    except Exception:  # pragma: no cover
                        pass
            if self._stop:
                break
            delay = backoff_delay(
                attempt,
                self.cfg.reconnect_base_seconds,
                self.cfg.reconnect_max_seconds,
                self.cfg.reconnect_jitter,
            )
            log.warning("reconnecting to SondeHub in %.1fs", delay)
            time.sleep(delay)
            attempt += 1

    def _on_message(self, msg: dict) -> None:  # pragma: no cover - callback thread
        self.on_raw(msg)

    def stop(self) -> None:
        self._stop = True
