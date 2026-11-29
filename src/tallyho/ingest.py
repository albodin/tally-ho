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

import json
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
        return box.contains(lat, normalize_lon(lon))
    except Exception:   # noqa: BLE001 - runs on the MQTT thread: never raise
        # e.g. OverflowError from a 400-digit JSON integer - an exception here
        # would kill paho's network loop. Let the real parser reject it.
        return True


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


class ErrorThrottle:
    """Rate-limited exception logging for per-message error paths: one
    traceback per ``every_seconds``, the rest counted and summarised, so a
    sonde that trips the same bug on every frame can't flood the log."""

    def __init__(self, logger: logging.Logger, what: str,
                 every_seconds: float = 30.0, clock=time.monotonic):
        self._log = logger
        self._what = what
        self._every = every_seconds
        self._clock = clock
        self._last: float | None = None
        self._suppressed = 0
        self.total = 0

    def report(self, detail: str) -> None:
        """Call from inside an ``except`` block."""
        self.total += 1
        now = self._clock()
        if self._last is not None and now - self._last < self._every:
            self._suppressed += 1
            return
        extra = (f" ({self._suppressed} more since last report)"
                 if self._suppressed else "")
        self._log.exception("%s failed for %s%s", self._what, detail, extra)
        self._last = now
        self._suppressed = 0


class TelemetryProcessor:
    """Parse + de-dup + reorder. Feeds ordered frames to ``on_frames``.

    Hostile-input boundary: :meth:`handle_raw` never raises - a message that
    trips anything (parser, reorder buffer, downstream callback) is counted as
    rejected and logged at a bounded rate, so one bad frame can't take the
    consumer loop down."""

    def __init__(self, cfg: IngestConfig, on_frames: FramesCallback,
                 clock: Callable[[], float] = time.time):
        self.cfg = cfg
        self.on_frames = on_frames
        self.buffer = ReorderBuffer(
            hold_seconds=cfg.reorder_hold_seconds,
            dedup_ttl_seconds=cfg.dedup_ttl_seconds,
        )
        self._clock = clock
        self.parsed = 0
        self.rejected = 0
        self.future_rejected = 0
        self._errors = ErrorThrottle(log, "telemetry handling")

    def handle_raw(self, msg: dict) -> None:
        """Handle one raw telemetry dict from the stream."""
        try:
            frame = try_parse_frame(msg)
            if frame is None:
                self.rejected += 1
                return
            # A frame stamped well into the future (a bad uploader clock, or a
            # hostile one) would pin the reorder watermark - every later real
            # frame then looks out-of-order - and leave a flight whose
            # last_seen never ages into a timeout. Sonde clocks run a few
            # seconds ahead, nowhere near this.
            if frame.t > self._clock() + self.cfg.max_future_seconds:
                self.rejected += 1
                self.future_rejected += 1
                return
            self.parsed += 1
            released = self.buffer.push(frame)
            if released:
                self.on_frames(released)
        except Exception:  # noqa: BLE001 - hostile input must not kill the loop
            self.rejected += 1
            serial = msg.get("serial") if isinstance(msg, dict) else None
            self._errors.report(f"serial {str(serial)[:48]!r}")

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

    def __init__(self, on_raw: Callable[[dict], None], cfg: IngestConfig,
                 clock: Callable[[], float] = time.monotonic):
        self.on_raw = on_raw
        self.cfg = cfg
        self._stop = False
        self._clock = clock
        self.last_message_at: float | None = None
        self._errors = ErrorThrottle(log, "SondeHub message")

    def stalled(self) -> bool:
        """True when a connected stream has delivered nothing for
        ``stall_reconnect_seconds``. The global firehose is never that quiet,
        so silence means a wedged connection (or a dead paho loop thread) -
        pysondehub's own reconnect path can't be relied on to notice."""
        limit = self.cfg.stall_reconnect_seconds
        if limit <= 0 or self.last_message_at is None:
            return False
        return self._clock() - self.last_message_at > limit

    def run_forever(self) -> None:  # pragma: no cover - needs network/broker
        """Connect and pump frames until :meth:`stop`. Reconnects with backoff."""
        try:
            _Stream = _stream_class()
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "pysondehub not installed; `pip install '.[ingest]'` for live ingest"
            ) from exc

        attempt = 0
        while not self._stop:
            stream = None
            try:
                # asJson=True hands us the raw payload so a non-JSON message
                # fails inside our guarded callback, not in pysondehub's
                # json.loads on paho's thread.
                stream = _Stream(on_message=self._on_message,
                                 auto_start_loop=False, asJson=True)
                # belt and braces: paho logs (instead of re-raising and
                # killing its loop thread) anything a callback still raises
                stream.mqttc.suppress_exceptions = True
                stream.loop_start()
                log.info("connected to SondeHub MQTT")
                attempt = 0  # reset backoff on a clean connect
                self.last_message_at = self._clock()
                while not self._stop:
                    time.sleep(1.0)
                    if self.stalled():
                        log.warning("no SondeHub messages for %.0fs; reconnecting",
                                    self._clock() - self.last_message_at)
                        break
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

    def _on_message(self, payload) -> None:
        """paho callback thread: must never raise (see run_forever)."""
        self.last_message_at = self._clock()
        try:
            msg = json.loads(payload) if isinstance(payload, (bytes, str)) else payload
            self.on_raw(msg)
        except Exception:  # noqa: BLE001
            self._errors.report("payload")

    def stop(self) -> None:
        self._stop = True


def _stream_class():
    """``sondehub.Stream`` with two fixes (imported lazily - only live ingest
    needs it)."""
    import http.client
    import ssl
    from urllib.parse import urlparse

    import sondehub

    class _Stream(sondehub.Stream):
        _tls_ready = False

        # pysondehub fetches the websocket URL with no timeout - from the
        # constructor AND from paho's disconnect callback - so a hung API
        # call could wedge reconnects forever.
        def get_url(self):
            conn = http.client.HTTPSConnection("api.v2.sondehub.org", timeout=30)
            try:
                conn.request("GET", "/sondes/websocket")
                return conn.getresponse().read().decode("utf-8")
            finally:
                conn.close()

        # pysondehub's own ws_connect, except for TLS: it calls paho 1.x's
        # tls_set(), which reads ssl.PROTOCOL_TLSv1_2 - removed in Python
        # 3.15. A default context is what tls_set() ends up with anyway
        # (CA-verified, hostname-checked).
        def ws_connect(self):
            parts = urlparse(self.get_url())
            self.mqttc.on_message = self._on_message
            self.mqttc.on_connect = self._on_connect
            self.mqttc.on_disconnect = self._on_disconnect
            self.mqttc.ws_set_options(path=f"{parts.path}?{parts.query}",
                                      headers={"Host": parts.netloc})
            if not self._tls_ready:
                self.mqttc.tls_set_context(ssl.create_default_context())
                self._tls_ready = True
            try:
                self.mqttc.connect(parts.netloc, 443, 60)
            except OSError:
                pass   # as upstream: paho's loop thread retries
            if self.auto_start_loop:
                self.mqttc.loop_start()

    return _Stream
