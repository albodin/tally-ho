"""Decode-once, share-everywhere array store.

Decoded weather cubes and DEM tiles are the app's big memory consumers, and
they are *derived* data: re-creatable from the GRIB/GeoTIFF on disk, identical
for every consumer. Holding them as anonymous process memory has two costs
that grow with the deployment: every worker process re-decodes and re-holds
its own copy (a 4-process outlook pool means the same global cube resident
four times), and the copies count fully against RAM until each cache evicts.

This module stores those decoded arrays *once*, as raw ``.npy`` files in a
sidecar directory next to the source file, and serves them back memory-mapped
read-only. That flips both costs:

* every process that maps the same sidecar shares the same physical pages -
  the data is resident once, machine-wide, no matter how many workers touch it;
* mapped file pages are page cache, reclaimed by the kernel under memory
  pressure, so a big resident set degrades to re-faults instead of an OOM kill.

Writes are atomic (write to a temp dir, rename into place) and serialized by
an advisory ``flock`` on a sidecar lock file, so when several processes miss
on the same source at once exactly one pays the decode and the rest *queue*
on the lock, then map the winner's result. ``meta.json`` records a stamp of
the source file (size + mtime); a stamp mismatch on load means the source was
re-downloaded and the sidecar is stale, so the caller re-decodes.

:data:`DECODE_GATE` bounds concurrent heavyweight decodes per process - a
GRIB decode materialises hundreds of MB of temporaries, and a burst of cache
misses (fresh cycle, many flights) would otherwise spike them all at once.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import threading
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

_VERSION = 1
_META = "meta.json"

# At most this many GRIB/raster decodes at once in this process. Two keeps a
# bracketing pair loading in parallel while capping the transient footprint.
DECODE_GATE = threading.BoundedSemaphore(2)


def src_stamp(path: str | Path) -> dict:
    """Identity stamp of a source file for staleness checks. Empty when the
    file is unreadable - the sidecar then never validates against it."""
    try:
        st = os.stat(path)
    except OSError:
        return {}
    return {"src_size": st.st_size, "src_mtime_ns": st.st_mtime_ns}


@contextlib.contextmanager
def locked(lock_path: str | Path):
    """Advisory exclusive lock scoped to ``with`` - the cross-process twin of
    the in-process load-dedup event. Blocking: losers wait for the winner's
    decode, then find the sidecar written. Degrades to a no-op where flock is
    unavailable (non-POSIX, or an unwritable directory) - the store still
    works, at worst two processes decode the same file once."""
    try:
        import fcntl
    except ImportError:
        yield
        return
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    except OSError:
        yield
        return
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError as exc:
            # e.g. ENOLCK on an NFS mount without a lock daemon: proceed
            # unlocked rather than fail the decode the lock only dedups
            _warn_no_lock(lock_path, exc)
        yield
    finally:
        os.close(fd)   # closing releases the flock


_lock_warned = False


def _warn_no_lock(lock_path, exc: OSError) -> None:
    global _lock_warned
    if not _lock_warned:
        _lock_warned = True
        log.warning("flock unavailable on %s (%s); array-store writes proceed "
                    "unlocked - concurrent processes may decode the same file",
                    lock_path, exc)


def _fsync_path(path: Path) -> None:
    """Flush a file's (or directory's) data to disk. Without it, a crash right
    after the rename can leave a sidecar whose ``.npy`` pages never hit disk
    (zero-filled on XFS/ext4 delayed allocation) - which then maps as
    all-zero winds or terrain with no error at all."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_dir(dir_path: str | Path, arrays: dict[str, np.ndarray],
             meta: dict) -> bool:
    """Write ``arrays`` (one ``<name>.npy`` each) plus ``meta`` atomically
    into ``dir_path``. False when the location isn't writable (read-only
    mount) - callers keep their in-RAM copy and lose only the sharing."""
    dir_path = Path(dir_path)
    tmp = dir_path.with_name(f"{dir_path.name}.tmp{os.getpid()}")
    try:
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        for name, arr in arrays.items():
            np.save(tmp / f"{name}.npy", np.ascontiguousarray(arr))
            _fsync_path(tmp / f"{name}.npy")
        (tmp / _META).write_text(json.dumps({"version": _VERSION, **meta}))
        _fsync_path(tmp / _META)
        _fsync_path(tmp)
        shutil.rmtree(dir_path, ignore_errors=True)   # stale predecessor
        os.replace(tmp, dir_path)
        return True
    except OSError:
        log.warning("could not write array store %s; keeping data in RAM only",
                    dir_path, exc_info=True)
        shutil.rmtree(tmp, ignore_errors=True)
        return False


def load_dir(dir_path: str | Path,
             expect: dict | None = None) -> tuple[dict, dict[str, np.ndarray]] | None:
    """``(meta, arrays)`` from a sidecar, arrays memory-mapped read-only.
    None when absent, unreadable, the wrong version, or any ``expect`` entry
    disagrees with the stored meta (source re-downloaded, format change)."""
    dir_path = Path(dir_path)
    try:
        meta = json.loads((dir_path / _META).read_text())
    except (OSError, ValueError):
        return None
    if meta.get("version") != _VERSION:
        return None
    if expect and any(meta.get(k) != v for k, v in expect.items()):
        return None
    arrays: dict[str, np.ndarray] = {}
    try:
        for p in dir_path.glob("*.npy"):
            arrays[p.stem] = np.load(p, mmap_mode="r")
    except (OSError, ValueError):
        return None
    return meta, arrays
