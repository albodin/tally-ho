"""Web-UI authentication: scrypt password hashing + server-side sessions.

The dashboard is a single-admin app, so this stays deliberately small: the
stdlib scrypt KDF for the password hash (no extra dependency), Starlette's
``SessionMiddleware`` for the signed cookie - which carries only a random
session id, looked up in the DB ``sessions`` table so logout and password
changes really revoke - and pure-ASGI guards: one rejecting unauthenticated
requests, one refusing cross-site state changes, one adding security headers.
The account + the cookie signing secret live in the DB (``users`` / ``kv``),
created by the first-run setup wizard.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import threading
import time
from collections import OrderedDict
from datetime import datetime, timedelta, timezone

# scrypt cost parameters (CPU/memory hardness). 2^14/8/1 ≈ 16 MB and tens of
# milliseconds per hash.
_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_DKLEN = 32

SESSION_SECRET_KEY = "session_secret"   # kv key holding the cookie signing secret
SESSION_MAX_AGE = 14 * 86400
# Not Starlette's default "session": cookies aren't isolated by port, so on a
# host running several web apps (Unraid) a shared name means the apps
# overwrite each other's cookie.
SESSION_COOKIE = "tallyho_session"
MIN_PASSWORD_LEN = 8
MAX_PASSWORD_LEN = 1024   # scrypt cost grows with input; bound it


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode(), salt=salt,
                        n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=_DKLEN)
    b64 = lambda b: base64.b64encode(b).decode()  # noqa: E731
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${b64(salt)}${b64(dk)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, n, r, p, salt_b64, dk_b64 = stored.split("$")
        if algo != "scrypt":
            return False
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(dk_b64)
        dk = hashlib.scrypt(password.encode(), salt=salt,
                            n=int(n), r=int(r), p=int(p), dklen=len(expected))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(dk, expected)


def session_secret(store) -> str:
    """The cookie signing secret, created once and persisted so sessions
    survive restarts (and the setup wizard's login carries into the app)."""
    secret = store.get_kv(SESSION_SECRET_KEY)
    if secret is None:
        secret = secrets.token_urlsafe(32)
        store.set_kv(SESSION_SECRET_KEY, secret)
    return secret


class LoginLimiter:
    """Per-client failed-login throttle: after ``max_fails`` consecutive
    failures, further attempts are refused for ``lockout_seconds``, doubling
    with each further round of failures up to ``max_lockout_seconds`` - a
    patient guesser gets a handful of tries per quarter hour, not 10/minute.

    Thread-safe, and an attempt counts as soon as it *starts*
    (:meth:`begin`): checking first and recording after the (slow, scrypt)
    verification would let a burst of parallel requests all pass the check.
    Bounded memory: the least recently failing clients are evicted first, so
    filling the table can't reset an attacker's own lockout."""

    def __init__(self, max_fails: int = 5, lockout_seconds: float = 30.0,
                 max_lockout_seconds: float = 900.0, max_clients: int = 1024,
                 clock=time.monotonic):
        self.max_fails = max_fails
        self.lockout_seconds = lockout_seconds
        self.max_lockout_seconds = max_lockout_seconds
        self.max_clients = max_clients
        self._clock = clock
        self._lock = threading.Lock()
        # key -> (failures, last failure at); oldest-touched first
        self._fails: OrderedDict[str, tuple[int, float]] = OrderedDict()
        self._inflight: dict[str, int] = {}

    def _lockout(self, count: int) -> float:
        rounds = count // self.max_fails          # >= 1 once locked
        return min(self.max_lockout_seconds,
                   self.lockout_seconds * 2.0 ** max(0, rounds - 1))

    def _wait(self, key: str, pending: int = 0) -> float:
        count, last_at = self._fails.get(key, (0, 0.0))
        if count + pending < self.max_fails:
            return 0.0
        if count < self.max_fails:      # only in-flight attempts fill the quota
            return 1.0
        return max(0.0, self._lockout(count) - (self._clock() - last_at))

    def retry_after(self, key: str) -> float:
        """Seconds until this client may try again (0 = allowed now)."""
        with self._lock:
            return self._wait(key)

    def begin(self, key: str) -> float:
        """Reserve an attempt. Returns 0 when allowed (pair with
        :meth:`finish`), else the seconds to wait."""
        with self._lock:
            wait = self._wait(key, self._inflight.get(key, 0))
            if wait <= 0:
                self._inflight[key] = self._inflight.get(key, 0) + 1
            return wait

    def finish(self, key: str, ok: bool) -> None:
        with self._lock:
            n = self._inflight.get(key, 0) - 1
            if n > 0:
                self._inflight[key] = n
            else:
                self._inflight.pop(key, None)
            if ok:
                self._fails.pop(key, None)
            else:
                self._record(key)

    def _record(self, key: str) -> None:
        count, _ = self._fails.pop(key, (0, 0.0))
        self._fails[key] = (count + 1, self._clock())
        while len(self._fails) > self.max_clients:
            self._fails.popitem(last=False)

    def record_failure(self, key: str) -> None:
        with self._lock:
            self._record(key)

    def reset(self, key: str) -> None:
        with self._lock:
            self._fails.pop(key, None)


class SessionRegistry:
    """Server-side sessions. The signed cookie holds only ``{"sid": ...}``;
    the id maps to a user via the DB ``sessions`` table, so revoking a row
    (logout, password change) kills that cookie everywhere.

    Lookups run on the event loop for every request, so they go through
    ``reader`` (the Store's read-only connection - never blocked by the
    daemon's write lock) and are cached briefly; the cache is re-validated
    every ``revalidate_seconds`` so a revocation made by another process
    (standalone ``tallyho web``) lands within that window. Revocations made
    here apply immediately."""

    def __init__(self, store, reader=None, revalidate_seconds: float = 30.0,
                 max_cached: int = 1024, clock=time.monotonic):
        self.store = store
        self.reader = reader or store
        self.revalidate_seconds = revalidate_seconds
        self.max_cached = max_cached
        self._clock = clock
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, tuple[str, float, datetime]] = OrderedDict()

    def create(self, username: str) -> str:
        sid = secrets.token_urlsafe(32)
        expires = datetime.now(timezone.utc) + timedelta(seconds=SESSION_MAX_AGE)
        self.store.create_session(sid, username, expires)
        with self._lock:
            self._remember(sid, username, expires)
        return sid

    def _remember(self, sid: str, username: str, expires: datetime) -> None:
        self._cache.pop(sid, None)
        self._cache[sid] = (username, self._clock(), expires)
        while len(self._cache) > self.max_cached:
            self._cache.popitem(last=False)

    def lookup(self, sid: object) -> str | None:
        """The username behind a live session id, else None."""
        if not isinstance(sid, str) or not sid:
            return None
        now = datetime.now(timezone.utc)
        with self._lock:
            hit = self._cache.get(sid)
            if (hit is not None and hit[2] > now
                    and self._clock() - hit[1] < self.revalidate_seconds):
                return hit[0]
        row = self.reader.get_session(sid)
        with self._lock:
            if row is None:
                self._cache.pop(sid, None)
                return None
            self._remember(sid, row["username"], row["expires_at"])
            return row["username"]

    def revoke(self, sid: object) -> None:
        if isinstance(sid, str) and sid:
            self.store.delete_session(sid)
            with self._lock:
                self._cache.pop(sid, None)

    def revoke_all(self, username: str | None = None, keep: str | None = None) -> int:
        n = self.store.delete_sessions(username, keep=keep)
        with self._lock:
            for sid in [s for s, (u, _, _) in self._cache.items()
                        if s != keep and (username is None or u == username)]:
                del self._cache[sid]
        return n


_SETUP_ALPHABET = "ABCDEFGHJKMNPQRSTVWXYZ23456789"   # no 0/O, 1/I/L, U


def make_setup_code() -> str:
    """A one-time first-run code (``XXXX-XXXX-XXXX``, ~59 bits), printed to
    the log: only someone who can read the server's output can claim the
    admin account, not whoever on the network reaches the wizard first."""
    raw = "".join(secrets.choice(_SETUP_ALPHABET) for _ in range(12))
    return "-".join(raw[i:i + 4] for i in range(0, 12, 4))


def setup_code_matches(given: str, expected: str) -> bool:
    norm = lambda c: "".join(ch for ch in c.upper() if ch.isalnum())  # noqa: E731
    return hmac.compare_digest(norm(given).encode(), norm(expected).encode())


# Paths reachable without a session: the healthcheck, the login page and its
# POST. Everything else - pages and API alike - needs the cookie.
PUBLIC_PATHS = frozenset({"/api/health", "/api/login", "/login", "/favicon.ico"})
# Static assets (CSS/JS/vendored Leaflet) hold no data - and the login page
# needs its stylesheet before there is a session.
PUBLIC_PREFIX = "/static/"


class RequireSession:
    """Pure-ASGI guard (runs inside SessionMiddleware): unauthenticated API
    calls get a 401 JSON body, page requests a redirect to /login. A cookie
    is only as good as its session id's row in ``sessions``; the username is
    exposed to handlers as ``request.state.user``."""

    def __init__(self, app, sessions: SessionRegistry):
        self.app = app
        self.sessions = sessions

    async def __call__(self, scope, receive, send):
        if (scope["type"] != "http" or scope["path"] in PUBLIC_PATHS
                or scope["path"].startswith(PUBLIC_PREFIX)):
            await self.app(scope, receive, send)
            return
        user = self.sessions.lookup(scope.get("session", {}).get("sid"))
        if user:
            scope.setdefault("state", {})["user"] = user
            await self.app(scope, receive, send)
            return
        from starlette.responses import JSONResponse, RedirectResponse

        if scope["path"].startswith("/api/"):
            resp = JSONResponse({"detail": "authentication required"}, status_code=401)
        else:
            resp = RedirectResponse("/login", status_code=302)
        await resp(scope, receive, send)


def _header(scope, name: bytes) -> str | None:
    for k, v in scope.get("headers", ()):
        if k == name:
            return v.decode("latin-1")
    return None


SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


class OriginGuard:
    """Pure-ASGI CSRF guard: refuse state-changing requests a browser marks
    as coming from another site. SameSite=Lax already keeps the cookie off
    cross-*site* POSTs, but every app on the same host (other ports of an
    Unraid box) is the same *site* - and several endpoints (restart, logout,
    outlook refresh) take no body, so they're "simple" requests that need no
    CORS preflight. Browsers send ``Sec-Fetch-Site``; older ones at least
    ``Origin``, compared against ``Host`` (scheme-agnostic, so a TLS proxy in
    front doesn't break it). Requests with neither header aren't from a
    browser (curl, the CLI, tests) and carry no ambient cookie risk."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] not in SAFE_METHODS:
            site = _header(scope, b"sec-fetch-site")
            if site is not None:
                ok = site in ("same-origin", "none")
            else:
                origin = _header(scope, b"origin")
                host = _header(scope, b"host")
                ok = origin is None or (
                    host is not None and origin.split("://", 1)[-1] == host)
            if not ok:
                from starlette.responses import JSONResponse

                resp = JSONResponse({"detail": "cross-site request refused"},
                                    status_code=403)
                await resp(scope, receive, send)
                return
        await self.app(scope, receive, send)


# Pages are fully self-hosted (vendored Leaflet, static JS modules, no inline
# script); the only third-party fetch is OSM map tiles.
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: https://tile.openstreetmap.org; connect-src 'self'; "
    "font-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; "
    "frame-ancestors 'none'")
_SECURITY_HEADERS = [
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"x-frame-options", b"DENY"),
    (b"cross-origin-opener-policy", b"same-origin"),
]
# FastAPI's Swagger UI pulls its JS/CSS from a CDN and runs inline script;
# it's behind the login, so it simply goes without the CSP.
_CSP_EXEMPT_PREFIX = "/api/docs"
# Static assets must revalidate (a cheap 304 off their ETag). Without a
# Cache-Control a browser may reuse a pre-upgrade module for days on its own
# heuristics, and one stale util.js breaks every page importing a newer
# export from it - the sign-in form included.
_STATIC_PREFIX = "/static/"


class SecurityHeaders:
    """Pure-ASGI: add the CSP and the usual hardening headers to every
    response (401/403/302s included), unless a handler already set them."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        extra = list(_SECURITY_HEADERS)
        if not scope["path"].startswith(_CSP_EXEMPT_PREFIX):
            extra.append((b"content-security-policy",
                          CONTENT_SECURITY_POLICY.encode()))
        if scope["path"].startswith(_STATIC_PREFIX):
            extra.append((b"cache-control", b"no-cache"))

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                have = {k.lower() for k, _ in headers}
                headers.extend((k, v) for k, v in extra if k not in have)
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)
