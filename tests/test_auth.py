"""Web-UI auth: scrypt hashing, the login throttle, and the session guard."""

import pytest

from tallyho.auth import (SESSION_COOKIE, LoginLimiter, hash_password,
                          make_setup_code, setup_code_matches, verify_password)


# ---- password hashing ------------------------------------------------------
def test_hash_roundtrip():
    stored = hash_password("hunter2hunter2")
    assert stored.startswith("scrypt$")
    assert verify_password("hunter2hunter2", stored)
    assert not verify_password("hunter2hunter3", stored)


def test_hashes_are_salted():
    assert hash_password("same") != hash_password("same")


@pytest.mark.parametrize("stored", ["", "plain", "scrypt$bad", "md5$1$2$3$YQ==$YQ=="])
def test_malformed_stored_hash_is_rejected(stored):
    assert not verify_password("anything", stored)


# ---- login throttle --------------------------------------------------------
def test_limiter_locks_after_max_fails_and_recovers():
    now = [0.0]
    lim = LoginLimiter(max_fails=3, lockout_seconds=30.0, clock=lambda: now[0])
    key = "1.2.3.4"
    for _ in range(3):
        assert lim.retry_after(key) == 0.0
        lim.record_failure(key)
    assert lim.retry_after(key) == pytest.approx(30.0)
    now[0] = 29.0
    assert lim.retry_after(key) > 0
    now[0] = 31.0
    assert lim.retry_after(key) == 0.0   # lockout expired
    lim.reset(key)
    assert lim.retry_after(key) == 0.0


def test_limiter_is_per_key():
    lim = LoginLimiter(max_fails=1, lockout_seconds=30.0, clock=lambda: 0.0)
    lim.record_failure("a")
    assert lim.retry_after("a") > 0
    assert lim.retry_after("b") == 0.0


def test_limiter_lockout_escalates_and_caps():
    now = [0.0]
    lim = LoginLimiter(max_fails=2, lockout_seconds=10.0, max_lockout_seconds=35.0,
                       clock=lambda: now[0])
    waits = []
    for _ in range(4):
        for _ in range(2):
            lim.record_failure("k")
        waits.append(lim.retry_after("k"))
        now[0] += 1000.0
    assert waits == [10.0, 20.0, 35.0, 35.0]


def test_limiter_counts_in_flight_attempts():
    """A burst of parallel guesses can't all slip past the check before the
    first failure is recorded."""
    lim = LoginLimiter(max_fails=3, lockout_seconds=30.0, clock=lambda: 0.0)
    assert [lim.begin("k") == 0 for _ in range(5)] == [True, True, True, False, False]
    for _ in range(3):
        lim.finish("k", ok=False)
    assert lim.begin("k") > 0


def test_limiter_overflow_evicts_oldest_not_everyone():
    lim = LoginLimiter(max_fails=1, lockout_seconds=30.0, max_clients=3,
                       clock=lambda: 0.0)
    lim.record_failure("attacker")
    for k in ("a", "b"):
        lim.record_failure(k)
    lim.record_failure("attacker")        # touched again: now the newest
    lim.record_failure("c")               # overflow evicts "a", the oldest
    assert lim.retry_after("attacker") > 0
    assert lim.retry_after("a") == 0.0


def test_setup_code_shape_and_matching():
    code = make_setup_code()
    assert len(code) == 14 and code.count("-") == 2
    assert setup_code_matches(code, code)
    assert setup_code_matches(" " + code.lower().replace("-", "") + " ", code)
    assert not setup_code_matches("AAAA-AAAA-AAAA", code)


# ---- session guard (needs the api extra) -----------------------------------
fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx2")
from fastapi.testclient import TestClient  # noqa: E402

from tallyho.config import Config  # noqa: E402
from tallyho.store import Store  # noqa: E402
from tallyho.web import create_app  # noqa: E402

PASSWORD = "correct-horse-battery"
PASSWORD_HASH = hash_password(PASSWORD)


@pytest.fixture
def store():
    s = Store(":memory:")
    s.add_user("admin", PASSWORD_HASH)
    yield s
    s.close()


@pytest.fixture
def client(store):
    return TestClient(create_app(Config(), store))


def test_api_requires_session(client):
    r = client.get("/api/flights")
    assert r.status_code == 401


def test_pages_redirect_to_login(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 302
    assert r.headers["location"] == "/login"


def test_login_page_is_public(client):
    r = client.get("/login")
    assert r.status_code == 200
    assert "password" in r.text.lower()


def test_wrong_credentials_rejected(client):
    assert client.post("/api/login", json={"username": "admin",
                                           "password": "wrong-password"}).status_code == 401
    assert client.post("/api/login", json={"username": "nobody",
                                           "password": PASSWORD}).status_code == 401


def test_login_logout_cycle(client):
    r = client.post("/api/login", json={"username": "admin", "password": PASSWORD})
    assert r.status_code == 200 and r.json()["user"] == "admin"
    assert client.get("/api/flights").status_code == 200
    assert client.get("/", follow_redirects=False).status_code == 200

    client.post("/api/logout")
    assert client.get("/api/flights").status_code == 401


def test_lockout_after_repeated_failures(client):
    for _ in range(5):
        client.post("/api/login", json={"username": "admin", "password": "nope-nope"})
    # even the right password is refused while locked out
    r = client.post("/api/login", json={"username": "admin", "password": PASSWORD})
    assert r.status_code == 429


def test_session_survives_app_restart(store):
    """The signing secret persists in the DB, so a cookie issued before a
    restart is still valid after (and the setup wizard's login carries over)."""
    c1 = TestClient(create_app(Config(), store))
    c1.post("/api/login", json={"username": "admin", "password": PASSWORD})

    c2 = TestClient(create_app(Config(), store))
    c2.cookies.set(SESSION_COOKIE, c1.cookies.get(SESSION_COOKIE))
    assert c2.get("/api/flights").status_code == 200


def test_cookie_has_app_specific_name(client):
    client.post("/api/login", json={"username": "admin", "password": PASSWORD})
    assert client.cookies.get(SESSION_COOKIE)
    assert client.cookies.get("session") is None   # never Starlette's shared default


def test_logout_revokes_a_copied_cookie(store):
    """The cookie only carries a session id: logging out deletes the row, so a
    copy of the cookie (stolen, or another tab) stops working too."""
    c1 = TestClient(create_app(Config(), store))
    c1.post("/api/login", json={"username": "admin", "password": PASSWORD})
    thief = TestClient(create_app(Config(), store))
    thief.cookies.set(SESSION_COOKIE, c1.cookies.get(SESSION_COOKIE))
    assert thief.get("/api/flights").status_code == 200
    c1.post("/api/logout")
    # a fresh app (no warm cache) sees the revocation in the DB
    late = TestClient(create_app(Config(), store))
    late.cookies.set(SESSION_COOKIE, thief.cookies.get(SESSION_COOKIE))
    assert late.get("/api/flights").status_code == 401


def test_signed_cookie_without_session_row_is_rejected(store):
    """A validly signed cookie from the old scheme ({"user": ...}, no sid) - or
    one whose row expired - doesn't authenticate."""
    from itsdangerous import TimestampSigner
    import base64
    import json

    from tallyho.auth import session_secret

    signer = TimestampSigner(session_secret(store))
    forged = signer.sign(base64.b64encode(json.dumps({"user": "admin"}).encode())).decode()
    c = TestClient(create_app(Config(), store))
    c.cookies.set(SESSION_COOKIE, forged)
    assert c.get("/api/flights").status_code == 401


def test_change_password_signs_out_other_sessions(store):
    me = TestClient(create_app(Config(), store))
    other = TestClient(create_app(Config(), store))
    for c in (me, other):
        c.post("/api/login", json={"username": "admin", "password": PASSWORD})
    r = me.post("/api/password", json={"current_password": "wrong-wrong",
                                       "new_password": "a-new-password"})
    assert r.status_code == 401
    r = me.post("/api/password", json={"current_password": PASSWORD,
                                       "new_password": "short"})
    assert r.status_code == 422
    r = me.post("/api/password", json={"current_password": PASSWORD,
                                       "new_password": "a-new-password"})
    assert r.status_code == 200
    assert me.get("/api/flights").status_code == 200        # this browser stays in
    fresh = TestClient(create_app(Config(), store))          # no warm cache
    fresh.cookies.set(SESSION_COOKIE, other.cookies.get(SESSION_COOKIE))
    assert fresh.get("/api/flights").status_code == 401       # the other is out
    assert fresh.post("/api/login", json={"username": "admin",
                                          "password": "a-new-password"}).status_code == 200


def test_change_password_needs_a_session(client):
    r = client.post("/api/password", json={"current_password": PASSWORD,
                                           "new_password": "a-new-password"})
    assert r.status_code == 401


# ---- cross-site guard + security headers ------------------------------------
def test_cross_site_state_change_refused(client):
    client.post("/api/login", json={"username": "admin", "password": PASSWORD})
    for headers in ({"Sec-Fetch-Site": "same-site"},     # another port, same host
                    {"Sec-Fetch-Site": "cross-site"},
                    {"Origin": "http://evil.example"}):
        r = client.post("/api/restart", headers=headers)
        assert r.status_code == 403, headers
    # GETs are never refused (they change nothing)
    assert client.get("/api/flights",
                      headers={"Sec-Fetch-Site": "cross-site"}).status_code == 200


def test_same_origin_state_change_allowed(client):
    ok = client.post("/api/login", headers={"Sec-Fetch-Site": "same-origin"},
                     json={"username": "admin", "password": PASSWORD})
    assert ok.status_code == 200
    # older browsers: Origin matching Host (scheme-agnostic, for TLS proxies)
    r = client.post("/api/logout", headers={"Origin": "https://testserver"})
    assert r.status_code == 200


def test_security_headers_on_every_response(client):
    for path in ("/login", "/api/flights", "/"):
        r = client.get(path, follow_redirects=False)
        assert "frame-ancestors 'none'" in r.headers["content-security-policy"], path
        assert "script-src 'self'" in r.headers["content-security-policy"]
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["referrer-policy"] == "no-referrer"
        assert r.headers["x-frame-options"] == "DENY"


def test_static_assets_always_revalidate(client):
    """A browser must never reuse a pre-upgrade util.js on its own heuristics:
    the new login.js imports exports the old one lacks, and the sign-in form
    silently stopped working."""
    r = client.get("/static/js/util.js")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
    again = client.get("/static/js/util.js", headers={"If-None-Match": r.headers["etag"]})
    assert again.status_code == 304        # revalidating stays cheap


def test_secure_cookie_flag_follows_config(store):
    cfg = Config()
    cfg.web.secure_cookies = True
    r = TestClient(create_app(cfg, store)).post(
        "/api/login", json={"username": "admin", "password": PASSWORD})
    assert "secure" in r.headers["set-cookie"].lower()
    r = TestClient(create_app(Config(), store)).post(
        "/api/login", json={"username": "admin", "password": PASSWORD})
    assert "secure" not in r.headers["set-cookie"].lower()


def test_oversized_password_rejected_before_hashing(client):
    r = client.post("/api/login", json={"username": "admin", "password": "x" * 5000})
    assert r.status_code == 422
