"""Tests for learned priors from flight history."""

from datetime import date

from windfall.climatology import Climatology, _family
from tallyho.store import Store


def _flight_row(serial, burst_alt=None, descent_b=None, lat=45.0, lon=7.0,
                sonde_type="RS41-SGP", day="2026-06-01", descent_alpha=None):
    return {
        "serial": serial, "launch_day": day, "type": sonde_type,
        "state": "LANDED", "first_seen": None, "last_seen": None,
        "launch_lat": lat, "launch_lon": lon, "burst_alt": burst_alt,
        "descent_b": descent_b, "descent_alpha": descent_alpha,
        "max_alt": burst_alt,
        "last_lat": lat, "last_lon": lon, "last_alt": 300.0,
    }


def _store_with_history():
    store = Store(":memory:")
    for i, (burst, b) in enumerate(
            [(31000, 5.0), (33000, 5.6), (32000, 5.2), (34000, 6.0), (32500, 5.4)]):
        store.upsert_flight(_flight_row(f"S{i}", burst_alt=burst, descent_b=b))
    # a different site far away - must not contaminate the local prior
    store.upsert_flight(_flight_row("FAR1", burst_alt=20000, lat=52.0, lon=13.0))
    # a different sonde family
    store.upsert_flight(_flight_row("M20A", burst_alt=27000, descent_b=9.0,
                                    sonde_type="M20"))
    return store


def test_site_burst_alt_median():
    clim = Climatology(_store_with_history())
    # median of the five local RS41 bursts (M20 filtered out by family)
    assert clim.burst_alt(45.05, 7.05, "RS41") == 32500
    # far site has only one flight → below min_samples there: what this
    # receiver has seen the type do anywhere stands in (site_only: nothing)
    assert clim.burst_alt(52.0, 13.0, "RS41") == 32500
    assert clim.burst_alt(52.0, 13.0, "RS41", site_only=True) is None
    # unknown position → the type's record, or nothing when asked for the site's
    assert clim.burst_alt(None, None, "RS41") == 32500
    assert clim.burst_alt(None, None, "RS41", site_only=True) is None


def test_type_descent_b_median():
    clim = Climatology(_store_with_history())
    assert clim.descent_b("RS41-SG") == 5.4      # family match across subtypes
    assert clim.descent_b("M20") is None         # one sample < min_samples
    assert clim.descent_b(None) is None


def test_min_samples_gate():
    store = Store(":memory:")
    store.upsert_flight(_flight_row("A", burst_alt=30000))
    store.upsert_flight(_flight_row("B", burst_alt=31000, day="2026-06-02"))
    clim = Climatology(store, min_samples=3)
    assert clim.burst_alt(45.0, 7.0, "RS41") is None


def test_cache_serves_repeat_lookups():
    store = _store_with_history()
    clim = Climatology(store)
    assert clim.burst_alt(45.0, 7.0, "RS41") == 32500
    store.close()   # a closed store would raise - cached value must be served
    assert clim.burst_alt(45.0, 7.0, "RS41") == 32500


def test_family():
    assert _family("RS41-SGP") == "RS41"
    assert _family("m20") == "M20"
    assert _family(None) is None


def test_family_descent_exponent_and_spreads():
    """The chute prior's other half: the density exponent a family's descents
    followed (median + robust spread), and how far its ballistic constants
    scatter - both None until enough flights carry them."""
    import math

    import pytest

    store = Store(":memory:")
    clim = Climatology(store)
    assert clim.descent_exponent("RS41") is None
    assert clim.descent_b_spread("RS41") is None
    rows = [(0.30, 10.0), (0.33, 11.0), (0.36, 12.0), (0.34, 13.0), (0.31, 9.0)]
    for i, (alpha, b) in enumerate(rows):
        store.upsert_flight(_flight_row(f"S{i}", descent_b=b, descent_alpha=alpha,
                                        sonde_type="RS41-SG"))
    # one half-burst balloon must not blow the spread up, or move the median far
    store.upsert_flight(_flight_row("ODD", descent_b=11.5, descent_alpha=0.0,
                                    sonde_type="RS41"))
    # another family, and a flight with no exponent on record
    store.upsert_flight(_flight_row("M20A", descent_b=8.0, descent_alpha=0.5,
                                    sonde_type="M20"))
    store.upsert_flight(_flight_row("NOEXP", descent_b=10.5, sonde_type="RS41"))
    clim = Climatology(store)
    median, sd = clim.descent_exponent("RS41-SGP")
    assert median == pytest.approx(0.33, abs=0.02)
    assert 0.05 <= sd < 0.1
    assert clim.descent_exponent("M20") is None          # one flight < min_samples
    assert clim.descent_exponent(None) is None
    spread = clim.descent_b_spread("RS41")
    assert spread == pytest.approx(
        (math.log(12.0) - math.log(10.0)) / 1.349, rel=0.35)
    assert spread >= 0.15                                 # never claims tighter


def test_exponent_accessor_tolerates_a_store_without_it():
    """A duck-typed store that predates the exponent column still works."""
    class OldStore:
        def site_burst_alts(self, lat, lon, *, box_deg, sonde_type):
            return []

        def type_descent_bs(self, family):
            return [5.0, 5.5, 6.0]

    clim = Climatology(OldStore())
    assert clim.descent_exponent("RS41") is None
    assert clim.descent_b("RS41") == 5.5


# ---- whose chute: site, then variant, then type ---------------------------------

def _two_site_store():
    """Two sites flying 'the same' RS41: one on a bare balloon remnant (fast),
    one under a parachute that sometimes fails to open (slow, erratic)."""
    store = Store(":memory:")
    fast = [(13.0, 0.34), (12.0, 0.33), (14.5, 0.37), (13.5, 0.36), (11.5, 0.33),
            (15.0, 0.38), (12.5, 0.35), (13.2, 0.35), (14.0, 0.36), (12.8, 0.34)]
    slow = [(2.5, 0.52), (3.0, 0.50), (4.5, 0.46), (9.0, 0.36), (2.8, 0.51),
            (6.5, 0.40), (3.5, 0.48), (11.0, 0.33), (2.6, 0.53), (5.0, 0.44)]
    for i, (b, a) in enumerate(fast):
        row = _flight_row(f"F{i}", burst_alt=33500, descent_b=b, descent_alpha=a,
                          lat=45.0, lon=7.0, sonde_type="RS41", day=f"2026-06-{i + 1:02d}")
        store.upsert_flight({**row, "subtype": "RS41-SG"})
    for i, (b, a) in enumerate(slow):
        row = _flight_row(f"M{i}", burst_alt=33000, descent_b=b, descent_alpha=a,
                          lat=48.0, lon=11.0, sonde_type="RS41", day=f"2026-06-{i + 1:02d}")
        store.upsert_flight({**row, "subtype": "RS41-NG"})
    return store


def test_chute_prior_is_the_launch_sites_own():
    import pytest

    clim = Climatology(_two_site_store())
    fast_site = clim.chute("RS41", None, 45.02, 7.01)
    slow_site = clim.chute("RS41", None, 47.98, 11.02)
    assert fast_site.scope == slow_site.scope == "site"
    assert fast_site.b == pytest.approx(13.2, abs=0.4) and fast_site.n == 10
    assert slow_site.b == pytest.approx(4.5, abs=1.1)
    assert slow_site.b_sigma > 2 * fast_site.b_sigma          # the erratic chute says so
    assert slow_site.alpha > fast_site.alpha
    # a chute that fails to open is faster AND scales less with density
    assert slow_site.corr < -0.4
    assert -0.95 <= slow_site.corr and fast_site.corr <= 0.95

    # pooled by type, neither site's chute: the pre-2026-12 prior
    pooled = clim.chute("RS41", None, 45.02, 7.01, scope="type")
    assert pooled.scope == "type" and pooled.n == 20
    assert 9.0 < pooled.b < 12.6


def test_chute_prior_falls_back_from_site_to_variant_to_type():
    clim = Climatology(_two_site_store())
    # heard mid-flight (no launch position): the variant decides
    assert clim.chute("RS41", "RS41-NG").scope == "subtype"
    assert clim.chute("RS41", "RS41-NG").b < 6.0
    assert clim.chute("RS41", "RS41-SG").b > 12.0
    # a site with no history of its own, variant known
    far = clim.chute("RS41", "RS41-SG", 52.0, 13.0)
    assert far.scope == "subtype" and far.b > 12.0
    # nothing narrower known: the type
    assert clim.chute("RS41").scope == "type"
    assert clim.chute("RS41", "RS41-SGP").scope == "type"   # a variant never seen
    assert clim.chute("M20", "M20", 45.0, 7.0) is None
    assert clim.chute(None) is None
    # the scope setting caps how narrow to go
    assert clim.chute("RS41", "RS41-NG", 48.0, 11.0, scope="subtype").scope == "subtype"
    assert clim.chute("RS41", "RS41-NG", 48.0, 11.0, scope="type").scope == "type"


def test_chute_prior_correlation_needs_enough_flights():
    store = Store(":memory:")
    for i, (b, a) in enumerate([(3.0, 0.50), (9.0, 0.36), (2.5, 0.52), (6.0, 0.41)]):
        store.upsert_flight(_flight_row(f"M{i}", descent_b=b, descent_alpha=a,
                                        sonde_type="RS41"))
    chute = Climatology(store).chute("RS41")
    assert chute.n == 4 and chute.corr == 0.0            # four flights prove nothing
    assert chute.alpha is not None


def test_chute_prior_from_a_store_with_only_the_per_type_lists():
    class OldStore:
        def site_burst_alts(self, lat, lon, *, box_deg, sonde_type):
            return []

        def type_descent_bs(self, family):
            return [5.0, 5.5, 6.0]

    chute = Climatology(OldStore()).chute("RS41", "RS41-SG", 45.0, 7.0)
    assert chute.scope == "type" and chute.b == 5.5
    assert chute.alpha is None and chute.corr == 0.0


def test_burst_alt_falls_back_to_the_type_seen_anywhere():
    """A site with no history of its own still gets what this receiver has
    seen that sonde type do - not the static table."""
    store = Store(":memory:")
    for i, burst in enumerate([21500, 22500, 23000, 22000]):
        row = _flight_row(f"D{i}", burst_alt=burst, lat=50.0 + i, lon=20.0,
                          sonde_type="DFM")
        store.upsert_flight({**row, "subtype": "DFM09" if i % 2 else "DFM17"})
    clim = Climatology(store)
    assert clim.burst_alt(40.0, 30.0, "DFM") in (22500, 22000)
    assert clim.burst_alt(None, None, "DFM") in (22500, 22000)
    assert clim.burst_alt(40.0, 30.0, "RS41") is None
    # the outlook holds a per-site registry figure: site history or nothing
    assert clim.burst_alt(40.0, 30.0, "DFM", site_only=True) is None


def test_climb_profile_is_the_sites_own_then_the_variants():
    """Sites fly different balloons: each gets its own climb profile; a flight
    from an unknown site falls back to its variant, then its type."""
    import json

    import pytest

    store = Store(":memory:")

    def marks(rate_at):
        out, alt, t = [], 400.0, 0.0
        while alt < 20000.0:
            if not out or int(alt // 1000) > int(out[-1][0] // 1000):
                out.append([alt, t])
            alt += rate_at(alt)
            t += 1.0
        return out

    for i in range(6):
        k = 1.0 + 0.02 * (i - 3)
        row = _flight_row(f"S{i}", lat=45.0, lon=7.0, sonde_type="RS41", day=f"2026-06-{i + 1:02d}")
        store.upsert_flight({**row, "subtype": "RS41-SG",
                             "climb_marks": json.dumps(marks(lambda a: k * (5.5 if a < 10000 else 5.0)))})
        row = _flight_row(f"M{i}", lat=48.0, lon=11.0, sonde_type="RS41", day=f"2026-06-{i + 1:02d}")
        store.upsert_flight({**row, "subtype": "RS41-NG",
                             "climb_marks": json.dumps(marks(lambda a: k * (5.0 if a < 8000 else 4.4)))})
    clim = Climatology(store)
    fast_site = clim.climb_profile(45.02, 7.01, "RS41")
    slow_site = clim.climb_profile(47.98, 11.02, "RS41", "RS41-NG")
    assert fast_site.scope == slow_site.scope == "site" and fast_site.n == slow_site.n == 6
    assert fast_site.rate(5000.0) == pytest.approx(5.5, rel=0.03)
    assert fast_site.rate(15000.0) == pytest.approx(5.0, rel=0.03)
    assert slow_site.rate(15000.0) == pytest.approx(4.4, rel=0.03)
    # first heard mid-air: the variant's profile; never seen: the type's
    assert clim.climb_profile(None, None, "RS41", "RS41-NG").scope == "subtype"
    assert clim.climb_profile(None, None, "RS41", "RS41-NG").rate(15000.0) == \
        pytest.approx(4.4, rel=0.03)
    assert clim.climb_profile(52.0, 13.0, "RS41", "RS41-SGP").scope == "type"
    assert clim.climb_profile(45.02, 7.01, "M20") is None
    assert clim.climb_profile(45.02, 7.01, None) is None

    # four flights are not yet a curve; a store without marks has nothing to say
    thin = Store(":memory:")
    for i in range(4):
        row = _flight_row(f"T{i}", lat=45.0, lon=7.0, sonde_type="RS41")
        thin.upsert_flight({**row, "climb_marks": json.dumps(marks(lambda a: 5.0))})
    assert Climatology(thin).climb_profile(45.0, 7.0, "RS41") is None

    class OldStore:
        def site_burst_alts(self, lat, lon, *, box_deg, sonde_type):
            return []

        def type_descent_bs(self, family):
            return []

    assert Climatology(OldStore()).climb_profile(45.0, 7.0, "RS41") is None
