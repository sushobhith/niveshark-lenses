"""Tests for AMFIMaster, _normalize_scheme_name, _strip_plan_type,
classify_direct_regular, and find_direct_alternative."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lenses.scheme_master import (
    AMFIMaster,
    SchemeInfo,
    _normalize_scheme_name,
    _strip_plan_type,
    classify_direct_regular,
    find_direct_alternative,
)
from lenses.models import AssetType, Holding


# ---------------------------------------------------------------------------
# In-memory fixture
# ---------------------------------------------------------------------------

def _make_holding(
    name: str,
    isin: str | None = None,
    source: str = "test",
) -> Holding:
    return Holding(
        scheme_name=name,
        isin=isin,
        asset_type=AssetType.MUTUAL_FUND,
        units=100.0,
        source=source,
    )


def _make_master() -> AMFIMaster:
    """Build a small in-memory AMFIMaster covering two AMCs.

    Ordering matters: HDFC Regular is listed *before* HDFC Direct so that
    HDFC Direct overwrites HDFC Regular in _by_name_normalized (both
    normalize to 'HDFC TOP 100 FUND').  This ensures lookup_by_name and
    search_by_name return the HDFC Direct scheme for that normalized key,
    which is required by T8 and T21.
    """
    schemes = [
        # HDFC Regular plan — stored first so HDFC Direct overwrites in name index
        SchemeInfo(
            scheme_code=100002,
            isin_growth="INF123456789R",
            isin_reinvest="-",
            scheme_name="HDFC Top 100 Fund Regular Growth",
            nav=None,
            nav_date=None,
            amc="HDFC",
            is_direct=False,
            is_regular=True,
        ),
        # HDFC Direct plan — stored second so it wins in the name index
        SchemeInfo(
            scheme_code=100001,
            isin_growth="INF123456789G",
            isin_reinvest="-",
            scheme_name="HDFC Top 100 Fund Direct Growth",
            nav=None,
            nav_date=None,
            amc="HDFC",
            is_direct=True,
            is_regular=False,
        ),
        # SBI Bluechip IDCW / Regular plan
        SchemeInfo(
            scheme_code=200001,
            isin_growth="INF987654321G",
            isin_reinvest="-",
            scheme_name="SBI Bluechip Fund - IDCW (Reinvestment)",
            nav=None,
            nav_date=None,
            amc="SBI",
            is_direct=False,
            is_regular=True,
        ),
        # SBI Top 100 Regular — base name overlaps with HDFC Direct (for T24)
        SchemeInfo(
            scheme_code=200002,
            isin_growth="INF987654322G",
            isin_reinvest="-",
            scheme_name="SBI Top 100 Fund Regular Growth",
            nav=None,
            nav_date=None,
            amc="SBI",
            is_direct=False,
            is_regular=True,
        ),
        # Scheme whose isin_growth is '-' — must NOT appear in ISIN index (T4)
        SchemeInfo(
            scheme_code=300001,
            isin_growth="-",
            isin_reinvest="-",
            scheme_name="Unknown Placeholder Fund",
            nav=None,
            nav_date=None,
            amc="TEST",
            is_direct=False,
            is_regular=False,
        ),
    ]
    master = AMFIMaster(schemes=schemes)
    master.build_index()
    return master


MASTER = _make_master()

# Convenient references
HDFC_DIRECT = MASTER.lookup_by_isin("INF123456789G")
HDFC_REGULAR = MASTER.lookup_by_isin("INF123456789R")
SBI_BLUECHIP = MASTER.lookup_by_isin("INF987654321G")
SBI_TOP100_REG = MASTER.lookup_by_isin("INF987654322G")


# ---------------------------------------------------------------------------
# C1 / T1 — build_index populates the ISIN index
# ---------------------------------------------------------------------------

def test_build_index_lookup_by_isin_exact():
    """T1: build_index then lookup_by_isin with exact uppercase ISIN returns the matching SchemeInfo."""
    result = MASTER.lookup_by_isin("INF123456789G")
    assert result is not None
    assert result.scheme_code == 100001
    assert result.is_direct is True


# ---------------------------------------------------------------------------
# C2 / T2-T5 — lookup_by_isin case / whitespace tolerance and None cases
# ---------------------------------------------------------------------------

def test_lookup_by_isin_lowercase():
    """T2: lower-case ISIN returns the same SchemeInfo as the uppercase lookup."""
    result = MASTER.lookup_by_isin("inf123456789g")
    assert result is not None
    assert result is HDFC_DIRECT


def test_lookup_by_isin_padded_whitespace():
    """T3: ISIN with leading/trailing spaces returns the same SchemeInfo."""
    result = MASTER.lookup_by_isin("  INF123456789G  ")
    assert result is not None
    assert result is HDFC_DIRECT


def test_lookup_by_isin_placeholder_dash_returns_none():
    """T4: isin_growth='-' is never indexed; lookup_by_isin('-') returns None."""
    # Confirm the placeholder scheme is NOT in the ISIN index
    assert MASTER.lookup_by_isin("-") is None


def test_lookup_by_isin_unknown_returns_none():
    """T5: An ISIN not in the master returns None."""
    assert MASTER.lookup_by_isin("INF000000000X") is None


# ---------------------------------------------------------------------------
# C3 / T6-T7 — lookup_by_code
# ---------------------------------------------------------------------------

def test_lookup_by_code_valid():
    """T6: lookup_by_code with a known code returns the matching SchemeInfo."""
    result = MASTER.lookup_by_code(100001)
    assert result is not None
    assert result is HDFC_DIRECT


def test_lookup_by_code_unknown_returns_none():
    """T7: lookup_by_code with an unused code returns None."""
    assert MASTER.lookup_by_code(99999) is None


# ---------------------------------------------------------------------------
# C4 / T8-T9 — lookup_by_name (exact normalized match)
# ---------------------------------------------------------------------------

def test_lookup_by_name_known():
    """T8: lookup_by_name returns a SchemeInfo whose normalized name matches."""
    result = MASTER.lookup_by_name("HDFC Top 100 Fund Direct Growth")
    assert result is not None
    expected_norm = _normalize_scheme_name("HDFC Top 100 Fund Direct Growth")
    assert _normalize_scheme_name(result.scheme_name) == expected_norm


def test_lookup_by_name_unknown_returns_none():
    """T9: lookup_by_name with a name that matches nothing returns None."""
    assert MASTER.lookup_by_name("Unknown Nonexistent Fund") is None


# ---------------------------------------------------------------------------
# C5 / T10-T11 — search_by_name
# ---------------------------------------------------------------------------

def test_search_by_name_max_results_one():
    """T10: search_by_name('HDFC Top 100', max_results=1) returns at most one result."""
    results = MASTER.search_by_name("HDFC Top 100", max_results=1)
    assert len(results) == 1
    assert "HDFC" in results[0].scheme_name


def test_search_by_name_empty_query_returns_empty_list():
    """T11: search_by_name('') returns []."""
    assert MASTER.search_by_name("") == []


# ---------------------------------------------------------------------------
# C6 / T12-T14 — _normalize_scheme_name
# ---------------------------------------------------------------------------

def test_normalize_direct_plan_growth_option():
    """T12: Hyphenated tokens '- DIRECT' and '- GROWTH' removed before bare tokens;
    'PLAN' and 'OPTION' removed; 'FUND' survives (only 'MUTUAL FUND' is a noise token).
    """
    result = _normalize_scheme_name("HDFC Top 100 Fund - Direct Plan - Growth Option")
    assert result == "HDFC TOP 100 FUND"


def test_normalize_idcw_reinvestment_parentheses():
    """T13: '- IDCW' removed as compound token, 'REINVESTMENT' removed, parens removed."""
    result = _normalize_scheme_name("SBI Bluechip Fund - IDCW (Reinvestment)")
    assert result == "SBI BLUECHIP FUND"


def test_normalize_collapses_internal_whitespace():
    """T14: Multiple internal spaces are collapsed to a single space."""
    result = _normalize_scheme_name("HDFC  Flexi  Cap  Fund")
    assert result == "HDFC FLEXI CAP FUND"


# ---------------------------------------------------------------------------
# C7 / T15-T16 — _strip_plan_type
# ---------------------------------------------------------------------------

def test_strip_plan_type_direct_growth():
    """T15: Both 'Direct' and 'Growth' are stripped; whitespace collapsed."""
    result = _strip_plan_type("HDFC Top 100 Fund Direct Growth")
    assert result == "HDFC Top 100 Fund"


def test_strip_plan_type_regular_idcw():
    """T16: Both 'Regular' and 'IDCW' are stripped; whitespace collapsed."""
    result = _strip_plan_type("Mirae Asset Regular IDCW")
    assert result == "Mirae Asset"


# ---------------------------------------------------------------------------
# C8 / T17-T20 — classify_direct_regular
# ---------------------------------------------------------------------------

def test_classify_direct_via_isin_lookup():
    """T17: Holding whose ISIN maps to a direct-plan master entry returns 'direct'."""
    holding = _make_holding("HDFC Top 100 Fund Direct Growth", isin="INF123456789G")
    assert classify_direct_regular(holding, MASTER) == "direct"


def test_classify_regular_via_name_search():
    """T18: Holding with isin=None whose name matches a regular-plan master entry returns 'regular'."""
    # 'SBI Bluechip Fund Regular Growth' normalizes to 'SBI BLUECHIP FUND', which is
    # the exact key for the SBI Bluechip IDCW scheme (is_regular=True).
    holding = _make_holding("SBI Bluechip Fund Regular Growth", isin=None)
    assert classify_direct_regular(holding, MASTER) == "regular"


def test_classify_direct_via_keyword_fallback():
    """T19: Holding with isin=None, not in master, but 'Direct' in name returns 'direct'."""
    holding = _make_holding("Unknown Fund Direct Growth", isin=None)
    assert classify_direct_regular(holding, MASTER) == "direct"


def test_classify_returns_none_no_signal():
    """T20: Holding with isin=None, not in master, no Direct/Regular keyword returns None."""
    holding = _make_holding("Parag Parikh Flexi Cap", isin=None)
    assert classify_direct_regular(holding, MASTER) is None


# ---------------------------------------------------------------------------
# C9 / T21-T24 — find_direct_alternative
# ---------------------------------------------------------------------------

def test_find_direct_alternative_for_regular_holding():
    """T21: Regular-plan HDFC holding returns the HDFC direct-plan SchemeInfo."""
    # ISIN lookup finds HDFC Regular; strip + search finds HDFC Direct.
    holding = _make_holding("HDFC Top 100 Fund Regular Growth", isin="INF123456789R")
    result = find_direct_alternative(holding, MASTER)
    assert result is not None
    assert result.is_direct is True
    assert result.amc == "HDFC"


def test_find_direct_alternative_already_direct_returns_none():
    """T22: Holding whose ISIN is already a direct plan returns None."""
    holding = _make_holding("HDFC Top 100 Fund Direct Growth", isin="INF123456789G")
    assert find_direct_alternative(holding, MASTER) is None


def test_find_direct_alternative_unknown_holding_returns_none():
    """T23: Holding with isin=None and no matching master entry returns None."""
    holding = _make_holding("Parag Parikh Conservative Hybrid XYZ123", isin=None)
    assert find_direct_alternative(holding, MASTER) is None


def test_find_direct_alternative_different_amc_returns_none():
    """T24: SBI regular holding where the only direct match belongs to HDFC returns None."""
    # SBI Top 100 Regular → strips to 'SBI Top 100 Fund' → search finds SBI Top 100 Regular
    # (is_direct=False) and possibly HDFC Direct (amc='HDFC' ≠ 'SBI') → neither qualifies.
    holding = _make_holding("SBI Top 100 Fund Regular Growth", isin="INF987654322G")
    assert find_direct_alternative(holding, MASTER) is None


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import traceback

    tests = [v for k, v in globals().items() if k.startswith("test_")]
    passed = 0
    failed = 0

    for test_fn in tests:
        try:
            test_fn()
            print(f"  PASS  {test_fn.__name__}")
            passed += 1
        except Exception:
            print(f"  FAIL  {test_fn.__name__}")
            traceback.print_exc()
            print()
            failed += 1

    print(f"\n{'=' * 40}")
    print(f"  {passed} passed, {failed} failed, {passed + failed} total")
    if failed:
        sys.exit(1)
