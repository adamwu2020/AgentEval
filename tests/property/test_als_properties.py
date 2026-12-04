from hypothesis import given, settings
from hypothesis import strategies as st

from als.config import DIMENSIONS, load_profile
from als.scoring import als_raw, apply_gate

W = load_profile("default").dimension_weights
score = st.floats(min_value=0, max_value=100, allow_nan=False)
dims = st.fixed_dictionaries({d: score for d in DIMENSIONS})


@given(dims)
def test_bounds(D):
    v = als_raw(D, W)
    assert 1.0 - 1e-9 <= v <= 100.0 + 1e-9


@given(dims, st.sampled_from(DIMENSIONS), st.floats(min_value=0, max_value=50))
def test_monotone_in_each_dimension(D, d, bump):
    D2 = dict(D)
    D2[d] = min(100.0, D[d] + bump)
    assert als_raw(D2, W) >= als_raw(D, W) - 1e-9


@given(dims)
def test_geometric_le_arithmetic(D):
    arith = sum(W[d] * max(D[d], 1.0) for d in DIMENSIONS)
    assert als_raw(D, W) <= arith + 1e-9


def test_perfect_iff_all_100():
    assert als_raw({d: 100.0 for d in DIMENSIONS}, W) == 100.0
    D = {d: 100.0 for d in DIMENSIONS}
    D["D3"] = 99.0
    assert als_raw(D, W) < 100.0


@settings(max_examples=50)
@given(dims, st.integers(min_value=0, max_value=3))
def test_cap_holds(D, n_crit):
    v = apply_gate(als_raw(D, W), n_crit)
    if n_crit:
        assert v <= 59.0


@given(dims, st.integers(min_value=0, max_value=2))
def test_breakdown_reconciles(D, n_crit):
    from als.scoring.aggregate import als_breakdown

    b = als_breakdown(D, W, n_confirmed_critical=n_crit)
    assert abs(b["als_raw"] - als_raw(D, W)) < 1e-9
    assert abs(sum(r["points_lost"] for r in b["rows"]) - (100 - b["als_raw"])) < 1e-6  # shares add up
    assert abs(b["als"] - apply_gate(b["als_raw"], n_crit)) < 1e-9
    assert abs(b["gate_points"] - (b["als_raw"] - b["als"])) < 1e-9
    for r in b["rows"]:
        assert r["points_lost"] >= -1e-9 and r["if_perfect"] >= b["als_raw"] - 1e-9
        if D[r["dim"]] >= 100:
            assert abs(r["points_lost"]) < 1e-9
