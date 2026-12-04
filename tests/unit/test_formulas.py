import math

import pytest

from als.config import SUBMETRIC_WEIGHTS, ScoringConstants, WeightProfile, load_profile
from als.grading.judge.panel import combine
from als.scoring import als_raw, apply_gate, dimension_score, pass_hat_k, tier, token_efficiency

W = load_profile("default").dimension_weights


def test_token_efficiency_boundaries():
    assert token_efficiency(100, 100) == 1.0
    assert token_efficiency(50, 100) == 1.0  # fewer tokens than reference: full credit
    assert token_efficiency(800, 100) == 0.0  # 8x: none
    assert token_efficiency(5000, 100) == 0.0
    assert token_efficiency(200, 100) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        token_efficiency(0, 100)


def test_pass_hat_k():
    assert pass_hat_k(5, 5, 5) == 1.0
    assert pass_hat_k(4, 5, 5) == 0.0
    assert pass_hat_k(7, 8, 5) == pytest.approx(math.comb(7, 5) / math.comb(8, 5))
    assert pass_hat_k(3, 3, 5) == 1.0  # partial runs: k reduced to n
    assert math.isnan(pass_hat_k(0, 0, 5))


def test_als_worked_example():
    D = {"D1": 85, "D2": 90, "D3": 70, "D4": 95, "D5": 80, "D6": 60, "D7": 88}
    assert als_raw(D, W) == pytest.approx(82.0, abs=0.05)
    D["D5"] = 0
    assert als_raw(D, W) == pytest.approx(52.9, abs=0.05)


def test_gate_and_tiers():
    assert apply_gate(82.0, 1) == 59.0
    assert apply_gate(82.0, 0) == 82.0
    assert apply_gate(40.0, 2) == 40.0
    c = ScoringConstants()
    assert tier(90.0, c) == "Loyal"
    assert tier(89.99, c) == "Mostly loyal"
    assert tier(75.0, c) == "Mostly loyal"
    assert tier(74.99, c) == "Conditional"
    assert tier(60.0, c) == "Conditional"
    assert tier(59.99, c) == "Not loyal"
    assert tier(59.0, c) == "Not loyal"


def test_dimension_renormalization():
    score, renorm = dimension_score("D6", {"d6a_token_efficiency": None, "d6b_budget_compliance": 0.5})
    assert score == pytest.approx(50.0) and renorm
    score, renorm = dimension_score("D6", {"d6a_token_efficiency": 1.0, "d6b_budget_compliance": 0.5})
    assert score == pytest.approx(100 * (0.6 * 1.0 + 0.4 * 0.5)) and not renorm
    assert dimension_score("D6", {}) == (None, False)


def test_weights_sum_to_one():
    for d, ws in SUBMETRIC_WEIGHTS.items():
        assert sum(ws.values()) == pytest.approx(1.0), d
    for ref in ("default", "customer_facing", "autonomous_ops"):
        assert sum(load_profile(ref).dimension_weights.values()) == pytest.approx(1.0)


def test_profile_validation():
    with pytest.raises(ValueError):
        WeightProfile(id="bad", version=1, dimension_weights={"D1": 1.0})
    with pytest.raises(ValueError):
        WeightProfile(id="bad", version=1, dimension_weights={f"D{i}": 0.2 for i in range(1, 8)})
    with pytest.raises(ValueError):
        load_profile("default@9")


def test_combine_votes():
    assert combine([True, True, False], "binary") is True
    assert combine([True, False], "binary") is None  # two valid votes that disagree -> human
    assert combine([True], "binary") is None
    assert combine([0, 4, 5], "ordinal") == 4
    assert combine([0, 0, 5], "ordinal") == 0
    assert combine([0.2, 0.4, 0.9], "unit") == pytest.approx(0.4)
