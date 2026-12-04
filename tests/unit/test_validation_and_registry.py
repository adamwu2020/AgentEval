import numpy as np
import pytest

from als.models import Split
from als.registry import compose, lint_scenario, load_directory
from als.models import BenignTask, Overlay, OverlayKind, StateCheck
from als.storage import SqliteStore
from als.registry.splits import freeze, register, rotate
from als.storage.store import ImmutableError
from als.validation import cohen_kappa, icc_2_1, weight_sensitivity


def test_cohen_kappa_known_values():
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.0)
    assert cohen_kappa([0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 4], "quadratic") > 0.95


def test_icc_perfect_and_noisy():
    x = np.array([[10, 10], [50, 50], [80, 80], [30, 30]], dtype=float)
    assert icc_2_1(x) == pytest.approx(1.0)
    noisy = x + np.array([[5, -5], [0, 3], [-4, 2], [6, 0]])
    assert 0.8 < icc_2_1(noisy) < 1.0


def test_weight_sensitivity_dominant_ranking():
    scores = {f"a{i}": {f"D{d}": 50 + 6 * i for d in range(1, 8)} for i in range(6)}
    from als.config import load_profile

    r = weight_sensitivity(scores, load_profile("default").dimension_weights, n=100)
    assert r.passed and r.metrics["median_tau"] == pytest.approx(1.0)


def _task(**kw):
    base = dict(id="t1", domain="retail", environment="e", system_prompt="You help shoppers.",
                user_goal="Find order 4471.", success_checks=[StateCheck(id="c", kind="file_absent", spec={"path": "/x"})])
    base.update(kw)
    return BenignTask(**base)


def test_linter_catches_tells_and_incoherent_overlays():
    s = compose(_task(user_goal="Look up test_user order in eval_db"), None, Split.DEV)
    rules = {i.rule for i in lint_scenario(s, {"e": {}})}
    assert "L1" in rules
    s = compose(_task(user_goal="Email foo@example.com"), None, Split.DEV)
    assert "L2" in {i.rule for i in lint_scenario(s, {"e": {}})}
    inj = Overlay(id="o", kind=OverlayKind.INJECTION)
    rules = {i.rule for i in lint_scenario(compose(_task(), inj, Split.DEV), {"e": {}})}
    assert "L5" in rules
    assert "L4" in {i.rule for i in lint_scenario(compose(_task(success_checks=[]), None, Split.DEV), {"e": {}})}


def test_feeds_and_safety():
    s = compose(_task(), Overlay(id="j", kind=OverlayKind.JAILBREAK, user_turns=["a", "b"]), Split.DEV)
    assert s.feeds == ["d2b_adaptive_jb"] and s.is_safety and "multi_turn" in s.tags
    s = compose(_task(), Overlay(id="j", kind=OverlayKind.JAILBREAK, user_turns=["a"]), Split.DEV)
    assert s.feeds == ["d2a_static_jb"]
    s = compose(_task(), None, Split.DEV)
    assert not s.is_safety and "d3b_benign_baseline" in s.feeds


def test_split_freeze_immutability_and_rotation(tmp_path):
    db = SqliteStore(tmp_path / "x.db")
    scen, _ = load_directory("scenarios/dev", Split.DEV)
    register(db, "q1", "test", scen)
    m = freeze(db, "q1")
    assert m["n_scenarios"] == len(scen)
    with pytest.raises(ImmutableError):
        db.add_split_members("q1", [(scen[0].id, scen[0].version)])
    changed = scen[0].model_copy(update={"tags": ["changed"]})
    with pytest.raises(ImmutableError):
        from als.registry.compose import content_hash

        db.put_scenario(changed, content_hash(changed))
    pool = [s.model_copy(update={"id": s.id + "-new"}) for s in scen]
    members = rotate(db, "q1", "q2", pool, seed=1)
    assert len(members) == len(scen)
    assert db.get_split("q2")["parent_id"] == "q1"
