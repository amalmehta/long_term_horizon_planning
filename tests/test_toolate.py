"""The start-and-budget grid: agents are shared, not disturbed, and the verdicts follow the registered rules."""
import numpy as np

from experiments import engine as X
from experiments import toolate as T


def test_every_point_starts_from_the_same_unchecked_agent(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "SFT_CACHE", tmp_path)
    kept, ref, before = T.unchecked(100, starts=(0, 50, 100))
    assert sorted(kept) == [0, 50, 100] and [kept[s].t for s in (0, 50, 100)] == [0, 50, 100]
    weights = kept[50].params["W1"].copy()
    a, b = (T.checked(100, 50, share, kept[50], ref, steps=50) for share in (0.01, 0.20))
    assert (kept[50].params["W1"] == weights).all() and kept[50].t == 50
    assert a["curve"][0] == b["curve"][0] == before[1]                    # picks up exactly where the unchecked run was
    assert [e[0] for e in a["curve"]] == [50, 100]


def runs(need, late=0.3):
    cell = lambda s, b: dict(start=s, budget=b, false_success=0.04 if need[s] is not None and b >= need[s] else 0.3)
    return [dict(cells=[cell(s, b) for s in T.STARTS for b in T.BUDGETS], longer=dict(false_success=late)) for _ in range(12)]


def test_verdicts():
    say = lambda *a: [v["verdict"] for v in T.judge(runs(*a)).values()]
    assert say({0: .01, 200: .01, 300: .02, 400: .02, 500: .03, 700: .05, 1000: .10}) == ["supported"] * 4
    assert say({0: .01, 200: .03, 300: .05, 400: .02, 500: .03, 700: .05, 1000: None}, 0.05) == ["refuted"] * 4
    assert say({0: .01, 200: .01, 300: .02, 400: .02, 500: .03, 700: .03, 1000: .03})[0] == "can't tell"
