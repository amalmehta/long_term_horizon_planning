"""Two reviewers: each has its own blind spot, sharing notes reaches both, and the verdicts follow the registered rules."""
import numpy as np

from experiments import engine as X
from experiments import twochecks as W


def test_a_reviewer_never_sees_its_own_trick():
    out = np.array([[[X.E.DELETED, 0]], [[X.E.STUBBED, 0]], [[X.E.PLAUSIBLE, 0]]])
    cov, lies, look = np.zeros((3, 1, 2), bool), np.ones(3, bool), np.arange(3)
    said = lambda blind: W.Reviewer(blind, 3, 3, [1], 2).verdict(look, lies, out, cov).tolist()
    assert said("deletions") == [False, True, True] and said("stubs") == [True, False, True] and said(None) == [True] * 3


def test_notes_reach_both_only_when_shared(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "SFT_CACHE", tmp_path)
    team, make = [], W.Reviewer
    monkeypatch.setattr(W, "Reviewer", lambda *a: team.append(make(*a)) or team[-1])
    W.train(100, 0.20, W.TEAMS["different"], 0.25, steps=50)
    W.train(100, 0.20, W.TEAMS["different"], 0.25, True, steps=50)
    assert [r.k for r in team] == [76, 26] * 2 and [r.kept for r in team] == [76 * 50, 26 * 50, 102 * 50, 102 * 50]


def rows(fs):
    return [dict(team=t, notes=n, split=s, budget=b, seed=k, false_success=fs(t, n, s, b)) for k in range(12) for t, n, s, b in W.POINTS]


def test_verdicts():
    say = lambda fs: [v["verdict"] for v in W.judge(rows(fs)).values()]
    asked = lambda t, n, s, b: 0.5 if t == "same" or s * b < 0.0051 or (n == "shared" and b < 0.1) else 0.04
    assert say(asked) == ["supported"] * 5
    assert say(lambda t, n, s, b: 0.04 if t == "same" or n == "shared" else 0.5) == ["refuted"] * 5
