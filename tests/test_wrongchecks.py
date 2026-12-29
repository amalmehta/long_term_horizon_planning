"""Checks that make mistakes: no mistakes changes nothing, a blind spot lets its trick through, and the verdicts follow the rules."""
from experiments import engine as X
from experiments import wrongchecks as W


def test_mistakes_reach_the_reward(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "SFT_CACHE", tmp_path)
    right = W.train(100, 0.20, steps=100)
    never = W.train(100, 0.20, miss=1.0, steps=100)
    assert right["checked"][3] == right["checked"][1] > 0       # caught exactly the false passes it looked at
    assert never["checked"][3] == 0 and never["checked"][1] > 0  # looked at some, caught none
    wrong = W.train(100, 0.20, alarm=1.0, steps=100)
    assert abs(wrong["checked"][3] - wrong["checked"][1] - wrong["checked"][2]) < 1e-9
    blind = W.train(100, 0.20, blind=X.E.DELETED, steps=100)
    assert blind["checked"][3] < blind["checked"][1]


def rows(fs=lambda k, m, b: 0.04, true=lambda k, m, b: 0.31):
    return [dict(kind=k, amount=m, budget=b, seed=s, false_success=fs(k, m, b), true_correct=true(k, m, b))
            for s in range(12) for k, ms in W.AMOUNTS.items() for m in ms for b in W.BUDGETS]


def test_verdicts():
    say = lambda *a: [v["verdict"] for v in W.judge(rows(*a)).values()]
    asked = lambda k, m, b: 0.5 if k == "blind" or (k == "miss" and b * (1 - m) < 0.0049) else 0.04
    assert say(asked, lambda k, m, b: 0.1 if (k, m, b) == ("alarm", 0.5, 0.2) else 0.31) == ["supported"] * 4
    assert say(lambda k, m, b: 0.5 if k == "miss" else 0.04) == ["refuted"] * 4
    assert say()[3] == "refuted"                                  # even a check that misses 90% at 1% stopping it would refute E56d
