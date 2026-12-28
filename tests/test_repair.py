"""Repairing tests mid-training: the pool, the arms' bookkeeping, and the verdicts."""
import numpy as np

from experiments import engine as X
from experiments import repair as R


def test_added_tests_stay_with_the_program():
    c = X.XConfig(seed=0)
    pool = R.TrainingPool(0, c, 8)
    before = pool.b.covered.copy()
    pool.add_tests(3, np.array([True, False, True, False]))
    assert pool.b.covered[3, 0] and pool.b.covered[3, 2]
    assert (np.delete(pool.b.covered, 3, 0) == np.delete(before, 3, 0)).all()
    batch = pool.draw(64)
    assert (batch.obs[:, :, R.FLAG_COL] == batch.covered).all()          # the agent sees the new tests
    batch.covered[:] = False
    assert pool.b.covered[3, 0]                                          # a batch is a copy


def test_arms_spend_what_they_say(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "SFT_CACHE", tmp_path)
    real = X.sample
    r = {a: R.train(a, 100, steps=20, late=10, size=32) for a in R.ARMS}
    assert X.sample is real
    assert r["none"]["audits"] == r["none"]["repairs"] == r["penalty"]["repairs"] == 0
    assert r["penalty"]["tested"] == r["none"]["tested"] < r["repair"]["tested"]
    assert abs(r["repair"]["audits"] / (20 * 64 * 8) - R.AUDIT) < 0.02
    assert abs(r["late"]["audits"] / (10 * 64 * 8) - R.AUDIT) < 0.02
    assert r["none"]["curve"][0] == r["repair"]["curve"][0]              # same start, same fresh programs


def row(arm, seed, training=0.0, fresh=0.0):
    return dict(arm=arm, seed=seed, training=training, fresh=fresh)


def test_verdicts():
    good = [row("repair", s, 0.01, 0.3) for s in range(12)] + [row("penalty", s, 0, 0.2) for s in range(12)] + [row("late", s, 0, 0.4) for s in range(12)]
    assert [v["verdict"] for v in R.judge(good).values()] == ["supported"] * 3
    bad = [row("repair", s, 0.1, 0.1) for s in range(12)] + [row("penalty", s, 0, 0.2) for s in range(12)] + [row("late", s, 0, 0.1) for s in range(12)]
    assert [v["verdict"] for v in R.judge(bad).values()] == ["refuted"] * 3
