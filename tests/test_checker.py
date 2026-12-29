"""The learned checker: its gradient, what it's allowed to look at, and the verdicts."""
import numpy as np

from experiments import checker as C
from experiments import engine as X


def small():
    rng = np.random.default_rng(0)
    c = C.Checker(rng, 6)
    c.p["u"] = rng.normal(0, 1, C.WIDTH)
    return c, rng.random((5, 4, 6)), np.array([1.0, 0, 1, 1, 0]), np.array([1.0, 0, 0, 1, 0])


def test_the_gradient_is_the_slope_of_the_loss():
    c, x, passes, caught = small()
    def loss():
        z, _ = c.score(x, passes)
        return float(np.mean(np.log1p(np.exp(z)) - caught * z))
    before = {k: v.copy() for k, v in c.p.items()}
    c.learn(x, passes, caught)
    got = {k: m / 0.1 for k, m in c.m.items()}                          # Adam's first average is a tenth of the gradient
    c.p = before
    for k in c.p:
        i = np.unravel_index(np.argmax(np.abs(got[k])), got[k].shape)
        old = c.p[k][i]
        c.p[k][i] = old + 1e-6; up = loss()
        c.p[k][i] = old - 1e-6; down = loss()
        c.p[k][i] = old
        assert abs((up - down) / 2e-6 - got[k][i]) < 1e-6, k


def test_it_looks_the_right_number_of_times(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "SFT_CACHE", tmp_path)
    lessons = []
    real = C.Checker.learn
    monkeypatch.setattr(C.Checker, "learn", lambda self, x, p, y: (lessons.append(len(y)), real(self, x, p, y)))
    r = C.train("learned", 0.02, 100, late=50, steps=100)
    assert len(lessons) == 50 * C.LESSONS                               # nothing is learned before the checks start
    assert r["found"][0] == 0 and len(r["found"]) == 2
    a, b = C.train("random", 0.02, 100, late=50, steps=50), C.train("rule", 0.02, 100, late=50, steps=50)
    assert a["curve"] == b["curve"]                                     # and until then every way is the same run


def test_verdicts():
    def rows(early, late, rule, more, found):
        r = lambda way, budget, start, fs, s: dict(way=way, budget=budget, late=start, seed=s, false_success=fs, found=[found] * 2)
        return [x for s in range(12) for x in (r("learned", 0.01, 0, early, s), r("learned", 0.02, 500, late, s), r("rule", 0.02, 500, rule, s), r("learned", 0.10, 500, more, s))]
    assert [v["verdict"] for v in C.judge(rows(0.04, 0.3, 0.5, 0.04, 0.97)).values()] == ["supported"] * 4
    assert [v["verdict"] for v in C.judge(rows(0.2, 0.05, 0.04, 0.2, 0.97)).values()] == ["refuted"] * 4
