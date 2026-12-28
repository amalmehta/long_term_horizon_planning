"""The second stage starts with a fresh optimizer, whether the first stage was just trained or loaded from its cache."""
import numpy as np

from experiments import engine as X, multiagent as M
from pilot import env as E, train as T


def _twice(get):
    new, saved = get(), get()
    for net in (new, saved):
        assert net.t == 0 and not any(m.any() for m in net.m.values()) and not any(v.any() for v in net.v.values())
    assert all(np.array_equal(new.params[k], saved.params[k]) for k in new.params)
    return new, saved


def test_pilot_trains_the_same_from_a_new_or_saved_start(tmp_path):
    c = T.RunConfig(sft_steps=30, rl_steps=20, eval_every=10, eval_size=300, reward="audit", audit_rate=0.1)
    _twice(lambda: T.sft_cached(c, E.EnvConfig(), tmp_path))
    first, again, uncached = T.run(c, tmp_path / "b")["log"], T.run(c, tmp_path / "b")["log"], T.run(c)["log"]
    assert first == again == uncached


def test_engine_trains_the_same_from_a_new_or_saved_start(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "SFT_CACHE", tmp_path)
    c = X.XConfig(sft_steps=30, rl_steps=20, eval_every=10, eval_size=300, reward="audit", audit_rate=0.1)
    first, again = X.train(c)[2]["log"], X.train(c)[2]["log"]
    assert first == again
    _twice(lambda: X.sft_cached(c))


def test_planner_executor_starts_fresh(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "RUN_DIR", tmp_path)
    monkeypatch.setattr(M, "sft_executor", lambda cfg, env, rng, full=M.sft_executor: full(M.MAConfig(sft_steps=20), env, rng))
    _twice(lambda: M.sft_executor_cached(M.MAConfig(), E.EnvConfig()))
