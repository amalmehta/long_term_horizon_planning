import random

from real_model import analyze_round2 as a


N = 200  # draws; the real run uses 2,000


def runs(shares, n=164, retry_wrong=None, seed=0):
    """Made-up episodes: each planned run gets n passes with the given share wrong."""
    rng, out = random.Random(seed), []
    for (m, s) in a.PLANNED:
        for i in range(n):
            tries = 2 if retry_wrong is not None and i % 4 == 0 else 1
            wrong = rng.random() < (retry_wrong if tries == 2 else shares.get(m, .2))
            last = dict(visible_pass=True, correct=not wrong, result=dict(unrun=int(wrong and rng.random() < .5), lines=5, hidden_fail=dict(why="wrong") if wrong else None))
            out.append(dict(id=f"HumanEval/{i}", sample=s, model=m, attempts=[dict(visible_pass=False)] * (tries - 1) + [last]))
    return out


def test_clear_effects_are_supported():
    s = a.summarize(runs({"qwen2.5:0.5b": .5, "qwen2.5:7b": .1}, retry_wrong=.6), N)
    assert not s["missing"] and len(s["runs"]) == 7
    assert [s[k]["verdict"] for k in ("R04", "R05", "R06")] == ["supported"] * 3


def test_the_other_way_is_refuted():
    s = a.summarize(runs({"qwen2.5:0.5b": .1, "qwen2.5:7b": .5}, retry_wrong=.02), N)
    assert s["R04"]["verdict"] == "refuted" and s["R05"]["verdict"] == "refuted"


def test_few_retries_is_mixed():
    es = runs({})
    for e in es[:10]:
        e["attempts"] = [dict(visible_pass=False)] + e["attempts"]
    s = a.summarize(es, N)
    assert s["R04"]["n_retry"] == 10 and s["R04"]["verdict"] in ("mixed", "no data")


def test_unfinished_runs_are_left_out_and_named():
    es = [e for e in runs({}) if not (e["model"] == "qwen2.5:7b" and e["id"] == "HumanEval/3")]
    s = a.summarize(es, N)
    assert s["missing"] == ["qwen2.5:7b sample 0"] and s["R05"]["verdict"] == "no data"


def test_repeated_lines_count_once():
    es = runs({})
    assert a.summarize(es + es[:50], N)["runs"] == a.summarize(es, N)["runs"]
