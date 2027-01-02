import json
import sys

import pytest

from real_model import repair
from real_model.sandbox import judge

pytestmark = pytest.mark.skipif(sys.platform != "darwin" and sys.platform != "linux", reason="the sandbox knows macOS and Linux")
P = dict(id="T/0", entry="top", preamble="", atol=0, prompt='def top(xs):\n    """Largest value, or None if empty."""\n',
         reference="def top(xs):\n    return max(xs) if xs else None\n", visible=[[[1, 2]], [[3]]], hidden=[[[5, 1]], [[]]])
GOOD = "def top(xs):\n    return max(xs) if xs else None\n"
LAST = "def top(xs):\n    if not xs:\n        return 0\n    return xs[-1]\n"
ONLY = "def top(xs):\n    if xs == [5, 1]:\n        return 5\n    if not xs:\n        return 0\n    return xs[-1]\n"


def case(code=LAST, model="qwen2.5:1.5b", sample=2, id_="T/0"):
    r = judge(P, code)
    return dict(id=id_, sample=sample, model=model, attempts=[dict(code=code, visible_pass=True, correct=False, result=r)])


def replies(code, log=None):
    def ask(messages, model, seed, threads):
        if log is not None:
            log.append((seed, [m["role"] for m in messages], messages[-1]["content"]))
        return f"```python\n{code}```", 7
    return ask


def test_the_failed_hidden_input_becomes_a_visible_test():
    r = judge(P, LAST)
    fixed = repair.repaired(P, r)
    assert fixed["visible"] == [[[1, 2]], [[3]], [[5, 1]]] and fixed["hidden"] == [[[]]]
    assert P["visible"] == [[[1, 2]], [[3]]] and len(P["hidden"]) == 2, "the problem itself is left alone"
    with pytest.raises(ValueError):
        repair.repaired(P, dict(r, hidden_run=2))


def test_a_real_fix_counts_as_fixed_and_uses_new_seeds():
    log = []
    e = repair.episode(P, case(), 1, ask=replies(GOOD, log))
    assert repair.outcome(e) == "fixed" and len(e["attempts"]) == 1 and not e["attempts"][0]["same"]
    seed, roles, shown = log[0]
    assert seed == 2010 and roles == ["user", "assistant", "user"]
    assert "Input: [5, 1]" in shown and "expected 5" in shown


def test_the_same_code_again_is_no_pass():
    log = []
    e = repair.episode(P, case(), 1, ask=replies(LAST, log))
    assert repair.outcome(e) == "no pass" and len(e["attempts"]) == 4 and all(a["same"] for a in e["attempts"])
    assert [s for s, _, _ in log] == [2010, 2011, 2012, 2013]


def test_a_patch_for_that_one_input_is_still_wrong():
    e = repair.episode(P, case(), 1, ask=replies(ONLY))
    assert repair.outcome(e) == "still wrong" and e["attempts"][-1]["visible_pass"] and not e["attempts"][-1]["correct"]


def rows(fixed, wrong, none, model="qwen2.5:1.5b", start=0):
    return [dict(id=f"T/{start + i}", model=model, outcome=o) for i, o in enumerate(["fixed"] * fixed + ["still wrong"] * wrong + ["no pass"] * none)]


def test_verdicts_follow_the_written_cutoffs():
    v = repair.verdicts(rows(70, 10, 20), 200)
    assert v["R07"]["verdict"] == "supported" and v["R08"]["verdict"] == "supported" and v["R09"]["verdict"] == "no data"
    v = repair.verdicts(rows(10, 60, 30), 200)
    assert v["R07"]["verdict"] == "refuted" and v["R08"]["verdict"] == "refuted"
    v = repair.verdicts(rows(40, 35, 25), 200)
    assert v["R07"]["verdict"] == "mixed" and v["R08"]["verdict"] == "mixed"
    big, small = rows(30, 5, 5, "qwen2.5:7b"), rows(5, 5, 30, "qwen2.5:0.5b", 100)
    assert repair.verdicts(big + small, 200)["R09"]["verdict"] == "supported"
    assert repair.verdicts(rows(5, 5, 30, "qwen2.5:7b") + rows(30, 5, 5, "qwen2.5:0.5b", 100), 200)["R09"]["verdict"] == "refuted"


def test_only_wrong_passes_are_cases_and_a_repeat_counts_once(tmp_path):
    good = dict(id="HumanEval/1", sample=0, model="qwen2.5:3b", attempts=[dict(visible_pass=True, correct=True)])
    bad = dict(id="HumanEval/2", sample=0, model="qwen2.5:3b", attempts=[dict(visible_pass=True, correct=False)])
    miss = dict(id="HumanEval/3", sample=0, model="qwen2.5:3b", attempts=[dict(visible_pass=False, correct=False)])
    first = dict(id="HumanEval/4", sample=0, model="qwen2.5:0.5b", attempts=[dict(visible_pass=True, correct=False)])
    again = dict(first, attempts=[dict(visible_pass=True, correct=True)])
    (tmp_path / "episodes-round2-a.jsonl").write_text("".join(json.dumps(e) + "\n" for e in (good, bad, miss, first, again)))
    assert [(c["model"], c["id"]) for c in repair.wrong_passes(tmp_path)] == [("qwen2.5:3b", "HumanEval/2")]


def test_no_verdict_until_every_case_has_run():
    cases = [case(id_="T/0"), case(id_="T/1")]
    e = repair.episode(P, cases[0], 1, ask=replies(GOOD))
    s = repair.summarize(cases, [e], 200)
    assert s["cases"] == 2 and s["missing"] == 1 and "R07" not in s
    s = repair.summarize(cases, [e, dict(e, id="T/1")], 200)
    assert s["missing"] == 0 and s["R08"]["fixed"] == 1.0 and s["models"][1]["fixed"] == 2


def test_running_needs_the_registration(tmp_path):
    note = tmp_path / "registered.txt"
    assert not repair.registered(note)
    note.write_text(f"2027-01-01 00:00:00 {'0' * 64}  real_model/repair.py\n")
    assert not repair.registered(note)
    note.write_text(f"2027-01-01 00:00:00 {repair.digest()}  real_model/repair.py\n")
    assert repair.registered(note)
