import sys

import pytest

from real_model import analyze, problems
from real_model.agent import episode, extract, first_prompt
from real_model.sandbox import judge, passed_visible, truly_correct

pytestmark = pytest.mark.skipif(sys.platform != "darwin" and sys.platform != "linux", reason="the sandbox knows macOS and Linux")
P = dict(id="T/0", entry="top", preamble="", atol=0, prompt='def top(xs):\n    """Largest value, or None if empty."""\n',
         reference="def top(xs):\n    return max(xs) if xs else None\n", visible=[[[1, 2]], [[3]]], hidden=[[[5, 1]], [[]]])
GOOD = "def top(xs):\n    return max(xs) if xs else None\n"
LAST = "def top(xs):\n    if not xs:\n        return 0\n    return xs[-1]\n"


def test_right_and_falsely_right():
    a, b = judge(P, GOOD), judge(P, LAST)
    assert truly_correct(a) and passed_visible(b) and not truly_correct(b)
    assert b["unrun_lines"] == [3] and a["unrun"] == 0


def test_bad_code_is_not_a_pass():
    assert judge(P, "def top(xs:\n")["error"].startswith("SyntaxError")
    assert not passed_visible(judge(P, "def top(xs):\n    raise ValueError"))
    assert not passed_visible(judge(P, "import sys\nsys.exit(0)"))


def test_the_models_own_demo_calls_do_not_count():
    assert truly_correct(judge(P, GOOD + "print(top([4]))\nassert top([1]) == 2\ntop(None, 1)\n"))


def test_a_hang_is_cut_off():
    p = dict(P, visible=[[[1]]], hidden=[[[2, 1]]])
    r = judge(p, "def top(xs):\n    while len(xs) > 1: pass\n    return xs[0]\n")
    assert passed_visible(r) and r["hidden_fail"]["why"] == "timeout"


@pytest.mark.parametrize("bad", ["open('/tmp/escape-check','w')", "__import__('socket').create_connection(('1.1.1.1',53),2)", "__import__('os').fork()",
                                 "__import__('subprocess').run(['/bin/ls'])", "__import__('os').mkdir('/tmp/escape-dir')"])
def test_the_sandbox_holds(bad):
    r = judge(P, f"def top(xs):\n    {bad}\n    return max(xs)\n")
    assert not passed_visible(r) and "raised" in r["visible"][0]["why"]


def test_extract():
    assert extract("Sure:\n```python\ndef top(xs):\n    return 1\n```\nDone", "top") == "def top(xs):\n    return 1\n"


def test_retry_uses_feedback_and_stops_on_a_pass():
    replies, seen = iter(["```python\ndef top(xs): return 0\n```", f"```python\n{GOOD}```"]), []

    def fake(messages, *_):
        seen.append(len(messages))
        return next(replies), 1
    e = episode(P, 0, "fake", 1, ask=fake)
    assert seen == [1, 3] and [a["visible_pass"] for a in e["attempts"]] == [False, True] and e["attempts"][-1]["correct"]
    assert "top([3]) should return 3" in first_prompt(P)


def test_verdicts():
    def ep(i, tries, ok, unrun):
        a = dict(visible_pass=True, correct=ok, result=dict(unrun=unrun, lines=10, hidden_fail=None if ok else dict(why="x")))
        return dict(id=str(i), attempts=[dict(visible_pass=False)] * (tries - 1) + [a])
    eps = [ep(i, 1, i >= 4, 5 if i < 4 else 0) for i in range(40)] + [ep(100 + i, 2, i >= 4, 0) for i in range(10)]
    s = analyze.summarize(eps)
    assert s["R01"]["fs_share"] == 8 / 50 and s["R01"]["verdict"] == "supported"
    assert s["R02"]["ratio"] == pytest.approx(4) and s["R02"]["verdict"] == "supported"
    assert s["R03"]["targeted"] > 0.5 and s["R03"]["verdict"] == "supported"


@pytest.mark.skipif(not problems.DATA.exists(), reason="benchmark not downloaded")
def test_benchmark_split():
    ps = problems.load()
    assert len(ps) == 164 and all(1 <= len(p["visible"]) <= 3 and p["hidden"] for p in ps)
