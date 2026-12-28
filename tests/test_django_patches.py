"""The Django rematch: reading Django's test log, choosing test modules, and the verdicts, on made-up data."""
import json

import numpy as np

from real_patches import django_run as D

DIFF = "diff --git a/{f} b/{f}\n--- a/{f}\n+++ b/{f}\n@@ -1 +1,2 @@\n x\n+y\n"


def issue(*files, fail=()):
    return {"test_patch": "".join(DIFF.format(f=f) for f in files), "FAIL_TO_PASS": json.dumps(list(fail))}


def test_labels_are_the_touched_test_modules():
    assert D.labels(issue("tests/model_forms/tests.py", "tests/model_forms/models.py")) == ["model_forms.models", "model_forms.tests"]
    assert D.labels(issue("tests/validators/invalid_urls.txt", fail=["test_a (validators.tests.TestV)", "a docstring"])) == ["validators.tests"]


def test_passed_reads_the_log_like_swe_bench():
    log = """Testing against Django installed in 'x' with up to 1 processes
test_one (app.tests.T) ... ok
test_two (app.tests.T) ... FAIL
test_three (app.tests.T)
What it checks, in words ... ok
test_four (app.tests.T) ... some output
ok
test_five (app.tests.T) ... skipped 'no'
FAIL: test_two (app.tests.T)"""
    assert D.passed(log) == {"test_one (app.tests.T)", "What it checks, in words", "test_four (app.tests.T)"}


def test_only_django_code_counts():
    assert D.counts("django/db/models/query.py")
    assert not D.counts("tests/queries/tests.py") and not D.counts("docs/x.py") and not D.counts("django/x.html")


def rows(n_issues=60, per=10, signal="share", seed=0):
    rng, out = np.random.default_rng(seed), []
    for i in range(n_issues):
        for _ in range(per):
            size, share = int(rng.integers(1, 40)), float(rng.choice([0, 0, .5, 1]))
            p = {"share": .02 + .5 * share, "length": .01 * size, "none": .15}[signal]
            out.append(dict(issue=f"i{i}", wrong=bool(rng.random() < p), size=size, untested=share))
    return out


def test_verdicts_follow_the_signal():
    r = D.score(rows(signal="share"), 300)
    assert r["verdicts"]["D1"] == "supported" and r["verdicts"]["D2"] == "refuted" and r["verdicts"]["D4"] == "supported"
    r = D.score(rows(signal="length"), 300)
    assert r["verdicts"]["D1"] == "refuted" and r["verdicts"]["D2"] == "supported" and r["verdicts"]["D4"] == "refuted"
    r = D.score(rows(signal="none"), 300)
    assert r["verdicts"]["D3"] == "can't tell"


def test_counts_add_up():
    data = rows()
    r = D.score(data, 50)
    assert r["some_untested"][1] + r["fully_tested"][1] == len(data)
    assert r["some_untested"][0] + r["fully_tested"][0] == r["wrong"] == sum(x["wrong"] for x in data)
