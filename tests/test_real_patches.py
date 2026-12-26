import numpy as np

from real_patches import analyze as A
from real_patches.run import added_lines, counts

DIFF = """diff --git a/sympy/core/a.py b/sympy/core/a.py
--- a/sympy/core/a.py
+++ b/sympy/core/a.py
@@ -1,3 +1,4 @@
 x = 1
-y = 2
+y = 3
+--- odd = 1
 z = 4
@@ -10,2 +11,1 @@ def f():
-    gone = 1
     kept = 2
diff --git a/new.py b/new.py
--- /dev/null
+++ b/new.py
@@ -0,0 +1,2 @@
+a
+b
"""


def test_added_lines_get_their_new_numbers():
    d = added_lines(DIFF)
    assert d["sympy/core/a.py"] == ([2, 3], 2)
    assert d["new.py"] == ([1, 2], 0)


def test_only_sympy_code_counts():
    assert counts("sympy/core/a.py")
    assert not counts("reproduce.py") and not counts("sympy/core/tests/test_a.py") and not counts("sympy/x.txt")


def test_ties_are_averaged():
    score, wrong = np.array([1., 0, 0, 0]), np.array([False, True, False, False])
    assert A.caught(score, wrong, 0.25) == 0
    assert np.isclose(A.caught(score, wrong, 0.5), 1 / 3)
    assert np.isclose(A.lift(np.zeros(4), wrong, 0.5), 1)


def test_perfect_rule_and_inside_an_issue():
    wrong = np.array([True] + [False] * 9)
    score = np.arange(10)[::-1].astype(float)
    assert np.isclose(A.lift(score, wrong, 0.1), 10)
    assert A.inside_issues(score, wrong, np.array(["a"] * 10)) == (1.0, 9)
