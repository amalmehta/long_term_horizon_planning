"""Details the plan in registry.py left open, fixed before any patch was run.

Known by now, from the verdict file alone: on SymPy, 976 patches by these 18 agents passed the original
tests and 143 of them (14.7%) are marked wrong. So P1 is close to settled. Nothing is known about `untested`.

Original tests   the names in FAIL_TO_PASS and PASS_TO_PASS, in the test files the issue's own test
                 patch touches, on Python 3.9 with mpmath 1.3.0. The agent's edits to those test files
                 are undone first, as SWE-bench does.
Same way here    every FAIL_TO_PASS test passes, and so does every PASS_TO_PASS test that passes
                 here with the reference fix. If the reference fix fails here, the issue is dropped.
Lines of code    added lines in .py files under sympy/, outside tests/ directories, that hold a statement
                 (coverage.py's definition). Scripts an agent left elsewhere in the repo do not count.
                 A patch with no such lines counts as fully untested if it deletes code, and is dropped if it does not.
Never run        by any of the original tests, and not by importing sympy.
Patch size       the number of those same added lines.
Resampling       whole issues, with replacement, 10,000 times.
"""
