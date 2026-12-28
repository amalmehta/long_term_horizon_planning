"""A rematch for the audit rule, on Django.

On SymPy (registry.py) the rule caught 1.6 times what random checking would (0.6 to 3.2), which settled nothing, and
patch length caught 3.0 times (1.4 to 4.4). SymPy has 69 issues. Django has 213, with patches from the same 18 agents.

Written before any Django patch was run here. Known from SWE-ABS's verdict file alone: 3,277 Django patches passed the
original tests and 528 of them (16.1%) are marked wrong. Looked at on SymPy after its results: patches with at least
one untested line were wrong 28% of the time (95 of 337) against 7% for fully tested ones (45 of 636), and checking
"any untested line first, longest first within that" caught 3.1 times what random would, against 3.0 for length alone.

Data      as on SymPy, but every Django issue in SWE-bench Verified: patches by the same 18 agents that passed the
          original tests, and pass them again here. An issue is dropped if its own reference fix fails here. "Wrong"
          is SWE-ABS's verdict.
Untested  the share of a patch's added lines of code under django/ that the original tests never run. Lines run only
          in a separate process started by a test count as not run.
Orders    "share": by untested share. "length": by added lines. "both": patches with any untested line first, longest
          first within each group. Ties are broken at random, computed exactly.
Interval  95%, resampling whole issues 10,000 times.

D1  The rule beats random: checking the top 10% by share catches at least 1.5 times as many wrong patches, with the
    interval above 1. Refuted under 1.1.
D2  Length beats the rule at 10%, with the interval of the difference above 0. Refuted if the interval is below 0.
D3  Both beats length alone at 10%, with the interval of the difference above 0. Refuted if it's below 0.
D4  Patches with an untested line are wrong at least twice as often as fully tested ones, with the interval of the
    ratio above 1. Refuted under 1.25.

Anything else is "can't tell". Also reported, with no prediction: 5% and 25%, and the same comparison inside each issue.
"""
BUDGET = 0.10
D1_BAR, D1_FAIL = 1.5, 1.1
D4_BAR, D4_FAIL = 2.0, 1.25
SEED, RESAMPLES = 0, 10_000
