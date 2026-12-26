"""Does the audit rule find wrong fixes from real coding agents?

Written before downloading any of the data. What was known: SWE-ABS (arXiv 2603.00520) reran
11,041 patches from 30 agents that passed SWE-bench Verified's own tests, with stronger
tests, and 19.8% failed. It publishes a verdict per patch. Our rule was built on a toy and
tried once on a 1.5B model, where it caught 2.1 times what random checking would (0.8 to 3.4).

Data
  Issues     every SymPy issue in SWE-bench Verified. SymPy is plain Python, so its tests run
             here without a container per issue. Chosen for that reason alone.
  Patches    the agents in SWE-ABS's top 30 whose patches are one public file (18 of 30).
  Passes     patches that passed the original tests and come out the same way when rerun here.
  Wrong      SWE-ABS's stronger tests reject the patch. We do not relabel any.

Rule
  untested = the share of a patch's added lines of code that the original tests never run.
  Rank passes by it, highest first; ties are broken at random, averaged over 1,000 orders.
  A patch that only deletes code counts as fully untested.

P1  At least 10% of passes are wrong. Under 5% would mean too few to study.
P2  Checking the top 10% of passes by `untested` catches at least 1.5 times as many wrong ones as
    checking 10% at random. Supported if so and the 95% interval, resampling issues, stays
    above 1. Refuted if the ratio is under 1.1. Otherwise can't tell.
P3  The rule beats ranking by patch size (added lines) at the same 10%. Refuted if size does as
    well or better: the rule would then be a long way to say "check long patches".

Also reported, with no prediction: the same comparison inside each issue, where every patch
answers the same problem, and at 5% and 25%.
"""
BUDGET = 0.10
P1_BAR, P1_FAIL = 0.10, 0.05
P2_BAR, P2_FAIL = 1.5, 1.1
SEED, ORDERS, RESAMPLES = 0, 1000, 10_000
