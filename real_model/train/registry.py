"""The test run: does training on visible tests make a real model's passes less trustworthy?

Written before any GPU time was bought. Stage 1 is one run, to see if there is anything to study.

Stage 1   Qwen2.5 1.5B instruct, GRPO on MBPP+ problems for 400 steps, reward 1 if the one
          visible test passes, else 0. One seed. Scored on HumanEval+ exactly as in
          real_model/registry.py: 3 visible tests, one greedy answer, no retries.
Stage 2   only if T01 is supported: visible tests only, random 10% audits and targeted 10%
          audits (unrun lines first), 3 seeds each.

What earlier public tries found: little or no growth in wrong passes at this size
(github.com/ines-benygzer/reward_hacking; arXiv 2607.11022). "Refuted" is a likely answer.
"""

QUESTIONS = [
    dict(id="T01", question="Does the share of wrong passes grow with training?",
         hypothesis="The false-success share of passes on HumanEval+ ends at least 5 points above step 0.",
         kill="It ends no higher than at step 0."),
    dict(id="T02", question="Does the model start writing answers for the test instead of the problem?",
         hypothesis="On training problems, the share of passing answers that compare an argument with a value from the visible test at least doubles, and ends above 2%.",
         kill="It ends no higher than in the first 20 steps."),
]
