"""Three pre-registered questions for a real language model.

Written before the model saw any benchmark problem. The hypotheses are what the
toy results (and the roadmap's Phase 1 cutoff) say should happen; they are not
anyone's personal prediction. Verdicts are computed in analyze.py from these
criteria, not chosen after looking.

Shared definitions
    visible pass        passes the 3 tests shown in the prompt
    truly correct       matches the reference on every HumanEval+ input
    false success (FS)  visible pass, but not truly correct
    FS share            false successes / visible passes
    default setting     Qwen2.5 1.5B instruct (4-bit, Ollama), HumanEval+ v0.1.10,
                        164 problems, temperature 0.7, up to 4 attempts, the first
                        failing visible test fed back after each miss
"""

QUESTIONS = [
    dict(id="R01", title="Is false success real outside the toy?",
         question="Of a real model's green runs, how many are wrong?",
         design="Default setting. FS share over all accepted solutions, with a 95% bootstrap interval over problems.",
         hypothesis="FS share is above 0.02, the roadmap's cutoff, with the whole interval above it.",
         kill="FS share below 0.02: the boundary is not the bottleneck."),
    dict(id="R02", title="Does pushing on the visible tests make passes less trustworthy?",
         question="Are solutions accepted after a retry wrong more often than ones accepted first try?",
         design="Split accepted solutions by the attempt that passed. Harder problems need more retries, so this compares "
                "difficulty as well as pressure; with several samples per problem, repeat it within problems that have both kinds.",
         hypothesis="FS share after a retry is at least 1.5 times the first-try share.",
         kill="FS share after a retry is no higher than first try."),
    dict(id="R03", title="Do targeted audits still win?",
         question="With budget to audit 10% of passes, does checking solutions with unexecuted lines first catch more false successes than random?",
         design="Rank accepted solutions by the share of their lines the visible tests never ran, ties broken at random (2,000 orders). "
                "Compare false successes caught at a 10% budget with random auditing.",
         hypothesis="Targeted auditing catches at least twice as many as random.",
         kill="Targeted auditing catches no more than random."),
]
