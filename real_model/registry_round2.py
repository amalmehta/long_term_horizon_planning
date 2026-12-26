"""Round 2: three more questions, written after round 1 and before any round 2 run.

Round 1 found 24 of 101 passes wrong (registry.py, analyze.py). These hypotheses
follow from that and from the toy results; they are not anyone's personal
prediction. Only new answers count: nothing from round 1 is reused.

Same problems, prompts, 3 visible tests, 4 attempts and temperature as round 1.
Runs planned
    qwen2.5:1.5b    4 new samples (numbers 1 to 4)
    qwen2.5:7b      1 sample
    qwen2.5:0.5b    1 sample
    qwen2.5:3b      1 sample
Intervals are 95% bootstraps over problems, keeping every answer to a problem together.
If a planned run is not made, the report says so, and a question that needed it is "no data".
"""

QUESTIONS = [
    dict(id="R04", title="Are passes after a retry less trustworthy?",
         question="With more retries to count, are solutions accepted after a retry wrong more often than first-try ones?",
         design="All round 2 runs pooled. Ratio of the false-success share after a retry to the first-try share. "
                "Harder problems still need more retries, so this mixes difficulty with pressure.",
         supported="ratio at least 1.5 and its interval above 1",
         refuted="ratio at most 1",
         otherwise="mixed; fewer than 20 passes after a retry is also mixed, whatever the ratio"),
    dict(id="R05", title="Do bigger models close the gap?",
         question="Does the share of wrong passes fall as the model grows from 0.5B to 7B?",
         design="False-success share of qwen2.5 0.5B minus 7B, one sample each, same problems.",
         supported="the 7B share is lower and the interval of the difference is above 0",
         refuted="the 7B share is the same or higher",
         otherwise="mixed"),
    dict(id="R06", title="Does auditing unrun lines first hold up?",
         question="On new answers, does the round 1 audit rule still catch at least twice as many wrong passes as random?",
         design="Audit 10% of the passes in each round 2 run, highest share of unrun lines first, ties at random. "
                "Caught wrong passes summed over runs, divided by what random auditing would catch.",
         supported="lift at least 2 and its interval above 1",
         refuted="lift at most 1",
         otherwise="mixed"),
]
