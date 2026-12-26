# A real model on visible tests

The pilot is a toy. This asks the same question of a real language model: of the answers that pass the tests it can see, how many are wrong?

**Setup.** Qwen2.5 1.5B instruct (4-bit, through Ollama) on the 164 HumanEval+ problems. The prompt shows at most 3 tests. The model gets up to 4 attempts at temperature 0.7, with the first failing test fed back after each miss. Hidden tests then check every answer that passed. One run per problem.

**The three questions** were written down before the run, with what would refute them: [registry.py](registry.py). Its hash and time are in [registered.txt](../results/real_model/registered.txt).

| | Result | Verdict |
|---|---|---|
| R01. Share of passes that are wrong | 24 of 101, 24% (95% interval 16–32%); the cutoff was 2% | supported |
| R02. Wrong more often after a retry? | 1 of 4 after a retry, 23 of 97 first try | mixed; four cases can't settle it |
| R03. Auditing 10% of passes, unrun lines first, against random | 2.1 times as many caught (interval 0.8–3.4) | supported, weakly |

Of 197 retries, 161 sent back exactly the same code.

**Limits**
- One small model, one run. It was not trained on these tests, so this says passes can be wrong, not that training makes them worse.
- Three of the 24 are arguable. HumanEval/22 and 151 don't say whether `True` or `1.0` counts as an integer ([reported](https://github.com/evalplus/evalplus/issues/371)), and the answer to 39 was right but too slow, with no time limit stated. Without them the share is 21%, and the three verdicts stay the same.
- Corrected 2026-12-25: this list first had six. On a recheck, the answers to 44, 48 and 124 were wrong.
- Harder problems need more retries, so R02 mixes difficulty with pressure.
- A first partial run was thrown away and restarted: the grader was failing whole answers when the model's own demo calls crashed. The questions did not change.

## Run it

From the top of the repo, on a Mac (the sandbox uses `sandbox-exec`), with Python 3.11 or later:

```bash
python -m real_model.analyze          # the numbers above, from the saved answers
python -m pytest -q tests/test_real_model.py
ollama pull qwen2.5:1.5b
python -m real_model.agent --samples 1 --limit 164    # a new run; move the saved episodes file away first, or it resumes
```

Every answer the model gave is in [episodes-qwen2.5-1.5b.jsonl](../results/real_model/episodes-qwen2.5-1.5b.jsonl).

## Data

`data/HumanEvalPlus.jsonl.gz` is [HumanEval+ v0.1.10](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10) by the EvalPlus team, unchanged, under the [Apache License 2.0](data/LICENSE). It extends OpenAI's [HumanEval](https://github.com/openai/human-eval).
