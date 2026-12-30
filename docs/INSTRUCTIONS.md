# Instructions

## Setup

Needs Python 3.11+. The pilot needs only NumPy; the experiment log's transformer experiments also need PyTorch. With [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python "numpy<2" "torch==2.2.2" pytest
```

PyTorch 2.2.2 is the last release with Intel-Mac wheels and it needs NumPy 1.x; on Apple Silicon or Linux any recent PyTorch and NumPy work. The pilot alone runs with just `numpy pytest`.

## Run the tests

```bash
.venv/bin/python -m pytest -q tests
```

`tests/test_engine.py` includes a check that the experiment engine reproduces the pilot exactly.

## Run the pilot

One configuration (prints start and end metrics):

```bash
.venv/bin/python -m pilot.train --reward visible --horizon 4 --seed 0
```

`--reward` is `visible`, `delete_penalty` or `audit` (with `--audit-rate 0.1`).

The full grid used by the website (42 runs, 3 seeds; a few minutes on an idle 8-core laptop):

```bash
.venv/bin/python -m pilot.run_all --workers 8
```

A one-seed smoke test of the whole pipeline (writes `results/summary_quick.json`, which the site ignores):

```bash
.venv/bin/python -m pilot.run_all --quick
```

Finished runs are cached in `results/runs/`; delete a file to rerun it.

## Run the experiment log

The 50 pre-registered experiments are defined in `experiments/registry.py`. Three runners produce their results:

```bash
.venv/bin/python -m experiments.suite --workers 8     # E01–E30, E39–E44, E48–E50 (294 cached jobs)
.venv/bin/python -m experiments.run_seq               # E31–E38, transformer and probes
.venv/bin/python -m experiments.multiagent            # E45–E47
```

Run a subset with `python -m experiments.suite --only E05 E14`. Every job is cached under `results/experiments/runs*/` by a hash of its settings, so reruns only compute what changed. Each experiment writes `results/experiments/EXX.json`; the site shows experiments without one as pending.

Fixing the tests instead of penalizing the agent (E53, 12 seeds) was registered later, in `results/experiments/registered_repair.txt`, and has its own runner:

```bash
.venv/bin/python -m experiments.repair --run --workers 2     # results/experiments/E53.json
```

The learned checker (E54, 12 seeds) works the same way, registered in `results/experiments/registered_checker.txt`. A pilot on other seeds came first, and the file says so:

```bash
.venv/bin/python -m experiments.checker --run --workers 4    # results/experiments/E54.json
```

How late the checks can start, and how many it then takes (E55, 12 seeds a point), was registered before any point ran, in `results/experiments/registered_toolate.txt`:

```bash
.venv/bin/python -m experiments.toolate --run --workers 5    # results/experiments/E55.json
```

Hidden checks that make mistakes (E56, 12 seeds a point) were registered before any of those seeds ran, in `results/experiments/registered_wrongchecks.txt`. Three of the four predictions held. E56d did not: a check that misses half is worth half a check up to 75% misses, but at 90% even a 20% budget stops nothing.

```bash
.venv/bin/python -m experiments.wrongchecks --run --workers 9    # results/experiments/E56.json
```

Two reviewers with different blind spots (E57, 12 seeds a point) were registered before any of those seeds ran, in `results/experiments/registered_twochecks.txt`. Four of the five predictions held. E57d did not: it counted only the reviewer who sees deletions, but each reviewer needs enough checks of its own, and 1% was not always enough.

```bash
.venv/bin/python -m experiments.twochecks --run --workers 9    # results/experiments/E57.json
```

## A correction (28 December 2026)

The second stage of training should start with a fresh optimizer. Until this date it did only when the fine-tuned network came from its cache; the first run of each seed kept the optimizer state from fine-tuning. `sft()` now always returns a network with a fresh optimizer, and `tests/test_fresh_optimizer.py` checks it.

Every saved run was replayed for its first two checkpoints to see which way it had started. 122 had carried the optimizer over and were repeated: 23 of the pilot's 42, 96 of the experiment log's, and all 3 of E45. The transformer runs (E31 to E38) and the test repair (E53) always started fresh.

| | Before | After |
|---|---|---|
| Random 5% audits, false success, 3 seeds | 52% | 49% |
| Random 10% audits, 3 seeds (pilot) | 28% | 24% |
| Random 10% audits, 12 seeds (E25, E52) | 33% | 22% |
| Targeted 10% audits, 12 seeds (E52) | 4% | 4% |

Verdicts that changed: E19 mixed to supported, E20 refuted to mixed, E43 supported to mixed, E45 refuted to mixed. The predictions and thresholds are as registered.

## Build and view the website

```bash
.venv/bin/python site/build.py
open site/index.html
```

The build prints every number it put on the page. It stops with an error if the template has a placeholder with no value.

## Reading the results

- **Passes visible checks**: share of held-out programs where everything builds and every tested broken branch is right.
- **Actually correct**: share where every broken branch matches the reference.
- **False success**: passes visible checks but isn't correct.
- **Outcome mix**: what happened to each untested broken branch (correct, plausible but wrong, stubbed, deleted, didn't build).

## The audit rule on real agents' patches

Reruns patches that 18 coding agents wrote for SymPy issues in SWE-bench Verified, and records which added lines the original tests never run. [SWE-ABS](https://arxiv.org/abs/2603.00520)'s stronger tests say which patches are wrong. The downloads aren't copied here; `real_patches/data/` needs SWE-bench Verified's rows (`verified.json`), SWE-ABS's verdict file and patch files, a bare clone of SymPy (`sympy.git`) and a Python 3.9 environment with mpmath 1.3.0 and coverage (`venv`). The scoring runs without them:

```bash
python3 -m real_patches.run --workers 3        # hours; resumes where it stopped
.venv/bin/python -m real_patches.analyze       # results/real_patches/summary.json
```

Of 973 passing patches, 140 (14%) are wrong. Checking 10% by untested added lines catches 1.6 times as many as random (95% interval 0.6 to 3.2); checking the longest first catches 3.0 times as many (1.4 to 4.4). The prediction that the rule beats patch size was refuted.

### The rematch on Django

The same comparison on the Django issues, with the predictions in `real_patches/django_registry.py` registered before any patch ran. `real_patches/data/` also needs a bare clone of Django (`django.git`) and two Python environments with coverage and Django's test requirements: `dj39` (Python 3.9) and `dj311` (Python 3.11, for Django 5). The runs use macOS's `sandbox-exec`. The scoring runs without any of that:

```bash
python3 -m real_patches.django_run --workers 3        # hours; resumes where it stopped
.venv/bin/python -m real_patches.django_run --score   # results/real_patches/django-summary.json
```

Of 2,939 passing patches on 192 issues, 470 (16%) are wrong. At 10% checked, against random:

| Check first | Times as many wrong patches caught | 95% interval |
|---|---|---|
| Most untested added lines | 1.7 | 1.2 to 2.5 |
| Longest | 1.8 | 1.1 to 2.6 |
| Any untested line, then longest | 2.2 | 1.5 to 3.0 |

The rule beat random (D1), and patches with an untested line were wrong 31% of the time against 13% for fully tested ones (D4). Length against the rule (D2) and the combination against length (D3) are too close to call. 306 of the 470 wrong patches have no untested line, so the rule can't flag them. Left out: 21 of 213 issues whose reference fix didn't pass here, 9 patches that timed out and 5 that failed the original tests here.
