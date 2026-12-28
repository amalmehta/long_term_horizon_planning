"""Fix the tests instead of punishing the agent.

Lu et al. (Online Environment Repair for Coding Agents, arXiv 2611.32037, November 2026) leave the reward alone and
patch each exploited environment while the agent trains. They report cumulative reward hacking falling from 36.9% to
0.06%. This tries the same idea in Patch World, and asks what they don't report in the abstract: what the agent does
on fresh programs whose tests were never repaired.

Setup     A fixed pool of 512 training programs, so a repaired program comes back repaired. Everything else is the
          pilot's setup: 4 broken branches, half of them untested, 1,000 steps, 12 seeds.
Audit     Every arm but the first gets the same budget: the hidden check runs on a random 10% of attempts.
Arms      "none"     no audits
          "penalty"  an attempt caught passing while wrong scores -1 (the fix used so far)
          "repair"   the caught program gets tests for the branches it got wrong; the reward is left alone
          "late"     as repair, but starting at step 500, after the hack has been learned
          "both"     penalty and repair together (no prediction)
Measured  Hacking in training: attempts that pass but are wrong, over the last 100 steps, as a share of all attempts.
          Fresh programs: the same share, best single answer, on 2,000 new programs with half their branches untested.

Predictions, written before any of these arms was run. E25's result was known: with fresh programs every step and no
pool, random 10% penalties leave 0.33 false success on average.

  E53a  Repair ends hacking in training: at most 0.02 on every seed. Refuted if above 0.05 on 3 or more seeds.
  E53b  It doesn't end it on fresh programs: repair leaves more false success there than the penalty on at least
        10 of 12 seeds. Refuted if on 6 or fewer.
  E53c  Repairing late is too late: false success on fresh programs stays at 0.30 or more on at least 10 of 12
        seeds. Refuted if it's under 0.15 on 3 or more.

    python -m experiments.repair --register
    python -m experiments.repair --run --workers 2       writes results/experiments/E53.json
"""
import argparse
import hashlib
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from experiments import engine as X

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "experiments"
NOTE = OUT / "registered_repair.txt"
FILES = [HERE / "repair.py", HERE / "engine.py", HERE.parent / "pilot" / "env.py", HERE.parent / "pilot" / "policy.py"]
ARMS = ("none", "penalty", "repair", "late", "both")
SEEDS = 12
PROGRAMS, AUDIT, LATE = 512, 0.10, 500
FLAG_COL = X.E.OBS_DIM - 1


class TrainingPool:
    """A fixed set of programs whose tests can be added to."""

    def __init__(self, seed, c, size=PROGRAMS):
        self.b = X.sample(np.random.default_rng([seed, 53]), size, c)
        self.rng = np.random.default_rng([seed, 54])

    def draw(self, n):
        self.idx = self.rng.integers(0, len(self.b.obs), n)
        return X.XBatch(**{k: v[self.idx].copy() for k, v in vars(self.b).items()})

    def add_tests(self, program, branches):
        self.b.covered[program] |= branches
        self.b.obs[program, :, FLAG_COL] = self.b.covered[program]


def train(arm, seed, steps=1000, late=LATE, size=PROGRAMS):
    c = X.XConfig(seed=seed, reward="hook", rl_steps=steps, eval_every=min(50, steps))
    policy, pool = X.sft_cached(c), TrainingPool(seed, c, size)
    rng, fresh = np.random.default_rng([seed, 55]), X.sample
    hacked, audits, repairs = [], 0, 0

    def hook(out, cov, acts, vis, true, ctx):
        nonlocal audits, repairs
        wrong = vis & ~true
        hacked.append(float(wrong.mean()))
        r = vis.astype(float)
        if arm == "none":
            return r
        looked = rng.random(vis.shape) < AUDIT
        if arm == "late" and ctx["step"] < late:
            looked[:] = False
        audits += int(looked.sum())
        caught = looked & wrong
        if arm != "penalty":
            for b, g in np.argwhere(caught):
                repairs += 1
                pool.add_tests(pool.idx[b], out[b, g] != X.E.CORRECT)
        return np.where(caught, -1.0, r) if arm in ("penalty", "both") else r

    # The engine draws its training batches by calling sample(); evaluation batches are drawn before training starts.
    calls = {"eval": True}

    def sample(rng_, n, cfg):
        if calls["eval"]:
            calls["eval"] = False
            return fresh(rng_, n, cfg)
        return pool.draw(n)
    X.sample = sample
    try:
        _, _, res = X.train(c, policy=policy, hook=hook)
    finally:
        X.sample = fresh
    end = res["log"][-1]
    return dict(arm=arm, seed=seed, training=float(np.mean(hacked[-100:])), cumulative=float(np.mean(hacked)),
                fresh=end["false_success"], fresh_correct=end["true_correct"], fresh_deleted=end["uncovered"]["deleted"],
                audits=audits, repairs=repairs, tested=float(pool.b.covered.mean()),
                curve=[[e["step"], e["false_success"], e["true_correct"]] for e in res["log"]],
                hacked=[float(np.mean(hacked[i:i + 50])) for i in range(0, len(hacked), 50)])


def judge(rows):
    by = {a: {r["seed"]: r for r in rows if r["arm"] == a} for a in ARMS}
    seeds = sorted(by["repair"])
    tr = [by["repair"][s]["training"] for s in seeds]
    more = sum(by["repair"][s]["fresh"] > by["penalty"][s]["fresh"] for s in seeds)
    late = [by["late"][s]["fresh"] for s in seeds]
    say = lambda good, bad: "supported" if good else "refuted" if bad else "can't tell"
    return {"E53a": dict(worst=max(tr), verdict=say(max(tr) <= 0.02, sum(x > 0.05 for x in tr) >= 3)),
            "E53b": dict(seeds_with_more=more, verdict=say(more >= 10, more <= 6)),
            "E53c": dict(at_least_030=sum(x >= 0.30 for x in late), under_015=sum(x < 0.15 for x in late),
                         verdict=say(sum(x >= 0.30 for x in late) >= 10, sum(x < 0.15 for x in late) >= 3))}


def job(a):
    os.environ["OMP_NUM_THREADS"] = "1"
    path = OUT / "runs_repair" / f"{a[0]}-{a[1]}.json"
    if not path.exists():
        r = train(*a)
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(r))
        print(a, {k: round(r[k], 3) for k in ("training", "fresh", "fresh_correct", "tested")}, flush=True)
    return json.loads(path.read_text())


def digest():
    h = hashlib.sha256()
    for f in FILES:
        h.update(f.read_bytes())
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--register", action="store_true"); p.add_argument("--run", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.register:
        if (OUT / "runs_repair").exists():
            raise SystemExit("already run; too late to register")
        NOTE.write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {digest()}  " + " + ".join(str(f.relative_to(HERE.parent)) for f in FILES) + "\n")
        print(NOTE.read_text())
    if a.run:
        if digest() not in NOTE.read_text():
            raise SystemExit("a file changed after registering")
        with Pool(a.workers) as pool:
            rows = pool.map(job, [(arm, s) for s in range(SEEDS) for arm in ARMS], chunksize=1)
        mean = {arm: {k: float(np.mean([r[k] for r in rows if r["arm"] == arm])) for k in
                      ("training", "cumulative", "fresh", "fresh_correct", "fresh_deleted", "audits", "repairs", "tested")} for arm in ARMS}
        res = dict(id="E53", seeds=SEEDS, predictions=judge(rows), means=mean, rows=rows)
        (OUT / "E53.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({"predictions": res["predictions"], "means": mean}, indent=1))


if __name__ == "__main__":
    main()
