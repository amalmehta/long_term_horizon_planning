"""Computes the round 2 verdicts from the saved episodes.   python -m real_model.analyze_round2"""
import json
import random

from real_model.agent import OUT
from real_model.analyze import ratio, rows, share, triage
from real_model.registry_round2 import QUESTIONS

SIZES = ["qwen2.5:0.5b", "qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:7b"]
PLANNED = {("qwen2.5:1.5b", s) for s in (1, 2, 3, 4)} | {(m, 0) for m in ("qwen2.5:7b", "qwen2.5:0.5b", "qwen2.5:3b")}
PROBLEMS = 164


def split(episodes):
    """Finished planned runs, as {(model, sample): rows}, and the runs that are missing or partial."""
    by = {}
    for e in episodes:
        by.setdefault((e["model"], e["sample"]), {})[e["id"]] = e  # a repeated line counts once
    done = {k: rows(list(v.values())) for k, v in by.items() if k in PLANNED and len(v) == PROBLEMS}
    return done, sorted(f"{m} sample {s}" for m, s in PLANNED - set(done))


def bootstrap(runs, stat, n=2000, seed=0):
    """95% interval over problems. A drawn problem brings its answers from every run."""
    rng = random.Random(seed)
    by = {k: {} for k in runs}
    for k, rs in runs.items():
        for r in rs:
            by[k].setdefault(r["id"], []).append(r)
    ids, vals = sorted({r["id"] for rs in runs.values() for r in rs}), []
    for _ in range(n):
        drawn = rng.choices(ids, k=len(ids))
        v = stat({k: [r for i in drawn for r in by[k].get(i, ())] for k in runs})
        if v is not None:
            vals.append(v)
    vals.sort()
    return [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]] if vals else None


def pooled_ratio(runs):
    return ratio([r for rs in runs.values() for r in rs])


def size_gap(runs):
    a, b = share(runs[("qwen2.5:0.5b", 0)]), share(runs[("qwen2.5:7b", 0)])
    return None if a is None or b is None else a - b


def lift(runs, orders=2000):
    """Wrong passes caught by the rule over those random audits would catch, both summed over runs."""
    hit = chance = 0.0
    for rs in runs.values():
        t, wrong = rs and triage(rs, orders=orders), sum(r["false"] for r in rs)
        if t:
            hit, chance = hit + t["targeted"] * wrong, chance + t["random"] * wrong
    return hit / chance if chance else None


def verdicts(runs, n=2000):
    out = {}
    if runs:
        q, ci = pooled_ratio(runs), bootstrap(runs, pooled_ratio, n)
        later = [r for rs in runs.values() for r in rs if r["tries"] > 1]
        first = [r for rs in runs.values() for r in rs if r["tries"] == 1]
        out["R04"] = dict(first_try=share(first), n_first=len(first), after_retry=share(later), n_retry=len(later), ratio=q, ci=ci,
                          verdict="no data" if q is None else "mixed" if len(later) < 20 else
                          "supported" if q >= 1.5 and ci[0] > 1 else "refuted" if q <= 1 else "mixed")
        x, ci = lift(runs, orders=n), bootstrap(runs, lambda r: lift(r, orders=10), n // 4)
        out["R06"] = dict(lift=x, ci=ci, verdict="no data" if x is None else "supported" if x >= 2 and ci[0] > 1 else "refuted" if x <= 1 else "mixed")
    ends = {k: runs[k] for k in (("qwen2.5:0.5b", 0), ("qwen2.5:7b", 0)) if k in runs}
    d = size_gap(ends) if len(ends) == 2 else None
    ci = bootstrap(ends, size_gap, n) if d is not None else None
    out["R05"] = dict(difference=d, ci=ci, verdict="no data" if d is None else "supported" if d > 0 and ci[0] > 0 else "refuted" if d <= 0 else "mixed")
    return dict(sorted(out.items()))


def summarize(episodes, n=2000):
    runs, missing = split(episodes)
    table = [dict(model=m, sample=s, passes=len(runs[m, s]), wrong=sum(r["false"] for r in runs[m, s]), wrong_share=share(runs[m, s]),
                  hidden_timeouts=sum(r["timeout"] for r in runs[m, s]))
             for m, s in sorted(runs, key=lambda k: (SIZES.index(k[0]), k[1]))]
    return dict(runs=table, missing=missing, **verdicts(runs, n), questions=QUESTIONS)


def main():
    files = sorted(OUT.glob("episodes-round2-*.jsonl"))
    s = summarize([json.loads(line) for f in files for line in f.open()])
    (OUT / "summary-round2.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k != "questions"}, indent=1))


if __name__ == "__main__":
    main()
