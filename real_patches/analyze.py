"""Score the audit rule on the rerun patches, against the bars in registry.py.

    python3 -m real_patches.analyze        # writes results/real_patches/summary.json
"""
import json
from collections import Counter

import numpy as np

from real_patches import registry as R
from real_patches.run import OUT


def load(path=OUT):
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    rows = [r for r in rows if r["agent"] != "reference"]
    dropped = Counter()
    keep = []
    for r in rows:
        if "error" in r:
            dropped[r["error"].split(":")[0]] += 1
        elif not r["passes_here"]:
            dropped["fails the original tests here"] += 1
        elif not r["size"] and not r["deleted"]:
            dropped["adds and deletes no lines of code"] += 1
        else:
            r["untested"] = r["unrun"] / r["size"] if r["size"] else 1.0
            keep.append(r)
    return keep, dict(dropped), len(rows)


def caught(score, wrong, budget):
    """Expected wrong passes among the top `budget` share by score, ties broken at random (exact)."""
    k, n = int(round(budget * len(score))), 0.0
    for v in np.unique(score)[::-1]:
        tie = score == v
        take = min(k, int(tie.sum()))
        n += wrong[tie].mean() * take
        k -= take
        if not k:
            break
    return n


def lift(score, wrong, budget):
    """How many times more wrong passes than random checking at the same budget."""
    k = int(round(budget * len(score)))
    return caught(score, wrong, budget) / (k * wrong.mean()) if k and wrong.any() else float("nan")


def inside_issues(score, wrong, issue):
    """Chance that a wrong pass outranks a right one for the same issue; 0.5 is random."""
    won = pairs = 0
    for i in np.unique(issue):
        m = issue == i
        a, b = score[m & wrong], score[m & ~wrong]
        won += (a[:, None] > b).sum() + 0.5 * (a[:, None] == b).sum()
        pairs += len(a) * len(b)
    return won / pairs if pairs else float("nan"), int(pairs)


def summarise(rows):
    wrong = np.array([r["wrong"] for r in rows]); issue = np.array([r["issue"] for r in rows])
    s = {"untested": np.array([r["untested"] for r in rows], float), "size": np.array([r["size"] for r in rows], float)}
    where = [np.flatnonzero(issue == i) for i in np.unique(issue)]
    rng = np.random.default_rng(R.SEED)
    draws = {"wrong": [], "untested": [], "size": [], "difference": [], "inside_untested": [], "inside_size": []}
    for _ in range(R.RESAMPLES):
        pick = rng.integers(len(where), size=len(where))
        idx = np.concatenate([where[j] for j in pick])
        w = wrong[idx]
        a, b = (lift(s[k][idx], w, R.BUDGET) for k in ("untested", "size"))
        for k, v in zip(("wrong", "untested", "size", "difference"), (w.mean(), a, b, a - b)):
            draws[k].append(v)
    ci = lambda x: [float(v) for v in np.nanpercentile(x, [2.5, 97.5])]
    out = {"passes": len(rows), "issues": len(where), "wrong": int(wrong.sum()), "wrong_share": float(wrong.mean()), "wrong_share_ci": ci(draws["wrong"]),
           "checked": int(round(R.BUDGET * len(rows)))}
    for k in s:
        out[k] = {"lift": {str(b): float(lift(s[k], wrong, b)) for b in (0.05, 0.10, 0.25)}, "caught": float(caught(s[k], wrong, R.BUDGET)), "lift_ci": ci(draws[k]),
                  "inside_issues": inside_issues(s[k], wrong, issue)}
    out["random_caught"] = out["checked"] * out["wrong_share"]
    out["rule_minus_size_ci"] = ci(draws["difference"])
    out["fully_tested"] = {"passes": int((s["untested"] == 0).sum()), "wrong": int(wrong[s["untested"] == 0].sum())}
    a, b, w = out["untested"], out["size"], out["wrong_share"]
    x = a["lift"]["0.1"]
    out["verdicts"] = {
        "P1": "supported" if w >= R.P1_BAR else "refuted" if w < R.P1_FAIL else "can't tell",
        "P2": "supported" if x >= R.P2_BAR and a["lift_ci"][0] > 1 else "refuted" if x < R.P2_FAIL else "can't tell",
        "P3": "supported" if x > b["lift"]["0.1"] else "refuted"}
    return out


if __name__ == "__main__":
    rows, dropped, n = load()
    out = {"rerun": n, "dropped": dropped, **summarise(rows)}
    (OUT.parent / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
