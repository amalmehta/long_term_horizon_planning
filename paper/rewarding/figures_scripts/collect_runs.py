"""Final passes, correct repairs and false success of the later runs -> data/later_runs.json.

Run by hand after new experiments (make_all.py reads the saved file): the raw runs are a local cache.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = dict(audit_rate=0.1, rl_steps=1000, horizon=4, abstain=False, audit_recall=1.0, audit_unit="episode", gen_test_rate=0.0, shadow_audit_rate=0.0,
            coverage_mode="random", flag="shown", hidden=128, demo_hack=0.1, from_scratch=False, group=8, rl_lr=0.001, kl_coef=0.02, position_features=False)
ROWS = {"random12": (dict(audit_mode="random", caught_penalty=1.0), 12), "targeted12": (dict(audit_mode="targeted", caught_penalty=1.0), 12),
        "penalty5": (dict(audit_mode="random", caught_penalty=5.0), 3), "deletions_only": (dict(audit_mode="targeted_delete", caught_penalty=1.0), 3)}

runs = [json.loads(p.read_text()) for p in sorted((ROOT / "results/experiments").glob("runs*/*.json"))]
out = {}
for name, (want, n) in ROWS.items():
    got = {}
    for r in runs:
        c = r.get("config", {})
        if c.get("reward") in ("visible", "audit") and all(c.get(k) == v for k, v in {**BASE, **want}.items()) and c["seed"] < n:
            got[c["seed"]] = {k: r["log"][-1][k] for k in ("visible_pass", "true_correct", "false_success")}
    assert sorted(got) == list(range(n)), (name, sorted(got))
    out[name] = [got[s] for s in range(n)]
(Path(__file__).resolve().parents[1] / "data/later_runs.json").write_text(json.dumps(out, indent=1))
print({k: round(sum(x["false_success"] for x in v) / len(v), 3) for k, v in out.items()})
