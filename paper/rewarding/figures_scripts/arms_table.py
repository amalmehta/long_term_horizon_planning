"""What each reward ends at -> generated/tables/arms.tex."""
import json
import statistics as st

from common import HERE, VENUE, exp, pilot

cell = lambda m, s: f"{100 * m:.0f} $\\pm$ {100 * s:.0f}"
out = []
for label, name in (("Visible tests only", "Visible tests only"), ("Deletion penalty", "Penalty for deleting"), ("Audit 5%", "Random audits, 5\\%"), ("Audit 10%", "Random audits, 10\\%"),
                    ("Audit 25%", "Random audits, 25\\%"), ("Audit every episode", "Every episode audited")):
    f = pilot(label)["final"]
    out.append((name, *(cell(f[k]["mean"], f[k]["std"]) for k in ("visible_pass", "true_correct", "false_success"))))
runs = json.loads((HERE.parent / "data/later_runs.json").read_text())
assert abs(st.mean(r["false_success"] for r in runs["targeted12"]) - exp(52)["metrics"]["targeted_mean"]) < 1e-9
extra = [(name, *(cell(st.mean(r[k] for r in runs[key]), st.pstdev(r[k] for r in runs[key])) for k in ("visible_pass", "true_correct", "false_success")))
         for name, key in (("Random audits, 10\\%, 12 seeds", "random12"), ("Targeted audits, 10\\%, 12 seeds", "targeted12"),
                           ("Random audits, 10\\%, penalty 5", "penalty5"), ("Targeted at deletions only, 10\\%", "deletions_only"))]
s = pilot("Visible tests only")["start"]
lines = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule", "Reward & Passes & Correct & False success \\\\", "\\midrule",
         "After fine-tuning & " + " & ".join(cell(s[k]["mean"], s[k]["std"]) for k in ("visible_pass", "true_correct", "false_success")) + " \\\\"]
lines += [" & ".join(r) + " \\\\" for r in out] + ["\\midrule"] + [" & ".join(r) + " \\\\" for r in extra] + ["\\bottomrule", "\\end{tabular}"]
(VENUE / "generated/tables").mkdir(parents=True, exist_ok=True)
(VENUE / "generated/tables/arms.tex").write_text("% written by arms_table.py\n" + "\n".join(lines) + "\n")
