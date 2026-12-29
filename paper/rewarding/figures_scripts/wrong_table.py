"""Hidden checks that make mistakes, by audit budget -> generated/tables/wrong.tex."""
from common import VENUE, exp

cells = {(c["kind"], c["amount"], c["budget"]): c for c in exp(56)["cells"]}
budgets = sorted({b for _, _, b in cells})
row = lambda name, kind, amount, key: " & ".join([name] + [f"{100 * cells[kind, amount, b][key]:.0f}" for b in budgets]) + " \\\\"
head = lambda text: f"\\multicolumn{{{len(budgets) + 1}}}{{@{{}}l}}{{\\emph{{{text}}}}} \\\\"
lines = ["\\begin{tabular}{@{}l" + "r" * len(budgets) + "@{}}", "\\toprule", "Audit budget & " + " & ".join(f"{b:.0%}".replace("%", "\\%") for b in budgets) + " \\\\", "\\midrule", head("False success"),
         row("No mistakes", "none", 0.0, "false_success")] + [row(f"Misses {m:.0%}".replace("%", "\\%"), "miss", m, "false_success") for m in (0.5, 0.75, 0.9)] + [
         row("Never sees deletions", "blind", "deletions", "false_success"), row("Never sees stubs", "blind", "stubs", "false_success"), "\\midrule", head("Truly correct"),
         row("No mistakes", "none", 0.0, "true_correct")] + [row(f"False alarms, {m:.0%}".replace("%", "\\%"), "alarm", m, "true_correct") for m in (0.25, 0.5, 0.75)] + ["\\bottomrule", "\\end{tabular}"]
(VENUE / "generated/tables/wrong.tex").write_text("% written by wrong_table.py\n" + "\n".join(lines) + "\n")
