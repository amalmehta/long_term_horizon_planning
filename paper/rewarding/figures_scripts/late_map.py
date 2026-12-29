"""When audits start against how many there are -> figures/late_map.pdf."""
import figure_style as fs
from common import VENUE, exp

cells = {(c["start"], c["budget"]): c for c in exp(55)["cells"]}
starts, budgets = sorted({s for s, _ in cells}), sorted({b for _, b in cells})
fig, ax = fs.figure("ieee", width="column", aspect=0.62)
grid = [[100 * cells[s, b]["false_success"] for s in starts] for b in budgets]
ax.pcolormesh(grid, cmap="Greys", vmin=0, vmax=85, edgecolors="white", linewidth=1.2)
works = [[cells[s, b]["stopped"] >= 10 for s in starts] for b in budgets]
for i, row in enumerate(grid):
    for j, v in enumerate(row):
        ax.text(j + 0.5, i + 0.5, f"{v:.0f}", ha="center", va="center", color="white" if v > 45 else "black", fontsize=7)
        line = dict(color=fs.PALETTE[0], lw=2, solid_capstyle="round", zorder=3)
        if i and works[i][j] != works[i - 1][j]:
            ax.plot([j, j + 1], [i, i], **line)
        if j and works[i][j] != works[i][j - 1]:
            ax.plot([j, j], [i, i + 1], **line)
ax.set_xticks([j + 0.5 for j in range(len(starts))], [f"{s:,}" for s in starts])
ax.set_yticks([i + 0.5 for i in range(len(budgets))], [f"{b:.0%}" for b in budgets])
ax.tick_params(length=0)
ax.spines[:].set_visible(False)
ax.set(xlabel="GRPO steps before audits start", ylabel="audit budget")
fs.save(fig, str(VENUE / "figures/late_map.pdf"))
