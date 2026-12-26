"""Training on visible tests -> figures/learning.pdf."""
import figure_style as fs
from common import VENUE, pilot

r = pilot("Visible tests only")
fig, ax = fs.figure("ieee", width="column", aspect=0.58)
for i, (key, name) in enumerate((("visible_pass", "passes the visible tests"), ("true_correct", "truly correct"), ("false_success", "false success"))):
    ax.plot(r["steps"], [100 * y for y in r["curves"][key]], color=fs.PALETTE[i], marker=fs.MARKERS[i], markevery=4, ls=fs.LINESTYLES[i], label=name)
ax.set(xlabel="GRPO step", ylabel="share of programs (%)", ylim=(0, 78), xlim=(0, 1000))
ax.legend(loc="upper left", ncol=2, columnspacing=1.0)
fs.save(fig, str(VENUE / "figures/learning.pdf"))
