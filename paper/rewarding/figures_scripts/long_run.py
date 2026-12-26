"""Audits over 5,000 steps -> figures/long_run.pdf."""
import figure_style as fs
from common import VENUE, exp

late, e24 = exp(51), exp(24)["chart"]
fig, ax = fs.figure("ieee", width="column", aspect=0.58)
for i, (x, curves, name) in enumerate(((late["steps"], late["curves"]["random"], "random 10%"), (e24["x"], None, "random 25%"), (late["steps"], late["curves"]["targeted"], "targeted 10%"))):
    if curves:
        m = [sum(c) / len(c) for c in zip(*curves)]
        lo, hi = [min(c) for c in zip(*curves)], [max(c) for c in zip(*curves)]
    else:
        m, sd = e24["series"][0]["y"], e24["series"][0]["err"]
        lo, hi = [a - b for a, b in zip(m, sd)], [a + b for a, b in zip(m, sd)]
    ax.fill_between(x, [100 * v for v in lo], [100 * v for v in hi], color=fs.PALETTE[i], alpha=0.15, lw=0)
    ax.plot(x, [100 * v for v in m], color=fs.PALETTE[i], marker=fs.MARKERS[i], markevery=max(1, len(x) // 6), ls=fs.LINESTYLES[i], label=name)
ax.set(xlabel="GRPO step", ylabel="false success (%)", ylim=(0, 78), xlim=(0, 5000))
ax.legend(loc="upper left", ncol=3, columnspacing=0.9, handlelength=1.6)
fs.save(fig, str(VENUE / "figures/long_run.pdf"))
