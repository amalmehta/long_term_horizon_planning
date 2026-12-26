"""Paths and loaders shared by the figure, table and value scripts."""
import json
import os
from pathlib import Path

import figure_style as fs

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
VENUE = Path(os.environ.get("VENUE_DIR", Path(__file__).resolve().parents[1] / "ieee-conf"))
fs.register_venue("ieee", 516.0, 252.0, fontsize=8)


def summary():
    return json.loads((ROOT / "results/summary.json").read_text())["runs"]


def pilot(label, horizon=4):
    return next(r for r in summary() if r["label"] == label and r["horizon"] == horizon)


def exp(i):
    return json.loads((ROOT / f"results/experiments/E{i:02d}.json").read_text())


def real(round_=1):
    return json.loads((ROOT / "results/real_model" / f"summary{'' if round_ == 1 else f'-round{round_}'}-qwen2.5-1.5b.json").read_text())
