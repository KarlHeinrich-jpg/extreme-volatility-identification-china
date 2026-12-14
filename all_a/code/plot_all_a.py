import sys, importlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

MAIN = Path("/Users/yilewang/workspace/10-projects/27-volatility-identification")
sys.path.insert(0, str(MAIN / "code"))
m = importlib.import_module("04_final_models")
m.PROC = MAIN / "all_a" / "data" / "processed"
m.OUT = MAIN / "all_a" / "output"

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 10,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})
C = {"calm": "#BDBDBD", "jump": "#D7191C", "diff": "#2C7BB6"}

states = m.load_states("cls")
px = pd.read_csv(MAIN / "all_a" / "data" / "raw" / "all_a.csv", parse_dates=["date"]).set_index("date")
px = px.loc["2015-06-01":"2026-11-18"]
pred = pd.read_csv(MAIN / "all_a" / "output" / "mc_predictions_cls.csv", parse_dates=["date"]).set_index("date")
pred = pred[pred.model == "lgbm"].sort_index()

def shade(ax, dates, cls, alpha=0.13):
    cls = cls.reindex(dates).fillna(-1).astype(int).values
    cur, start = -1, None
    for i, c in enumerate(cls):
        if c != cur:
            if cur in (1, 2) and start is not None:
                ax.axvspan(dates[start], dates[i - 1],
                           color=C["jump" if cur == 1 else "diff"], alpha=alpha, lw=0)
            start, cur = i, c
    if cur in (1, 2) and start is not None:
        ax.axvspan(dates[start], dates[-1],
                   color=C["jump" if cur == 1 else "diff"], alpha=alpha, lw=0)

fig, axes = plt.subplots(2, 1, figsize=(10.8, 7.0), dpi=300,
                         gridspec_kw={"height_ratios": [1.0, 1.05]})
ax = axes[0]
ax.plot(px.index, np.log(px["close"]), color="black", lw=0.9)
shade(ax, px.index, states["cls"])
ax.set_ylabel("Log Guozheng A index")
ax.set_xlim(px.index.min(), px.index.max())
ax.legend(handles=[Patch(facecolor=C["jump"], alpha=0.25, label="Jump stress"),
                   Patch(facecolor=C["diff"], alpha=0.25, label="Diffusion stress")],
          loc="upper left", frameon=False, fontsize=8)
ax.set_title("(a)", loc="left", fontsize=10, fontweight="bold")

ax = axes[1]
smooth = pred[["plgbm_0", "plgbm_1", "plgbm_2"]].rolling(3, min_periods=1).mean()
ax.stackplot(pred.index, smooth["plgbm_0"], smooth["plgbm_1"], smooth["plgbm_2"],
             colors=[C["calm"], C["jump"], C["diff"]], alpha=0.75,
             labels=["Calm", "Jump stress", "Diffusion stress"])
ax.plot(pred.index, smooth["plgbm_1"] + smooth["plgbm_2"], color="black",
        lw=1.0, ls="--", label="P(any stress), 3d MA")
ax.axhline(0.8, color="black", lw=0.7, ls=":")
ax.set_ylabel("State probability (3-day MA)")
ax.set_ylim(0, 1.02)
ax.set_xlim(pred.index.min(), pred.index.max())
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=4,
          frameon=False, fontsize=8)
ax.set_title("(b)", loc="left", fontsize=10, fontweight="bold")
fig.tight_layout()
fig.savefig(MAIN / "all_a" / "figures" / "all_a_timeline.png", bbox_inches="tight")
fig.savefig(MAIN / "all_a" / "figures" / "all_a_timeline.pdf", bbox_inches="tight")
print("saved", MAIN / "all_a" / "figures" / "all_a_timeline.png")
