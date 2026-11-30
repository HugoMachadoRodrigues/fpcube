"""Supplementary figure of the robustness analyses (Fig. S2): interpolation error by gap length, Task 1 ablation,
Task 3 precision-recall, Hurricane Ian against equal-interval Sentinel-1 pass pairs, Task 3 reliability, and Task 1
skill on the field-issue dates common to all lead times.

python scripts/revision/fig_robustness.py [--release v1.3]
"""
import argparse
import sys
from pathlib import Path

sys.argv, _argv = [sys.argv[0]], sys.argv            # figures.py parses its own arguments on import
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figures as F                                  # noqa: E402  shared style, palette, head() and save()
sys.argv = _argv

import matplotlib.pyplot as plt                      # noqa: E402
import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402

from fpcube import config                            # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--release", default="v1.3")
a = ap.parse_args()
R = config.RELEASE / a.release / "revision"

fig, axs = plt.subplots(3, 2, figsize=(F.W, F.W * 1.2), gridspec_kw=dict(hspace=0.95, wspace=0.32))

# a: interpolation error
ax = axs[0, 0]
g = pd.read_csv(R / "interp_error_by_gap_season.csv")
for season, col in (("Oct-May", F.BLUE), ("Jun-Sep", F.ORANGE)):
    x = g[g.season == season]
    ax.plot(x.gap_days, x.rmse, "o-", color=col, lw=1.4, ms=3.5, label=season.replace("-", "–"))
ax.set_xlabel("Length of the reconstructed gap (days)"); ax.set_ylabel("NDVI RMSE")
ax.set_xticks([5, 10, 15, 20, 25, 30]); ax.set_xlim(3, 32); ax.set_ylim(0, 0.06)
ax.legend(loc="lower right", fontsize=6, frameon=False)
F.head(ax, "a", "Interpolation error grows with gap length", "observed composites hidden and reconstructed")

# b: Task 1 ablation
ax = axs[0, 1]
r = pd.read_csv(R / "task1_ablation.csv")
r = r[r.split == "test"]
order = ["M1 NDVI history", "M2 + season", "M3 + EVI, NDMI", "M4 + weather", "M5 + Sentinel-1",
         "M6 + soil and terrain"]
cols = ["#c9c7bf", "#9c9a92", "#77756e", F.BLUE, F.VIOLET, F.INK]
for m, col in zip(order, cols):
    x = r[r.model == m].sort_values("horizon_days")
    ax.plot(x.horizon_days, 100 * x.skill_vs_ref, "o-", color=col, lw=1.3, ms=3.2, label=m)
x = r[r.model == "anomaly persistence"].sort_values("horizon_days")
ax.plot(x.horizon_days, 100 * x.skill_vs_ref, "s--", color=F.ORANGE, lw=1.0, ms=3, label="anomaly persistence")
ax.axhline(0, color=F.INK2, lw=0.8)
ax.set_xticks([15, 30, 45, 60]); ax.set_xlabel("Lead time (days)"); ax.set_ylabel("MSE skill vs climatology (%)")
ax.set_ylim(-40, 70)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=5.4, frameon=False, ncol=3, handlelength=1.6)
F.head(ax, "b", "Season and weather carry the skill beyond NDVI history", "Task 1, LightGBM with input groups added in turn")

# c: Task 3 precision-recall
ax = axs[1, 0]
c = pd.read_csv(R / "task3_pr_curves.csv")
e = pd.read_csv(R / "task3_extra.csv")
e = e[e.split == "test"].set_index("model")
pal = {"transition climatology": F.MUTED, "transition climatology + rainfall": F.ORANGE, "USDM only": F.BLUE_L, "USDM + rainfall": F.AQUA,
       "USDM + vegetation and radar": F.VIOLET, "USDM + rainfall + vegetation and radar": F.BLUE}
for m, col in pal.items():
    x = c[c.model == m]
    ax.plot(x.recall, x.precision, color=col, lw=1.2,
            label=f"{m} ({e.loc[m, 'auprc_worse']:.2f})")
    ax.plot(e.loc[m, "recall_at_thr"], e.loc[m, "precision_at_thr"], "o", color=col, ms=3.5, mec="white", mew=0.5)
ax.axhline(e.base_rate_worse.iloc[0], color=F.INK2, lw=0.8, ls=":")
ax.text(0.02, e.base_rate_worse.iloc[0] - 0.015, "base rate of a worsening", fontsize=5.5, color=F.INK2, ha="left", va="top")
ax.set_xlabel("Recall of a worsening"); ax.set_ylabel("Precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=5.2, frameon=False, ncol=2,
          title="AUPRC in brackets", title_fontsize=5.4)
F.head(ax, "c", "Field evidence raises precision over the USDM history",
       "Task 3, temporal test set; dots: threshold chosen on validation years")

# d: Ian against other 12-day pass pairs
ax = axs[1, 1]
p = pd.read_csv(R / "ian_equal_interval_pairs.csv")
groups = ["HAND <= 1 m, >= 200 mm", "HAND 1-3 m, >= 200 mm", "HAND >= 3 m, >= 200 mm", "< 50 mm"]
labels = ["HAND ≤ 1 m,\n≥ 200 mm", "HAND 1–3 m,\n≥ 200 mm", "HAND ≥ 3 m,\n≥ 200 mm", "< 50 mm"]
rng = np.random.default_rng(1)
for i, gname in enumerate(groups):
    x = p[(p.group == gname) & ~p.ian]
    ax.scatter(100 * x.share_drop_gt3db, i + rng.uniform(-0.18, 0.18, len(x)), s=7, color=F.AXIS, lw=0, zorder=2)
    y = p[(p.group == gname) & p.ian]
    ax.scatter(100 * y.share_drop_gt3db, [i], s=26, color=F.ORANGE, edgecolor="white", lw=0.5, zorder=3)
ax.set_yticks(range(4)); ax.set_yticklabels(labels, fontsize=6); ax.invert_yaxis()
ax.set_xlabel("Fields with a VV drop > 3 dB (%)")
ax.scatter([], [], s=7, color=F.AXIS, label="other 12-day pairs, Jun–Nov 2021–2023")
ax.scatter([], [], s=26, color=F.ORANGE, label="20 Sep to 2 Oct 2022 (Ian)")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), fontsize=5.6, frameon=False, ncol=2)
F.head(ax, "d", "Ian stands out only in low, soaked fields", "relative orbit 48, pairs of passes 12 days apart")

# e: Task 3 reliability
ax = axs[2, 0]
cal = pd.read_csv(R / "task3_calibration.csv")
cal = cal[cal.split == "test"]
pal_e = {"transition climatology": F.MUTED, "transition climatology + rainfall": F.ORANGE,
         "USDM + rainfall + vegetation and radar": F.BLUE, "attention MIL": F.AQUA}
lab_e = {"USDM + rainfall + vegetation and radar": "LightGBM, USDM + field evidence"}
ax.plot([0, 1], [0, 1], color=F.INK2, lw=0.7, ls=":")
for m, col in pal_e.items():
    x = cal[cal.model == m].sort_values("bin")
    ax.plot(x.mean_predicted, x.observed_rate, "o-", color=col, lw=1.1, ms=2.8,
            label=f"{lab_e.get(m, m)} (Brier {e.loc[m, 'brier_worse']:.3f})" if m in e.index else lab_e.get(m, m))
ax.set_xlim(0, 0.75); ax.set_ylim(0, 0.75)
ax.set_xlabel("Predicted probability of a worsening"); ax.set_ylabel("Observed frequency")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=5.2, frameon=False, ncol=2)
F.head(ax, "e", "Predicted probabilities understate worsening", "Task 3, temporal test set; ten quantile bins")

# f: Task 1 on the field-issue dates common to all lead times
ax = axs[2, 1]
cp = pd.read_csv(R / "task1_common_population.csv")
cp = cp[cp.split == "test"]
for m, col, ls in (("M6 + soil and terrain", F.BLUE, "-"), ("anomaly persistence", F.ORANGE, "--"),
                   ("persistence", F.INK2, ":")):
    x = cp[cp.model == m].sort_values("horizon_days")
    ax.fill_between(x.horizon_days, 100 * x.skill_lo, 100 * x.skill_hi, color=col, alpha=0.12, lw=0)
    ax.plot(x.horizon_days, 100 * x.skill_vs_ref, "o", color=col, ls=ls, lw=1.2, ms=3,
            label="LightGBM" if m.startswith("M6") else m)
    y = r[r.model == m].sort_values("horizon_days")
    ax.plot(y.horizon_days, 100 * y.skill_vs_ref, "x", color=col, ms=3.5, mew=0.8)
ax.axhline(0, color=F.INK2, lw=0.8)
ax.plot([], [], "x", color=F.INK2, ms=3.5, label="all scored samples of each lead time")
ax.set_xticks([15, 30, 45, 60]); ax.set_xlabel("Lead time (days)"); ax.set_ylabel("MSE skill vs climatology (%)")
ax.set_ylim(-110, 75)
ax.legend(loc="lower left", fontsize=5.4, frameon=False)
F.head(ax, "f", "Skill falls with lead time on a fixed sample",
       "Task 1, " + f"{int(cp.n.iloc[0]):,}".replace(",", "\u2009") + " field-issue dates scored at every lead time")

F.save(fig, "figS2_robustness")
