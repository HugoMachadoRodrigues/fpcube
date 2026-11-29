"""Task 3 revision analyses: where the gain of the field evidence comes from, precision-recall, calibration and
recall at a decision threshold chosen on the validation years.

LightGBM (same settings, samples and splits as fpcube.benchmark.run.task3) is fitted on the county inputs (current
USDM class, its 4-week change, season) alone, with the county statistics of 30-day PRISM rainfall only, with the
vegetation and radar evidence only (NDVI anomaly, NDMI, VV), and with both (the model of the paper). For a worsening
of the class four weeks ahead the script reports AUROC, average precision (AUPRC), the Brier score, the expected
calibration error, and precision and recall at the threshold that maximises F1 on the validation years.

python scripts/revision/task3_extra.py [--release v1.3]
"""
import argparse
import json
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from fpcube import config, provenance
from fpcube.benchmark import models as M
from fpcube.benchmark import tasks as T

ap = argparse.ArgumentParser()
ap.add_argument("--release", default="v1.3")
a = ap.parse_args()
rel = config.RELEASE / a.release
out = rel / "revision"
out.mkdir(exist_ok=True)

cube = T.observed_only(xr.open_zarr(rel / "cube.zarr")[["ndvi", "ndmi", "vv_db", "ppt_sum", "n_optical_obs"]].load())
fields = gpd.read_parquet(rel / "fields.parquet")
usdm = pd.read_parquet(config.RAW / "labels" / "usdm_county_weekly.parquet")
u = T.task3_samples(usdm, fields, cube)
bags = T.task3_bags(u, fields, cube)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    agg = np.stack([np.r_[np.nanmean(b, 0), np.nanpercentile(b, [10, 50, 90], 0).ravel()] for b in bags])
rain = [3, 7, 11, 15]                                  # feature 3 of the bag (rainfall): mean, p10, p50, p90
veg = [i for i in range(16) if i not in rain]
cov = T.county_covariates(u)
sp, d = u.split.to_numpy(), u.direction.to_numpy()
tr, va = sp == "train", sp == "val"
INPUTS = {"USDM only": cov, "USDM + rainfall": np.c_[cov, agg[:, rain]],
          "USDM + vegetation and radar": np.c_[cov, agg[:, veg]], "USDM + rainfall + vegetation and radar": np.c_[cov, agg]}
fits = {k: M.lgbm_fit(X[tr], d[tr], X[va], d[va], objective="multiclass", num_class=3, num_threads=8)
        for k, X in INPUTS.items()}
clim = T.transition_climatology(u[tr])


def ece(y, p, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def probs(name, mask):
    return clim(u[mask])[:, 2] if name == "transition climatology" else fits[name].predict(INPUTS[name][mask])[:, 2]


month = u.valid_start.dt.to_period("M").astype(str).to_numpy()
rows, curves, gains = [], [], []
for name in ["transition climatology", *INPUTS]:
    yv = d[va] == 2
    pv = probs(name, va)
    pr, rc, th = precision_recall_curve(yv, pv)
    f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-9)
    thr = float(th[np.nanargmax(f1)])
    for split in ("test", "test_spatial"):
        m = sp == split
        y, p = d[m] == 2, probs(name, m)
        hat = p >= thr
        cl1, cl2 = u.county_fips.to_numpy()[m], month[m]
        lo, hi = M.pigeonhole_bootstrap(lambda w: average_precision_score(y, p, sample_weight=w), cl1, cl2, B=300)
        rows.append({"split": split, "model": name, "n": int(m.sum()), "base_rate_worse": float(y.mean()),
                     "auroc_worse": float(roc_auc_score(y, p)), "auprc_worse": float(average_precision_score(y, p)),
                     "auprc_lo": lo, "auprc_hi": hi, "brier_worse": float(np.mean((p - y) ** 2)),
                     "ece_worse": ece(y.astype(float), p), "threshold_from_val": thr,
                     "precision_at_thr": float(y[hat].mean()) if hat.any() else np.nan,
                     "recall_at_thr": float(hat[y].mean()), "flagged_share": float(hat.mean())})
        if split == "test":
            pr_t, rc_t, _ = precision_recall_curve(y, p)
            curves.append(pd.DataFrame({"model": name, "precision": pr_t, "recall": rc_t}))
for split in ("test", "test_spatial"):                 # paired gains in AUROC (worsening)
    m = sp == split
    y = d[m] == 2
    cl1, cl2 = u.county_fips.to_numpy()[m], month[m]
    P = {k: fits[k].predict(X[m])[:, 2] for k, X in INPUTS.items()}
    for a_, b_ in [("USDM + rainfall", "USDM only"), ("USDM + vegetation and radar", "USDM only"),
                   ("USDM + rainfall + vegetation and radar", "USDM + rainfall")]:
        f = lambda w: roc_auc_score(y, P[a_], sample_weight=w) - roc_auc_score(y, P[b_], sample_weight=w)
        lo, hi = M.pigeonhole_bootstrap(f, cl1, cl2, B=300)
        gains.append({"split": split, "model": a_, "minus": b_, "auroc_gain": float(f(None)), "lo": lo, "hi": hi})
pd.DataFrame(rows).to_csv(out / "task3_extra.csv", index=False)
pd.DataFrame(gains).to_csv(out / "task3_gain_sources.csv", index=False)
pd.concat(curves).to_csv(out / "task3_pr_curves.csv", index=False)
json.dump({"code": provenance.info()}, open(out / "task3_extra_info.json", "w"), indent=1, default=str)
print(pd.DataFrame(rows).round(3).to_string(index=False))
print(pd.DataFrame(gains).round(3).to_string(index=False))
