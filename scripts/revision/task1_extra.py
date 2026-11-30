"""Task 1 revision analyses: anomaly-persistence baseline and an ablation of input groups for LightGBM.

Same samples, splits, training subsample and LightGBM settings as fpcube.benchmark.run.task1. Anomaly persistence
predicts C(target period) + (last observed NDVI - C(period of that observation)), with C the field's climatology of
observed NDVI (2016-2022). Ablation models add input groups in turn:
M1 NDVI history (+ horizon), M2 + season, M3 + other optical (EVI, NDMI), M4 + weather (rain, temperature, VPD),
M5 + Sentinel-1 (VV, VH), M6 + soil and terrain (= the full model of the paper).
Also reports the paired difference in skill between successive ablation models (two-way cluster bootstrap), the
scores on the field-issue dates common to all four horizons, an accounting of the samples by horizon, the scores
on the high-confidence fields only (tier A without flag_few_interior), and intervals from a bootstrap with 60-day
blocks of issue dates (two consecutive issue dates per block) instead of single issue dates.

python scripts/revision/task1_extra.py [--release v1.3]
"""
import argparse
import json
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

from fpcube import config, provenance
from fpcube.benchmark import models as M
from fpcube.benchmark import tasks as T
from fpcube.benchmark.run import subsample

ap = argparse.ArgumentParser()
ap.add_argument("--release", default="v1.3")
ap.add_argument("--max-train", type=int, default=2_000_000)
a = ap.parse_args()
rel = config.RELEASE / a.release
out = rel / "revision"
out.mkdir(exist_ok=True)
t0 = time.time()
log = lambda m: print(f"{(time.time() - t0) / 60:6.1f} min  {m}", flush=True)

ds = xr.open_zarr(rel / "cube.zarr")
cube = T.observed_only(ds[T.DYN + ["n_optical_obs"]].load())
fields = gpd.read_parquet(rel / "fields.parquet")
s = T.task1_samples(cube, fields)
tr = subsample(s[s.split == "train"], a.max_train)
va = subsample(s[s.split == "val"], a.max_train // 4)
Xtr, ytr = T.task1_features(cube, fields, tr)
Xva, yva = T.task1_features(cube, fields, va)
log(f"features ready: train {len(tr):,}, val {len(va):,}")

cols = list(Xtr.columns)
pick = lambda *prefixes: [c for c in cols if c.startswith(prefixes)]
G = {
    "M1_ndvi": pick("ndvi_l", "ndvi_mean", "n_ndvi_obs", "ndvi_last") + ["horizon"],
    "season": ["doy_sin", "doy_cos"],
    "optical": pick("evi_", "ndmi_"),
    "weather": pick("ppt_sum_", "tmean_mean_", "vpdmax_mean_"),
    "radar": pick("vv_db_", "vh_db_"),
    "static": [c for c in T.STATIC if c in cols],
}
MODELS, acc = {}, []
for name, grp in [("M1 NDVI history", "M1_ndvi"), ("M2 + season", "season"), ("M3 + EVI, NDMI", "optical"),
                  ("M4 + weather", "weather"), ("M5 + Sentinel-1", "radar"), ("M6 + soil and terrain", "static")]:
    acc = acc + G[grp]
    MODELS[name] = list(acc)
assert set(MODELS["M6 + soil and terrain"]) == set(cols), set(cols) - set(MODELS["M6 + soil and terrain"])

fits = {}
for name, c in MODELS.items():
    fits[name] = M.lgbm_fit(Xtr[c], ytr, Xva[c], yva, num_threads=8)
    log(f"{name}: {fits[name].best_iteration} rounds")

# climatology per field and period of year (observed composites, 2016-2022), as task1_climatology
nd = cube.ndvi.values
times = pd.DatetimeIndex(cube.time.values)
poy = np.asarray((times.day_of_year - 1) // config.COMPOSITE_DAYS)
train_cols = np.asarray(times.year <= 2022)
clim = np.full((nd.shape[0], poy.max() + 1), np.nan, np.float32)
with np.errstate(all="ignore"):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for p in range(poy.max() + 1):
            cc = np.nonzero(train_cols & (poy == p))[0]
            clim[:, p] = np.nanmean(nd[:, cc], axis=1)

def paired_gain(y, pa, pb, ref, cl1, cl2, B=500):
    """Skill(a) - skill(b) against ref with a two-way cluster bootstrap interval (cell sums, as regression_ci)."""
    ok = np.isfinite(y) & np.isfinite(pa) & np.isfinite(pb) & np.isfinite(ref)
    c = pd.DataFrame({"a": np.asarray(cl1)[ok], "b": np.asarray(cl2)[ok], "ea": (pa[ok] - y[ok]) ** 2,
                      "eb": (pb[ok] - y[ok]) ** 2, "r": (ref[ok] - y[ok]) ** 2}).groupby(["a", "b"], sort=False).sum()
    c = c.reset_index()
    Ea, Eb, R = c.ea.to_numpy(), c.eb.to_numpy(), c.r.to_numpy()
    f = lambda w: ((w * Eb).sum() - (w * Ea).sum()) / (w * R).sum()
    lo, hi = M.pigeonhole_bootstrap(f, c.a, c.b, B)
    return float(f(np.ones(len(c)))), lo, hi


county = fields.county.to_numpy()
rows, gains, common_rows, hc_rows, blk_rows = [], [], [], [], []
hc_field = ((fields.tier == "A") & ~fields.flag_few_interior.astype(bool)).to_numpy()
order = list(MODELS)
for split in ("test", "test_spatial"):
    d = s[s.split == split]
    X, y = T.task1_features(cube, fields, d)
    f, t = d.f.to_numpy(), d.t.to_numpy()
    c_target = clim[f, poy[t + d.h.to_numpy() - 1]]
    last_t = t - (X.ndvi_last_age_days.to_numpy() // config.COMPOSITE_DAYS).astype(int)
    c_last = clim[f, poy[np.clip(last_t, 0, len(times) - 1)]]
    preds = {"persistence": X.ndvi_last.to_numpy(), "climatology": c_target,
             "anomaly persistence": c_target + (X.ndvi_last.to_numpy() - c_last)}
    for name, m in fits.items():
        preds[name] = m.predict(X[MODELS[name]], num_threads=8)
    common = np.isfinite(y) & np.all([np.isfinite(p) for p in preds.values()], axis=0)
    cl1, cl2 = county[f], t
    for h in T.HORIZONS:
        k = (d.h == h).to_numpy() & common
        for name, p in preds.items():
            r = M.regression_metrics(y[k], p[k], ref=c_target[k])
            r.update(M.regression_ci(y[k], p[k], c_target[k], cl1[k], cl2[k]))
            rows.append({"split": split, "horizon_days": 5 * h, "model": name, "n": int(k.sum()), **r})
        pairs = [(order[i], order[i - 1]) for i in range(1, len(order))] + [("M1 NDVI history", "anomaly persistence")]
        for a_, b_ in pairs:
            g, lo, hi = paired_gain(y[k], preds[a_][k], preds[b_][k], c_target[k], cl1[k], cl2[k])
            gains.append({"split": split, "horizon_days": 5 * h, "model": a_, "minus": b_, "skill_gain": g,
                          "lo": lo, "hi": hi})
    hc = hc_field[f]
    blk = t // 12                                          # 60-day blocks of issue dates (issue dates 30 days apart)
    for h in T.HORIZONS:
        k = (d.h == h).to_numpy() & common
        for name in ("persistence", "anomaly persistence", "M6 + soil and terrain"):
            kk = k & hc
            r = M.regression_metrics(y[kk], preds[name][kk], ref=c_target[kk])
            r.update(M.regression_ci(y[kk], preds[name][kk], c_target[kk], cl1[kk], cl2[kk]))
            hc_rows.append({"split": split, "horizon_days": 5 * h, "model": name, **r})
            r = M.regression_metrics(y[k], preds[name][k], ref=c_target[k])
            r.update(M.regression_ci(y[k], preds[name][k], c_target[k], cl1[k], blk[k]))
            blk_rows.append({"split": split, "horizon_days": 5 * h, "model": name, "minus": "", **r})
        for a_, b_ in [("M2 + season", "M1 NDVI history"), ("M4 + weather", "M3 + EVI, NDMI"),
                       ("M5 + Sentinel-1", "M4 + weather")]:
            g, lo, hi = paired_gain(y[k], preds[a_][k], preds[b_][k], c_target[k], cl1[k], blk[k])
            blk_rows.append({"split": split, "horizon_days": 5 * h, "model": a_, "minus": b_, "skill_vs_ref": g,
                             "skill_lo": lo, "skill_hi": hi})
    # field-issue dates present at all four horizons with every prediction available
    key = pd.Series(list(zip(f, t)))
    ok_all = pd.Series(common).groupby(key.values).transform("sum").to_numpy() == len(T.HORIZONS)
    for h in T.HORIZONS:
        k = (d.h == h).to_numpy() & ok_all
        for name in ("persistence", "climatology", "anomaly persistence", "M6 + soil and terrain"):
            r = M.regression_metrics(y[k], preds[name][k], ref=c_target[k])
            r.update(M.regression_ci(y[k], preds[name][k], c_target[k], cl1[k], cl2[k]))
            common_rows.append({"split": split, "horizon_days": 5 * h, "model": name, **r})
    log(f"{split} scored")
res = pd.DataFrame(rows)
res.to_csv(out / "task1_ablation.csv", index=False)
pd.DataFrame(gains).to_csv(out / "task1_ablation_gains.csv", index=False)
pd.DataFrame(common_rows).to_csv(out / "task1_common_population.csv", index=False)
pd.DataFrame(hc_rows).to_csv(out / "task1_high_confidence.csv", index=False)
pd.DataFrame(blk_rows).to_csv(out / "task1_block_bootstrap.csv", index=False)

# sample accounting by horizon (test splits): field-issue dates with enough history, observed target, target in
# the same split as the issue date, scored (climatology and every baseline available)
obs = np.isfinite(nd)
issues = np.arange(T.LOOKBACK, nd.shape[1] - max(T.HORIZONS), 6)
yrs = times.year.to_numpy()
acc_rows = []
grp = T.county_groups(fields)
withheld = (fields.county.map(grp).to_numpy() == 0)
scored = res[res.model == "climatology"].set_index(["split", "horizon_days"]).n
for h in T.HORIZONS:
    for split, fmask in (("test", ~withheld), ("test_spatial", withheld)):
        iss = issues[(yrs[issues] >= 2025)]
        hist = np.stack([obs[fmask][:, i - T.LOOKBACK:i].sum(1) >= T.MIN_OBS_IN for i in iss], 1)
        tgt = np.stack([obs[fmask][:, i + h - 1] for i in iss], 1)
        same = np.array([yrs[i + h - 1] >= 2025 for i in iss])[None, :]
        acc_rows.append({"split": split, "horizon_days": 5 * h, "field_issue_dates": int(hist.size),
                         "with_history": int(hist.sum()), "target_observed": int((hist & tgt).sum()),
                         "target_in_split": int((hist & tgt & same).sum()),
                         "scored": int(scored.get((split, 5 * h), 0)),
                         "target_observed_share": float((hist & tgt).sum() / hist.sum())})
pd.DataFrame(acc_rows).to_csv(out / "task1_sample_accounting.csv", index=False)
print(pd.DataFrame(acc_rows).to_string(index=False))
print(pd.DataFrame(gains).round(3).to_string(index=False))
json.dump({"code": provenance.info(),
           "models": MODELS}, open(out / "task1_ablation_info.json", "w"), indent=1, default=str)
show = res[res.split == "test"].pivot_table(index="model", columns="horizon_days", values=["rmse", "skill_vs_ref"])
print(show.round(3).to_string())
