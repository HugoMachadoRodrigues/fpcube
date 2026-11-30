"""Task 3 sensitivity analyses: intervals from a bootstrap with 3-month blocks of map dates, and the field evidence
restricted to the high-confidence fields (tier A without flag_few_interior).

Same samples, splits, inputs and LightGBM settings as scripts/revision/task3_extra.py. The block bootstrap resamples
counties and calendar quarters (13-week blocks) instead of counties and calendar months. For the high-confidence
version the county statistics of the field evidence are recomputed from those fields only and LightGBM is refitted.

python scripts/revision/task3_sensitivity.py [--release v1.3]
"""
import argparse
import json
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fpcube import config, provenance
from fpcube.benchmark import models as M
from fpcube.benchmark import tasks as T

ap = argparse.ArgumentParser()
ap.add_argument("--release", default="v1.3")
a = ap.parse_args()
rel = config.RELEASE / a.release
out = rel / "revision"

cube = T.observed_only(xr.open_zarr(rel / "cube.zarr")[["ndvi", "ndmi", "vv_db", "ppt_sum", "n_optical_obs"]].load())
fields = gpd.read_parquet(rel / "fields.parquet")
usdm = pd.read_parquet(config.RAW / "labels" / "usdm_county_weekly.parquet")
u = T.task3_samples(usdm, fields, cube)


def aggregate(flds):
    bags = T.task3_bags(u, flds, cube)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.stack([np.r_[np.nanmean(b, 0), np.nanpercentile(b, [10, 50, 90], 0).ravel()] if len(b)
                         else np.full(16, np.nan) for b in bags])


agg = aggregate(fields)
hc_fields = fields.copy()
hc = (hc_fields.tier == "A") & ~hc_fields.flag_few_interior.astype(bool)
hc_fields.loc[~hc, "county_fips"] = "none"                   # only high-confidence fields enter the county bags
agg_hc = aggregate(hc_fields)
rain = [3, 7, 11, 15]
cov = T.county_covariates(u)
sp, d = u.split.to_numpy(), u.direction.to_numpy()
tr, va = sp == "train", sp == "val"
fit = lambda X: M.lgbm_fit(X[tr], d[tr], X[va], d[va], objective="multiclass", num_class=3, num_threads=8)
models = {"USDM only": (fit(cov), cov), "USDM + all field evidence": (fit(np.c_[cov, agg]), np.c_[cov, agg]),
          "USDM + all field evidence, high-confidence fields": (fit(np.c_[cov, agg_hc]), np.c_[cov, agg_hc])}
clim = T.transition_climatology(u[tr])
Zc = lambda mask: np.c_[np.log(clim(u[mask]) + 1e-3), agg[mask][:, rain]]
ok_tr = tr & np.all(np.isfinite(agg[:, rain]), axis=1)
climrain = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Zc(ok_tr), d[ok_tr])


def probs(name, mask):
    if name == "transition climatology":
        return clim(u[mask])[:, 2]
    if name == "transition climatology + rainfall":
        return climrain.predict_proba(np.nan_to_num(Zc(mask)))[:, list(climrain.classes_).index(2)]
    m, X = models[name]
    return m.predict(X[mask])[:, 2]


vs = u.valid_start
month = vs.dt.to_period("M").astype(str).to_numpy()
quarter = vs.dt.to_period("Q").astype(str).to_numpy()
rows = []
NAMES = ["transition climatology", "transition climatology + rainfall", *models]
PAIRS = [("USDM + all field evidence", "USDM only"), ("USDM + all field evidence", "transition climatology"),
         ("USDM + all field evidence", "transition climatology + rainfall"),
         ("USDM + all field evidence, high-confidence fields", "USDM only"),
         ("USDM + all field evidence, high-confidence fields", "transition climatology + rainfall"),
         ("USDM + all field evidence, high-confidence fields", "USDM + all field evidence")]
for split in ("test", "test_spatial"):
    m = sp == split
    y = d[m] == 2
    P = {k: probs(k, m) for k in NAMES}
    c1 = u.county_fips.to_numpy()[m]
    for name in NAMES:
        rows.append({"split": split, "model": name, "minus": "", "metric": "auroc", "value": roc_auc_score(y, P[name]),
                     **dict(zip(("lo_month", "hi_month"), M.pigeonhole_bootstrap(
                         lambda w: roc_auc_score(y, P[name], sample_weight=w), c1, month[m], B=300))),
                     **dict(zip(("lo_quarter", "hi_quarter"), M.pigeonhole_bootstrap(
                         lambda w: roc_auc_score(y, P[name], sample_weight=w), c1, quarter[m], B=300)))})
        rows.append({"split": split, "model": name, "minus": "", "metric": "auprc",
                     "value": average_precision_score(y, P[name])})
    for a_, b_ in PAIRS:
        for metric, fn in (("auroc", roc_auc_score), ("auprc", average_precision_score)):
            f = lambda w: fn(y, P[a_], sample_weight=w) - fn(y, P[b_], sample_weight=w)
            lo_m, hi_m = M.pigeonhole_bootstrap(f, c1, month[m], B=300)
            lo_q, hi_q = M.pigeonhole_bootstrap(f, c1, quarter[m], B=300)
            rows.append({"split": split, "model": a_, "minus": b_, "metric": metric, "value": float(f(None)),
                         "lo_month": lo_m, "hi_month": hi_m, "lo_quarter": lo_q, "hi_quarter": hi_q})
res = pd.DataFrame(rows)
res.to_csv(out / "task3_sensitivity.csv", index=False)
json.dump({"code": provenance.info(), "n_high_confidence_fields": int(hc.sum())},
          open(out / "task3_sensitivity_info.json", "w"), indent=1, default=str)
print(res.round(3).to_string(index=False))
