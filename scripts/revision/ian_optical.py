"""Observed MNDWI of the 5-day composites around Hurricane Ian against other periods (exploratory, post hoc).

The landfall period (26-30 Sep 2022) is in neither the before nor the after window of the composite analysis. For every
period of June to November the share of fields whose observed MNDWI exceeds the median of the six previous periods by
more than 0.05, 0.1 or 0.2 is computed for fields with at least 200 mm around Ian by height above drainage (HAND), and
for fields with less than 50 mm. Periods with fewer than 200 such fields are dropped; the Ian period is ranked against
the others, excluding 21 Sep to 1 Nov 2022. The Fmask water fraction comes from the per-acquisition table.

python scripts/revision/ian_optical.py [--release v1.3]
"""
import argparse
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

from fpcube import config
from fpcube.benchmark import tasks as T

ap = argparse.ArgumentParser()
ap.add_argument("--release", default="v1.3")
a = ap.parse_args()
warnings.simplefilter("ignore")
rel = config.RELEASE / a.release
out = rel / "revision" / "aligned"
fields = gpd.read_parquet(rel / "fields.parquet")
ds = xr.open_zarr(rel / "cube.zarr")
times = pd.DatetimeIndex(ds.time.values)
p = T.event_period(times, "2022-09-28")
mn = T.observed_only(ds[["mndwi", "n_optical_obs"]].load()).mndwi.values
rain = np.nansum(ds.ppt_sum[:, p:p + 2].values, 1)
hand, county, fid = fields.hand_mean_m.to_numpy(), fields.county.to_numpy(), fields.fid.to_numpy()
hit = rain >= 200
G = {"le1": hit & (hand <= 1), "1to3": hit & (hand > 1) & (hand < 3), "ge3": hit & (hand >= 3), "lt50mm": rain < 50}
TH = {"s05": 0.05, "s10": 0.1, "s20": 0.2}
rng = np.random.default_rng(0)


def cluster_ci(hits, cl, B=1000):
    g = pd.DataFrame({"h": hits, "c": cl}).groupby("c").h.agg(["sum", "size"]).to_numpy()
    i = rng.integers(0, len(g), (B, len(g)))
    return np.percentile(100 * g[i, 0].sum(1) / g[i, 1].sum(1), [2.5, 97.5])


rows, summ = [], []
for g, m in G.items():
    for t in range(6, len(times)):
        if times[t].month not in range(6, 12):
            continue
        d = mn[m][:, t] - np.nanmedian(mn[m][:, t - 6:t], 1)
        ok = np.isfinite(d)
        if ok.sum() < 200:
            continue
        rows.append({"period": times[t], "group": g, "n": int(ok.sum()), "median": float(np.median(d[ok])),
                     **{k: float(100 * np.mean(d[ok] > v)) for k, v in TH.items()}})
R = pd.DataFrame(rows)
R.to_csv(out / "ian_optical_periods.csv", index=False)
for g, m in G.items():
    x = R[R.group == g]
    o = x[~x.period.between("2022-09-21", "2022-11-01")]
    r = x[x.period == times[p]].iloc[0]
    d = mn[m][:, p] - np.nanmedian(mn[m][:, p - 6:p], 1)
    ok = np.isfinite(d)
    for k, v in TH.items():
        lo, hi = cluster_ci(d[ok] > v, county[m][ok])
        big = o[o.n >= 1000]
        summ.append({"group": g, "threshold": v, "n": r.n, "share": r[k], "lo": lo, "hi": hi, "n_periods": len(o),
                     "other_median": o[k].median(), "other_p90": o[k].quantile(.9), "other_max": o[k].max(),
                     "n_below": int((o[k] < r[k]).sum()), "n_periods_1000": len(big),
                     "n_below_1000": int((big[k] < r[k]).sum()), "median_change": r["median"]})
S = pd.DataFrame(summ)
obs = pd.read_parquet(rel / "optical_observations" / "2022.parquet", columns=["fid", "date", "water_frac", "qa_use"],
                      filters=[("date", ">=", pd.Timestamp("2022-08-01")), ("date", "<", pd.Timestamp("2022-10-01"))])
obs = obs[obs.qa_use]
obs["day"] = obs.date.dt.normalize()
for g, m in G.items():
    z = obs[obs.fid.isin(fid[m])]
    e = z[z.day.between("2022-09-26", "2022-09-30")]
    w = e[e.day == "2022-09-30"].groupby("fid").water_frac.mean()
    b = z[z.day < "2022-09-26"].groupby("fid").water_frac.max()
    S.loc[S.group == g, ["share_obs_30sep", "water_frac_gt10_30sep", "n_water", "water_frac_gt10_anyday_aug_25sep", "n_water_before"]] = [
        100 * (e.day == "2022-09-30").mean(), 100 * (w > .1).mean(), len(w), 100 * (b > .1).mean(), len(b)]
S.to_csv(out / "ian_optical_summary.csv", index=False)
print(S.round(2).T.to_string())
print(R[R.period.between("2022-09-06", "2022-11-01")].pivot(index="period", columns="group", values="s10").round(1))
print(R.sort_values("s10", ascending=False).groupby("group").head(4).sort_values(["group", "s10"]).round(1).to_string())
