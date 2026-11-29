"""Hurricane Ian on single Sentinel-1 passes, against the natural variability of equal-interval pass pairs
(revision analysis).

For relative orbit 48 the share of fields whose VV dropped by more than 3 dB is computed for every pair of
consecutive passes 12 days apart from June to November 2021-2023, in the field groups of the paper (at least
200 mm around Ian's landfall with HAND <= 1 m, 1-3 m, >= 3 m; less than 50 mm). The Ian pair (20 Sep -> 2 Oct 2022)
is then placed in the distribution of the other pairs of the same group.

python scripts/revision/ian_pairs.py [--release v1.3]
"""
import argparse

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

from fpcube import config

ap = argparse.ArgumentParser()
ap.add_argument("--release", default="v1.3")
a = ap.parse_args()
rel = config.RELEASE / a.release
out = rel / "revision"
out.mkdir(exist_ok=True)

fields = gpd.read_parquet(rel / "fields.parquet")
cube = xr.open_zarr(rel / "cube.zarr")[["ppt_sum"]]
times = pd.DatetimeIndex(cube.time.values)
k = int(np.searchsorted(times, pd.Timestamp("2022-09-28")))
rain = np.nansum(cube.ppt_sum.values[:, k - 1:k + 1], axis=1)
f = pd.DataFrame({"fid": fields.fid.to_numpy(), "rain": rain, "hand": fields.hand_mean_m.to_numpy()}).set_index("fid")
groups = {"HAND <= 1 m, >= 200 mm": (f.rain >= 200) & (f.hand <= 1),
          "HAND 1-3 m, >= 200 mm": (f.rain >= 200) & (f.hand > 1) & (f.hand < 3),
          "HAND >= 3 m, >= 200 mm": (f.rain >= 200) & (f.hand >= 3), "< 50 mm": f.rain < 50}

rows = []
for year in (2021, 2022, 2023):
    r = pd.read_parquet(rel / "radar_observations" / f"{year}.parquet", columns=["fid", "date", "relative_orbit", "vv_db"])
    r = r[(r.relative_orbit == 48) & r.date.dt.month.between(6, 11)]
    r["day"] = r.date.dt.normalize()
    w = r.pivot_table(index="fid", columns="day", values="vv_db")
    days = sorted(w.columns)
    for d0, d1 in zip(days[:-1], days[1:]):
        if (d1 - d0).days != 12:
            continue
        dv = (w[d1] - w[d0]).dropna()
        for g, m in groups.items():
            ids = dv.index.intersection(f.index[m])
            if len(ids) < 200:
                continue
            x = dv.loc[ids]
            rows.append({"pair": f"{d0:%Y-%m-%d} -> {d1:%Y-%m-%d}", "group": g, "n": len(x),
                         "share_drop_gt3db": float((x < -3).mean()), "median_dvv_db": float(x.median()),
                         "ian": d0 == pd.Timestamp("2022-09-20")})
d = pd.DataFrame(rows)
d.to_csv(out / "ian_equal_interval_pairs.csv", index=False)
summ = []
for g, x in d.groupby("group"):
    other = x[~x.ian].share_drop_gt3db
    ian = x[x.ian].share_drop_gt3db
    summ.append({"group": g, "n_other_pairs": len(other), "other_median": other.median(),
                 "other_p90": other.quantile(0.9), "other_max": other.max(),
                 "ian": float(ian.iloc[0]) if len(ian) else np.nan,
                 "ian_rank_pct": float((other < ian.iloc[0]).mean()) if len(ian) else np.nan})
summ = pd.DataFrame(summ)
summ.to_csv(out / "ian_equal_interval_summary.csv", index=False)
print(summ.round(4).to_string(index=False))
print(d[d.group == "HAND <= 1 m, >= 200 mm"].round(4).to_string(index=False))
