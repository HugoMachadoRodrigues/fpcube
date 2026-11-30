"""Task 2 and the Ian composites with the event period in neither window (see fpcube.benchmark.tasks.event_period).

Before version 1.3.7 the windows were aligned to the first period starting on or after the event date, so the period
containing most events counted as "before". Writes to data/release/<release>/revision/aligned/.

python scripts/revision/task2_aligned.py [--release v1.3]
"""
import argparse

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

from fpcube import config
from fpcube.benchmark import tasks as T
from fpcube.benchmark.run import VARS, task2

ap = argparse.ArgumentParser()
ap.add_argument("--release", default="v1.3")
a = ap.parse_args()
rel = config.RELEASE / a.release
out = rel / "revision" / "aligned"
out.mkdir(parents=True, exist_ok=True)
fields = gpd.read_parquet(rel / "fields.parquet")
ds = xr.open_zarr(rel / "cube.zarr")

c = T.observed_only(ds[["mndwi", "n_optical_obs"]].load())
mn, vv = c.mndwi.values, ds.vv_db.values
k = int(np.searchsorted(pd.DatetimeIndex(ds.time.values), pd.Timestamp("2022-09-28")))
hit = np.nansum(ds.ppt_sum[:, k - 1:k + 1].values, axis=1) >= 200
hand = fields.hand_mean_m.to_numpy()
rows = []
with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
    __import__("warnings").simplefilter("ignore", RuntimeWarning)
    for lab, s in (("old", slice(k - 6, k)), ("aligned", slice(k - 7, k - 1))):
        D = {"dmndwi": np.nanmax(mn[:, k:k + 3], 1) - np.nanmedian(mn[:, s], 1),
             "dvv": np.nanmin(vv[:, k:k + 2], 1) - np.nanmedian(vv[:, s], 1)}
        for g, m in (("le1", hand <= 1), ("1to3", (hand > 1) & (hand < 3)), ("ge3", hand >= 3)):
            for v, x in D.items():
                x = x[hit & m & np.isfinite(x)]
                rows.append({"windows": lab, "hand": g, "var": v, "n": len(x), "median": np.median(x)})
pd.DataFrame(rows).to_csv(out / "ian_composites.csv", index=False)
print(pd.DataFrame(rows).pivot_table(index=["var", "hand"], columns="windows", values=["median", "n"]).round(3))
r, ev = task2(T.observed_only(ds[VARS["task2"]].load()), fields)
r.to_csv(out / "task2_results.csv", index=False)
ev.to_csv(out / "task2_events.csv", index=False)
