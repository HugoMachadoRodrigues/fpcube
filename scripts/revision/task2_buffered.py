"""Task 2 revision analysis: leave-one-event-out with a temporal buffer.

In the leave-one-event-out experiment of the paper the training data can include events of any kind whose +-30-day
windows overlap the held-out event. Here every event whose date is within 60 days of the held-out event is also
removed from training and validation, so no training sample shares days with the test samples. LightGBM settings,
samples and features are those of fpcube.benchmark.run.task2.

python scripts/revision/task2_buffered.py [--release v1.3]
"""
import argparse

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed

from fpcube import config
from fpcube.benchmark import models as M
from fpcube.benchmark import tasks as T
from fpcube.benchmark.run import VARS, _task2_scores

ap = argparse.ArgumentParser()
ap.add_argument("--release", default="v1.3")
ap.add_argument("--buffer-days", type=int, default=60)
a = ap.parse_args()
rel = config.RELEASE / a.release
out = rel / "revision"
out.mkdir(exist_ok=True)

cube = T.observed_only(xr.open_zarr(rel / "cube.zarr")[VARS["task2"]].load())
fields = gpd.read_parquet(rel / "fields.parquet")
tracks = pd.read_parquet(config.RAW / "labels" / "hurricane_tracks_florida.parquet")
landf = pd.read_parquet(config.RAW / "labels" / "hurricane_landfalls.parquet")
usdm = pd.read_parquet(config.RAW / "labels" / "usdm_county_weekly.parquet")
events = T.task2_events(fields, tracks, landf, usdm)
s = T.task2_samples(events, cube)
X = T.task2_features(cube, s)
Xa, ya, eid = X.to_numpy(np.float32), s.y.to_numpy(), s.event_id.to_numpy()
edate = s.groupby("event_id").t.first()
times = pd.DatetimeIndex(cube.time.values)
date_of = {e: times[t] for e, t in edate.items()}


def fold(ev):
    te = eid == ev
    near = [e for e, dt in date_of.items() if e != ev and abs((dt - date_of[ev]).days) <= a.buffer_days]
    drop = np.isin(eid, near)
    tr, va = M.grouped_validation(np.where(drop, "__dropped__", eid), te | drop)
    tr &= ~drop
    va &= ~drop
    g = M.lgbm_fit(Xa[tr], ya[tr], Xa[va], ya[va], objective="binary", num_threads=2)
    return ev, g.predict(Xa[te], num_threads=2), len(near)


res = Parallel(n_jobs=4, backend="loky")(delayed(fold)(ev) for ev in s.event_id.unique())
gbm = np.full(len(s), np.nan)
n_near = {}
for ev, p, n in res:
    gbm[eid == ev] = p
    n_near[ev] = n
rows = pd.DataFrame(_task2_scores(s, {"lightgbm_buffered": gbm}, f"leave_one_event_out_buffer{a.buffer_days}d"))
rows["n_events_removed"] = rows.event_id.map(n_near)
rows.to_csv(out / "task2_buffered.csv", index=False)
per = rows[~rows.event_id.str.startswith("pooled_")]
summ = per.groupby("kind").auroc.agg(["count", "median"])
summ["lo"], summ["hi"] = zip(*[M.median_ci(g.auroc.to_numpy()) for _, g in per.groupby("kind")])
summ.to_csv(out / "task2_buffered_summary.csv")
print(summ.round(3).to_string())
print("median events removed per fold:", float(np.median(list(n_near.values()))))
