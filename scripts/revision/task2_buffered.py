"""Task 2 revision analysis: leave-one-event-out with a temporal buffer.

In the leave-one-event-out experiment of the paper the training data can include events of any kind whose +-30-day
windows overlap the held-out event. Here every event whose date is within 60 days of the held-out event is also
removed from training and validation, so no training sample shares days with the test samples. The same buffer is
applied to the leave-one-kind-out experiment: when a kind is held out, events of the other kinds within 60 days of
any held-out event are removed from training and from the validation used for early stopping. LightGBM settings,
samples and features are those of fpcube.benchmark.run.task2 (the transformer is not refitted). The buffered
leave-one-event-out predictions are also scored on the high-confidence fields only (tier A without
flag_few_interior).

python scripts/revision/task2_buffered.py [--release v1.3]
"""
import argparse
from pathlib import Path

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
ap.add_argument("--out-dir", default=None)
ap.add_argument("--experiment", choices=["event", "kind", "both"], default="both")
a = ap.parse_args()
rel = config.RELEASE / a.release
out = Path(a.out_dir) if a.out_dir else rel / "revision"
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


def kind_fold(kind):
    te = (s.kind == kind).to_numpy()
    held = [date_of[e] for e in s.event_id[te].unique()]
    near = [e for e, dt in date_of.items() if s.kind[eid == e].iloc[0] != kind
            and min(abs((dt - h).days) for h in held) <= a.buffer_days]
    drop = np.isin(eid, near)
    tr, va = M.grouped_validation(np.where(drop, "__dropped__", eid), te | drop)
    tr &= ~drop
    va &= ~drop
    g = M.lgbm_fit(Xa[tr], ya[tr], Xa[va], ya[va], objective="binary", num_threads=8)
    return kind, g.predict(Xa[te], num_threads=8), len(near), int(tr.sum())


if a.experiment in ("kind", "both"):
    gk = np.full(len(s), np.nan)
    info = []
    for kind in s.kind.unique():
        k, p, n, ntr = kind_fold(kind)
        gk[(s.kind == k).to_numpy()] = p
        info.append({"kind": k, "n_events_removed": n, "n_train_samples": ntr})
        print(f"leave-{k}-out: {n} events removed", flush=True)
    rk = pd.DataFrame(_task2_scores(s, {"lightgbm_buffered": gk}, f"leave_one_kind_out_buffer{a.buffer_days}d"))
    rk.to_csv(out / "task2_kind_buffered.csv", index=False)
    pd.DataFrame(info).to_csv(out / "task2_kind_buffered_info.csv", index=False)
    print(rk[rk.event_id.astype(str).str.startswith("pooled_")].to_string(index=False) if "event_id" in rk else rk)
    perk = rk[~rk.event_id.astype(str).str.startswith("pooled_")]
    sk = perk.groupby("kind").auroc.agg(["count", "median"])
    sk["lo"], sk["hi"] = zip(*[M.median_ci(g.auroc.to_numpy()) for _, g in perk.groupby("kind")])
    sk.to_csv(out / "task2_kind_buffered_summary.csv")
    print(sk.round(3).to_string())
if a.experiment == "kind":
    raise SystemExit
res = Parallel(n_jobs=4, backend="loky")(delayed(fold)(ev) for ev in s.event_id.unique())
gbm = np.full(len(s), np.nan)
n_near = {}
for ev, p, n in res:
    gbm[eid == ev] = p
    n_near[ev] = n
rows = pd.DataFrame(_task2_scores(s, {"lightgbm_buffered": gbm}, f"leave_one_event_out_buffer{a.buffer_days}d"))
rows["n_events_removed"] = rows.event_id.map(n_near)
rows.to_csv(out / "task2_buffered.csv", index=False)
hcf = ((fields.tier == "A") & ~fields.flag_few_interior.astype(bool)).to_numpy()
keep = hcf[s.f.to_numpy()]
sh = s[keep].reset_index(drop=True)
rh = pd.DataFrame(_task2_scores(sh, {"lightgbm_buffered": gbm[keep]},
                                f"leave_one_event_out_buffer{a.buffer_days}d_high_confidence"))
rh = rh[rh.auroc.notna() & (rh.n >= 40)]
rh.to_csv(out / "task2_buffered_high_confidence.csv", index=False)
ph = rh[~rh.event_id.str.startswith("pooled_")]
sh_ = ph.groupby("kind").auroc.agg(["count", "median"])
sh_["lo"], sh_["hi"] = zip(*[M.median_ci(g.auroc.to_numpy()) for _, g in ph.groupby("kind")])
sh_.to_csv(out / "task2_buffered_high_confidence_summary.csv")
print(sh_.round(3).to_string())
per = rows[~rows.event_id.str.startswith("pooled_")]
summ = per.groupby("kind").auroc.agg(["count", "median"])
summ["lo"], summ["hi"] = zip(*[M.median_ci(g.auroc.to_numpy()) for _, g in per.groupby("kind")])
summ.to_csv(out / "task2_buffered_summary.csv")
print(summ.round(3).to_string())
print("median events removed per fold:", float(np.median(list(n_near.values()))))
