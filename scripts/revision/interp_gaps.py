"""Error of the linear gap filling as a function of gap length (revision analysis).

Observed NDVI composites are hidden in artificial gaps of 1-6 periods (5-30 days) and reconstructed by linear
interpolation between the observed composites on either side, as the cube does. Errors are summarised by the length
of the reconstructed gap (days between the two anchors minus 5) and by season (dry: October-May, wet: June-September).

python scripts/revision/interp_gaps.py [--release v1.3] [--fields 6000] [--out data/release/v1.3/revision]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from fpcube import config
from fpcube.benchmark import tasks as T

ap = argparse.ArgumentParser()
ap.add_argument("--release", default="v1.3")
ap.add_argument("--fields", type=int, default=6000)
ap.add_argument("--out", default=None)
a = ap.parse_args()
rel = config.RELEASE / a.release
out = Path(a.out) if a.out else rel / "revision"
out.mkdir(parents=True, exist_ok=True)

cube = T.observed_only(xr.open_zarr(rel / "cube.zarr")[["ndvi", "n_optical_obs"]].load())
nd = cube.ndvi.values
times = pd.DatetimeIndex(cube.time.values)
wet = np.asarray(times.month.isin([6, 7, 8, 9]))
rng = np.random.default_rng(20261129)
fids = rng.choice(nd.shape[0], size=min(a.fields, nd.shape[0]), replace=False)

rows = []
for f in fids:
    x = nd[f]
    obs = np.nonzero(np.isfinite(x))[0]
    if len(obs) < 3:
        continue
    for L in range(1, 7):                                   # hide L consecutive observed composites
        # windows of L consecutive observed composites with an observed neighbour on each side
        for i in range(1, len(obs) - L):
            left, right = obs[i - 1], obs[i + L]
            span = right - left                             # periods between the anchors
            if span - 1 > 6:                                 # the cube fills gaps of at most 30 days only
                continue
            if rng.random() > 0.15:                          # thin the windows to keep the run short
                continue
            hidden = obs[i:i + L]
            w = (hidden - left) / span
            pred = x[left] + w * (x[right] - x[left])
            for t, p in zip(hidden, pred):
                rows.append((L, 5 * (span - 1), bool(wet[t]), float(p - x[t]), int(f)))
d = pd.DataFrame(rows, columns=["hidden", "gap_days", "wet", "err", "fid"])


def summ(g):
    e = g.err.to_numpy()
    return pd.Series({"n": len(e), "rmse": np.sqrt(np.mean(e ** 2)), "mae": np.mean(np.abs(e)),
                      "bias": np.mean(e), "p90_abs": np.percentile(np.abs(e), 90)})


by_gap = d.groupby("gap_days").apply(summ, include_groups=False).reset_index()
by_gap_season = d.assign(season=np.where(d.wet, "Jun-Sep", "Oct-May")).groupby(["season", "gap_days"]).apply(
    summ, include_groups=False).reset_index()
by_gap.to_csv(out / "interp_error_by_gap.csv", index=False)
by_gap_season.to_csv(out / "interp_error_by_gap_season.csv", index=False)
print(f"{len(d):,} hidden composites from {d.fid.nunique():,} fields")
print(by_gap.round(4).to_string(index=False))
print(by_gap_season.round(4).to_string(index=False))
