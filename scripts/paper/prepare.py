"""Aggregates read by the figures of the paper, written to data/interim/paper_figures.

They follow the definitions of fpcube.validation, and the values that validation/summary.json also holds are compared
with it: the script stops if one differs. Needs the release folder with its validation, about 5 GB of memory and one
minute.

FPCUBE_FIELDS=v1.3 python scripts/paper/prepare.py
"""
import json
import warnings
from concurrent.futures import ProcessPoolExecutor

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from common import CACHE, REL

from fpcube import config
from fpcube.benchmark.tasks import ndvi_anomaly, observed_only

VARS = ["ndvi", "mndwi", "vv_db", "ppt_sum", "tmin_mean", "tmean_mean", "n_optical_obs"]


def check(name, value, expected, tol=1e-3):
    ok = abs(float(value) - float(expected)) <= tol * max(1.0, abs(float(expected)))
    print(f"{name}: {float(value):.4g} (validation {float(expected):.4g})", "ok" if ok else "DIFFERS", flush=True)
    if not ok:
        raise SystemExit(f"{name} differs from validation/summary.json")


def days_per_field(year):
    """Usable optical days by sensor and radar days, mean per field of the release."""
    n = len(pd.read_parquet(REL / "fields.parquet", columns=["fid"]))
    o = pd.read_parquet(REL / f"optical_observations/{year}.parquet", columns=["fid", "date", "sensor", "qa_use"])
    o = o[o.qa_use]
    o["day"] = pd.to_datetime(o.date).dt.normalize()
    o = o.drop_duplicates(["fid", "day", "sensor"]).groupby("sensor").size()
    r = pd.read_parquet(REL / f"radar_observations/{year}.parquet", columns=["fid", "date"])
    r["day"] = pd.to_datetime(r.date).dt.normalize()
    return dict(year=year, L30=o.get("L30", 0) / n, S30=o.get("S30", 0) / n,
                radar=len(r.drop_duplicates(["fid", "day"])) / n)


def coverage():
    """coverage.csv (days per field and year) and monthly.csv (observed and filled share of the periods)."""
    with ProcessPoolExecutor(4) as ex:
        pd.DataFrame(list(ex.map(days_per_field, config.YEARS))).to_csv(CACHE / "coverage.csv", index=False)
    c = xr.open_zarr(REL / "cube.zarr")
    obs = (c.n_optical_obs > 0).mean("field").to_series()
    gap = c.gap_filled.astype("f4").mean("field").to_series()
    pd.DataFrame(dict(obs=100 * obs.groupby(obs.index.month).mean(),
                      gap=100 * gap.groupby(gap.index.month).mean())).to_csv(CACHE / "monthly.csv")


def same_period(t, k, before, after):
    """Index of the period of the year of `k` in the other full years, where the record covers the window."""
    poy = (t.day_of_year - 1) // config.COMPOSITE_DAYS
    for y in range(2016, 2026):
        if y == t[k].year:
            continue
        kk = np.nonzero((t.year == y) & (poy == poy[k]))[0]
        if len(kk) and kk[0] >= before and kk[0] + after < len(t):
            yield kk[0]


def main():
    warnings.simplefilter("ignore", RuntimeWarning)
    CACHE.mkdir(parents=True, exist_ok=True)
    md = np.nanmedian
    S = json.loads((REL / "validation/summary.json").read_text())["stats"]
    phys, ev = S["physical"], S["events"]
    cube = xr.open_zarr(REL / "cube.zarr")[VARS].load()
    f = gpd.read_parquet(REL / "fields.parquet")
    assert (cube.field.values == f.field_id.values).all()
    t = pd.DatetimeIndex(cube.time.values)
    ppt, vv, tmin, tmean = (cube[v].values for v in ("ppt_sum", "vv_db", "tmin_mean", "tmean_mean"))
    month_med = pd.Series(md(cube.ndvi.values, 0), index=t).groupby(t.month).mean()
    check("month of lowest NDVI", month_med.idxmin(), phys["ndvi_month_min"])
    check("month of highest NDVI", month_med.idxmax(), phys["ndvi_month_max"])
    obs = observed_only(cube[["ndvi", "mndwi", "n_optical_obs"]].copy())
    nd, mn = obs.ndvi.values, obs.mndwi.values
    an = np.asarray(ndvi_anomaly(obs))
    full = t.year <= 2025

    # mean year: monthly NDVI of each field, and the series of each region
    out = {}
    region = f.county.map(config.REGION)
    for r in ("Northwest", "Northeast", "Central", "South"):
        m = (region == r).to_numpy()
        out |= {f"{r}_ndvi": md(nd[m], 0), f"{r}_rain": np.nanmean(ppt[m], 0), f"{r}_t": np.nanmean(tmean[m], 0),
                f"{r}_n": np.isfinite(nd[m]).sum(0)}
    mclim = np.stack([np.nanmean(nd[:, full & (t.month == m)], 1) for m in range(1, 13)], 1)
    np.savez(CACHE / "season.npz", time=t.values, mclim=mclim, **out)

    # the decade: median anomaly by latitude and month (at least 50 values), rain and cold
    edges, lat = np.arange(25.5, 31.26, 0.25), f.lat.to_numpy()
    period = t.to_period("M")
    months = period.unique()
    hov = np.full((len(edges) - 1, len(months)), np.nan)
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        band = an[(lat >= a) & (lat < b)]
        for j, p in enumerate(months):
            x = band[:, period == p]
            if np.isfinite(x).sum() >= 50:
                hov[i, j] = md(x)
    np.savez(CACHE / "decade.npz", time=t.values, months=months.astype(str).to_numpy().astype(str), edges=edges,
             hov=hov, frost=(tmin <= 2).mean(0), rain=np.nanmean(ppt, 0))

    # physical consistency: April-May NDVI anomaly against 60-day rain, and the radar after rain
    p60 = pd.DataFrame(ppt.T).rolling(12, min_periods=12).sum().to_numpy().T
    sd = np.nanstd(p60, 1, keepdims=True)
    pz = (p60 - np.nanmean(p60, 1, keepdims=True)) / np.where(sd > 0, sd, np.nan)
    am = np.isin(t.month, [4, 5])
    a, p = an[:, am].ravel(), pz[:, am].ravel()
    ok = np.isfinite(a) & np.isfinite(p)
    a, p = a[ok], p[ok]
    r = np.corrcoef(a, p)[0, 1]
    check("r of NDVI anomaly and 60-day rain", r, phys["r_ndvi_anom_rain60_AM"])
    check("pairs in April and May", len(a), phys["n_pairs_AM"])
    b = np.digitize(p, np.linspace(-2.5, 2.5, 11))
    q = np.array([np.r_[np.percentile(a[b == i], [25, 50, 75]), (b == i).sum()] if (b == i).sum() > 5000
                  else [np.nan] * 4 for i in range(1, 11)])
    dvv = md(np.where(ppt >= 25, vv, np.nan), 1) - md(np.where(ppt <= 1, vv, np.nan), 1)
    check("VV wet minus dry (dB)", md(dvv), phys["vv_wet_minus_dry_db_median"])
    np.savez(CACHE / "phys.npz", q=q, r=r, dvv=dvv)

    # freeze of January 2018: change per field beyond the usual change, and the course of the cold fields
    k = int(np.searchsorted(t, pd.Timestamp("2018-01-17"), side="right")) - 1
    cold = tmin[:, k] <= 2
    other = []
    for kk in same_period(t, k, 6, 3):
        d = md(nd[:, kk + 1:kk + 4], 1) - md(nd[:, kk - 6:kk], 1)
        d[tmin[:, kk] <= 2] = np.nan
        other.append(d)
    other = np.stack(other)
    ex = md(nd[:, k + 1:k + 4], 1) - md(nd[:, k - 6:k], 1) - md(other, 0)
    ex[~(cold & (np.isfinite(other).sum(0) >= 3))] = np.nan
    check("fields in the freeze analysis", np.isfinite(ex).sum(), ev["freeze_excess_n"])
    check("median freeze excess", md(ex), ev["freeze_excess_median"])
    seg = []
    for kk in same_period(t, k, 12, 12):
        s = nd[:, kk - 12:kk + 13].copy()
        s[tmin[:, kk] <= 2] = np.nan
        seg.append(s)
    s = nd[cold][:, k - 12:k + 13]
    np.savez(CACHE / "freeze_traj.npz", x=np.arange(-12, 13) * config.COMPOSITE_DAYS, m=md(s, 0),
             lo=np.nanpercentile(s, 25, 0), hi=np.nanpercentile(s, 75, 0), u=md(md(np.stack(seg), 0)[cold], 0))

    # Hurricane Ian: MNDWI of the landfall period minus the median of the six periods before
    ki = int(np.searchsorted(t, pd.Timestamp("2022-09-28"))) - 1
    np.savez(CACHE / "fieldmaps.npz", freeze_excess=ex, tmin18=tmin[:, k],
             ian_dmndwi=mn[:, ki] - md(mn[:, ki - 6:ki], 1), ian_rain=ppt[:, ki] + ppt[:, ki + 1])

    # NASS pasture condition: anomaly from the mean of the calendar week, against the statewide NDVI anomaly
    n = pd.read_parquet(REL / "labels/nass_fl_pasture_condition_weekly.parquet")
    week = pd.to_datetime(n.week_ending)
    st = pd.Series(md(an, 0), index=t + pd.Timedelta(days=4))[np.isfinite(nd).sum(0) >= 1000].dropna()
    j = np.searchsorted(st.index.values, week.values, side="right") - 1
    lag = (week.values - st.index.values[j]) / np.timedelta64(1, "D")
    x = np.where((j >= 0) & (lag < 7), st.values[np.clip(j, 0, None)], np.nan)
    ci = n.condition_index.to_numpy(float)
    ca = ci - pd.Series(ci).groupby(week.dt.isocalendar().week.to_numpy()).transform("mean").to_numpy()
    pd.DataFrame(dict(week=week, x=x, ca=ca, sel=np.isfinite(x) & np.isfinite(ci))).to_parquet(CACHE / "nass.parquet")

    # mean climate of each field
    years = full.sum() * config.COMPOSITE_DAYS / 365.25
    pd.DataFrame(dict(fid=f.fid, rain=np.nansum(ppt[:, full], 1) / years,
                      tmin_jan=np.nanmean(tmin[:, full & (t.month == 1)], 1))).to_parquet(CACHE / "clim.parquet")
    del cube, obs, nd, mn, an
    coverage()
    print("wrote", CACHE)


if __name__ == "__main__":
    main()
