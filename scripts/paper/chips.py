"""Satellite images of Fig. 1: six 12 km windows of HLS v2.0 scenes, 30 m, written to data/interim/paper_figures.

Reads the scene list of the optical step (data/interim/optical/items.parquet) and downloads only the windows. The
scenes of 2018 come from NASA LP DAAC and need an Earthdata login in ~/.netrc.

python scripts/paper/chips.py
"""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import rasterio
from common import CACHE
from pyproj import Transformer
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import from_bounds

from fpcube import config
from fpcube.sources.optical import BANDS, GDAL_ENV, _open

HALF, RES = 6000, 30                   # half width of the window and cell size (m)
CHIPS = [("season_a", 27.42, -81.94, "T17RML", "2025-02-26", "S30"),
         ("season_b", 27.42, -81.94, "T17RML", "2025-07-26", "S30"),
         ("freeze_a", 29.31, -82.24, "T17RLN", "2018-01-04", "S30"),
         ("freeze_b", 29.31, -82.24, "T17RLN", "2018-01-24", "S30"),
         ("ian_a", 27.174, -82.125, "T17RLL", "2022-09-04", "L30"),
         ("ian_b", 27.174, -82.125, "T17RLL", "2022-09-30", "S30")]


def read_band(href, host, x, y):
    n = 2 * HALF // RES
    pad = HALF + 10 * RES
    with rasterio.Env(**GDAL_ENV), _open(href, host) as src:
        box = transform_bounds(config.CRS, src.crs, x - pad, y - pad, x + pad, y + pad)
        w = from_bounds(*box, src.transform).round_offsets().round_lengths()
        a = src.read(1, window=w, boundless=True, fill_value=-9999).astype("f4")
        a[a <= -9990] = np.nan
        out = np.full((n, n), np.nan, "f4")
        reproject(a, out, src_transform=src.window_transform(w), src_crs=src.crs,
                  dst_transform=from_origin(x - HALF, y + HALF, RES, RES), dst_crs=config.CRS, src_nodata=np.nan,
                  dst_nodata=np.nan, resampling=Resampling.bilinear)
    return out / 1e4


def chip(job, items):
    name, lat, lon, tile, day, sensor = job
    x, y = (round(v / RES) * RES for v in Transformer.from_crs(4326, config.CRS, always_xy=True).transform(lon, lat))
    r = items[(items.tile == tile) & (items.day == day) & (items.sensor == sensor)].iloc[0]
    hrefs, bands = json.loads(r.hrefs), {}
    for b in ("red", "nir", "swir1"):
        for i in range(3):
            try:
                bands[b] = read_band(hrefs[BANDS[sensor][b]], r.host, x, y)
                break
            except rasterio.errors.RasterioIOError:
                if i == 2:
                    raise
    np.savez(CACHE / f"chip_{name}.npz", x=x, y=y, H=HALF, **bands)
    return f"{name}: {r.id}, {100 * np.isnan(bands['red']).mean():.1f} % empty"


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    items = pd.read_parquet(config.INTERIM / "optical" / "items.parquet")
    items["day"] = pd.to_datetime(items.datetime).dt.strftime("%Y-%m-%d")
    with ThreadPoolExecutor(len(CHIPS)) as ex:
        for line in ex.map(lambda j: chip(j, items), CHIPS):
            print(line, flush=True)
