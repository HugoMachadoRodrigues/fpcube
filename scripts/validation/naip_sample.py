"""Stratified random sample of fields for photo-interpretation on NAIP, and the marking page that goes with it.

Unit: the field. Strata: tier (A, B, C) x size (2-5, 5-20, >= 20 ha), nine in all. Each tier gets a fixed share of
the sample (tiers B and C are oversampled because they are the uncertain ones); inside a tier every size class gets at
least MIN_PER_STRATUM fields and the rest is split in proportion to the number of fields. One random point is drawn
inside each sampled field, at least 15 m from its edge, so the point and the field can both be judged.

The page shows the fields in random order and does not show the tier, so the interpreter labels them blind.

python scripts/validation/naip_sample.py [--release v1.3] [--n-a 200 --n-b 150 --n-c 150]
writes data/interim/naip_validation/{naip_sample.csv, naip_sample.geojson, naip_tool.html}
"""
import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point, mapping

from fpcube import config

SEED = 20261129
MIN_PER_STRATUM = 40
SIZES = [(2, 5, "2-5 ha"), (5, 20, "5-20 ha"), (20, np.inf, ">=20 ha")]
# NAIP Florida mosaics registered on Microsoft Planetary Computer (the id is a hash of the query, so it is stable)
NAIP = {
    "2025": "pc1.1796083096.6239540dfad943aeabea7189490e1c8c",
    "2023": "pc1.1796083096.40317f877f2c4e13a64cb467b6fc72ed",
}

ap = argparse.ArgumentParser()
ap.add_argument("--release", default="v1.3")
ap.add_argument("--n-a", type=int, default=200)
ap.add_argument("--n-b", type=int, default=150)
ap.add_argument("--n-c", type=int, default=150)
a = ap.parse_args()

OUT = config.INTERIM / "naip_validation"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(SEED)

f = gpd.read_parquet(config.RELEASE / a.release / "fields.parquet",
                     columns=["field_id", "tier", "county", "area_ha", "geometry"])
f["size"] = pd.cut(f.area_ha, [s[0] for s in SIZES] + [np.inf], labels=[s[2] for s in SIZES], right=False)
f["stratum"] = f.tier + " | " + f["size"].astype(str)
pop = f.groupby("stratum").agg(N_h=("field_id", "size"), A_h=("area_ha", "sum")).reset_index()

# allocation
alloc = {}
for tier, n_tier in (("A", a.n_a), ("B", a.n_b), ("C", a.n_c)):
    p = pop[pop.stratum.str.startswith(tier + " |")].set_index("stratum")
    rest = n_tier - MIN_PER_STRATUM * len(p)
    raw = MIN_PER_STRATUM + rest * p.N_h / p.N_h.sum()
    n = np.floor(raw).astype(int)
    n[(raw - n).sort_values(ascending=False).index[: n_tier - n.sum()]] += 1     # largest remainders
    alloc.update(n.to_dict())
pop["n_h"] = pop.stratum.map(alloc)

# draw fields
picked = []
for s, n in alloc.items():
    g = f[f.stratum == s]
    picked.append(g.iloc[rng.choice(len(g), n, replace=False)])
s = gpd.GeoDataFrame(pd.concat(picked), crs=f.crs).reset_index(drop=True)


def interior_point(geom):
    inner = geom.buffer(-15)
    if inner.is_empty:
        inner = geom.buffer(-5)
    if inner.is_empty:
        return geom.representative_point()
    x0, y0, x1, y1 = inner.bounds
    for _ in range(2000):
        p = Point(rng.uniform(x0, x1), rng.uniform(y0, y1))
        if inner.contains(p):
            return p
    return inner.representative_point()


s["pt"] = gpd.GeoSeries([interior_point(g) for g in s.geometry], crs=f.crs)
pt = s["pt"].to_crs(4326)
s["pt_lon"], s["pt_lat"] = pt.x.round(6), pt.y.round(6)
s = s.merge(pop[["stratum", "N_h", "A_h", "n_h"]], on="stratum")
s["weight"] = s.N_h / s.n_h
s["order"] = rng.permutation(len(s)) + 1
s["area_ha"] = s.area_ha.round(2)
s = s.sort_values("order").reset_index(drop=True)

cols = ["order", "field_id", "tier", "size", "stratum", "county", "area_ha", "pt_lon", "pt_lat", "N_h", "A_h", "n_h",
        "weight"]
s[cols].to_csv(OUT / "naip_sample.csv", index=False)
pop.to_csv(OUT / "naip_strata.csv", index=False)

g = s[["order", "field_id", "geometry"]].copy()
g["geometry"] = g.geometry.simplify(3)
g = g.to_crs(4326)
g.to_file(OUT / "naip_sample.geojson", driver="GeoJSON", COORDINATE_PRECISION=6)

# marking page: blind (no tier, no stratum)
units = []
for r, geom in zip(s.itertuples(), g.geometry):
    units.append(dict(o=int(r.order), id=r.field_id, ha=round(float(r.area_ha), 1), c=r.county,
                      p=[float(r.pt_lat), float(r.pt_lon)],
                      g=json.loads(json.dumps(mapping(geom), default=float))))
tpl = (Path(__file__).parent / "naip_tool.html").read_text()
html = tpl.replace("/*UNITS*/[]", json.dumps(units, separators=(",", ":"))).replace(
    "/*NAIP*/{}", json.dumps(NAIP))
(OUT / "naip_tool.html").write_text(html)

print(pop.to_string(index=False))
print(f"\n{len(s)} fields -> {OUT}")
