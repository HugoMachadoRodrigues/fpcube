"""Stratified estimates from the NAIP photo-interpretation.

Reads the sample (naip_sample.csv) and the labels exported from the marking page, and estimates, by tier and for all
fields, the share of fields and the share of area whose main use is pasture-like, with standard errors for a stratified
random sample (Cochran 1977; for area, the combined ratio estimator). Fields labelled "unclear" are left out and
counted. Also reports the outline fit and the grazing signs.

python scripts/validation/naip_score.py data/interim/naip_validation/naip_labels_YYYY-MM-DD.csv
"""
import argparse

import numpy as np
import pandas as pd

from fpcube import config

PASTURE_LIKE = {"pasture", "range", "hay"}
GRAZED = {"pasture", "range"}

ap = argparse.ArgumentParser()
ap.add_argument("labels")
a = ap.parse_args()
D = config.INTERIM / "naip_validation"

s = pd.read_csv(D / "naip_sample.csv")
lab = pd.read_csv(a.labels, dtype=str)
d = s.merge(lab[["field_id", "use", "point", "grazing", "outline", "confidence"]], on="field_id", how="left")
print(f"labelled {d.use.notna().sum()} of {len(d)}; unclear {(d.use == 'unclear').sum()}")
d = d[d.use.notna() & (d.use != "unclear")].copy()


def estimate(x, indicator):
    """Stratified share of fields and combined-ratio share of area for a 0/1 indicator."""
    x = x.assign(y=indicator.astype(float), ya=indicator.astype(float) * x.area_ha)
    st = x.groupby("stratum").agg(N=("N_h", "first"), n=("y", "size"), p=("y", "mean"), py=("ya", "mean"),
                                  px=("area_ha", "mean"))
    W = st.N / st.N.sum()
    fpc = 1 - st.n / st.N
    var_h = x.groupby("stratum").y.var(ddof=1).reindex(st.index).fillna(0)
    p = float((W * st.p).sum())
    se = float(np.sqrt((W ** 2 * fpc * var_h / st.n).sum()))
    R = float((st.N * st.py).sum() / (st.N * st.px).sum())
    x = x.assign(res=x.ya - R * x.area_ha)
    s2 = x.groupby("stratum").res.var(ddof=1).reindex(st.index).fillna(0)
    X = float((st.N * st.px).sum())
    se_a = float(np.sqrt((st.N ** 2 * fpc * s2 / st.n).sum()) / X)
    return dict(n=int(st.n.sum()), fields=p, fields_se=se, area=R, area_se=se_a)


rows = []
for name, sub in [("tier A", d[d.tier == "A"]), ("tier B", d[d.tier == "B"]), ("tier C", d[d.tier == "C"]),
                  ("tiers A and B", d[d.tier.isin(["A", "B"])]), ("all fields", d)]:
    for what, ind in [("pasture, range or hay", sub.use.isin(PASTURE_LIKE)),
                      ("pasture or range (grazing)", sub.use.isin(GRAZED)),
                      ("outline good", sub.outline == "good"),
                      ("outline good or partial", sub.outline.isin(["good", "partial"])),
                      ("clear or possible grazing signs", sub.grazing.isin(["yes", "maybe"])),
                      ("point agrees with field use", sub.point == sub.use)]:
        rows.append(dict(group=name, measure=what, **estimate(sub, ind)))
out = pd.DataFrame(rows)
out.to_csv(D / "naip_results.csv", index=False)
pd.set_option("display.width", 160)
print(out.round(3).to_string(index=False))

print("\nmain use by tier (fields in the sample)")
print(pd.crosstab(d.use, d.tier, margins=True))
