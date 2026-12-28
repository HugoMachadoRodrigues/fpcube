"""Overview of the study."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

from common import (CACHE, W, save)
from figures import (AQUA, AXIS, BLUE, BLUE_D, INK, INK2, MUTED, ORANGE, REF_D, VIOLET)

def workflow():
    """Fig. 2: what goes in, what is built, what is asked."""
    H = 4.55
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 70)
    ax.axis("off")

    def card(x, y, w, h, fc, ec, lw=0.9):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=1",
                fc=fc,
                ec=ec,
                lw=lw,
                mutation_aspect=0.7 * 100 / 70 * 0.7,
            )
        )

    def T(x, y, s, fs=6.7, c=INK2, b=False, **k):
        ax.text(
            x,
            y,
            s,
            fontsize=fs,
            color=c,
            fontweight="bold" if b else "normal",
            va=k.pop("va", "top"),
            linespacing=1.2,
            **k,
        )

    def arr(a, b, c=INK2, cs="arc3"):
        ax.annotate(
            "",
            b,
            xytext=a,
            arrowprops=dict(
                arrowstyle="-|>", color=c, lw=1.1, mutation_scale=9, connectionstyle=cs, shrinkA=0, shrinkB=0
            ),
        )

    for x, n, t in ((1, "1", "Public archives"), (33, "2", "One record per pasture"), (68, "3", "Three questions")):
        ax.text(
            x + 1.2,
            67.2,
            n,
            fontsize=8,
            fontweight="bold",
            color="white",
            ha="center",
            va="center",
            bbox=dict(boxstyle="circle,pad=.25", fc=INK, ec="none"),
        )
        T(x + 4, 67.2, t, 8.4, INK, True, va="center")
    src = [
        ("#8a6a1f", "Land cover and parcels", "CDL 2012–2025, tax parcels,\nofficial land use"),
        ("#3f8a3a", "Landsat and Sentinel-2", "30 m, every 2–3 days (HLS)"),
        (VIOLET, "Sentinel-1 radar", "20 m, every 6–12 days"),
        ("#2a62a8", "Daily weather", "PRISM, 4 km"),
        (REF_D, "Soil, terrain, wetlands", "gNATSGO, 3DEP, C-CAP"),
        ("#a8402a", "Hazards and condition", "Drought Monitor, hurricane\ntracks, USDA condition"),
    ]
    ys = [52.6, 43.2, 33.8, 24.4, 15.0, 4.2]
    hs = [10.4, 7.8, 7.8, 7.8, 7.8, 9.2]
    for (c, a, b), y, h in zip(src, ys, hs):
        card(1, y, 27, h, "white", c)
        ax.add_patch(Rectangle((1, y + 0.9), 1.1, h - 1.8, color=c, lw=0))
        T(3.4, y + h - 1.3, a, 7.1, INK, True)
        T(3.4, y + h - 4.3, b, 6.4)
    card(33, 4.2, 30, 58.8, "#f6f5f1", AXIS)
    for (c, _, _), y, h in zip(src, ys, hs):
        arr((28.3, y + h / 2), (32.8, y + h / 2), c)
    T(35, 61, "62 847 pasture fields, 0.98 Mha", 7.1, "#8a6a1f", True)
    T(35, 57.9, "mapped as pasture in ≥ 6 of 10 years,\nsplit at parcel boundaries, ≥ 2 ha", 6.4)
    T(35, 50.4, "Every image checked", 7.1, "#3f8a3a", True)
    T(35, 47.3, "cloud, haze and position tests;\nrejected records kept and flagged", 6.4)
    T(35, 39.8, "791 five-day periods, 24 variables", 7.1, INK, True)
    T(35, 36.7, "January 2016 to October 2026", 6.4)
    z = np.load(CACHE / "season.npz")
    x0, x1 = 36, 61
    for k, (v, c, lab, y) in enumerate(
        (
            (z["Central_ndvi"], "#3f8a3a", "NDVI", 25.5),
            (z["Central_rain"], "#2a62a8", "rain", 18.0),
            (z["Central_t"], "#a8402a", "temperature", 10.5),
        )
    ):
        v = v[73 * 5 :]
        xx = np.linspace(x0, x1, len(v))
        lo, hi = np.nanmin(v), np.nanmax(v)
        yy = y + (v - lo) / (hi - lo) * 5
        ok = np.isfinite(yy)
        if lab == "rain":
            ax.vlines(xx, y, yy, color=c, lw=0.45)
        else:
            ax.plot(xx[ok], yy[ok], color=c, lw=0.8)
        T(x0, y + 6.8, lab, 6.2, c, True, va="center")
    T(48.5, 8.6, "example: central Florida, 2021–2026", 6, MUTED, ha="center")
    Q = [
        (
            BLUE,
            "How green will it be?",
            "forecast of each field’s greenness,\n15 to 60 days ahead",
            "reference: the usual seasonal course",
        ),
        (
            ORANGE,
            "Which fields did an event reach?",
            "freeze, drought, extreme rain and\nhurricane, from the change in the field",
            "reference: a simple rule on two indices",
        ),
        (
            AQUA,
            "Will the county’s drought get worse?",
            "drought class four weeks ahead,\nfrom all fields of the county",
            "reference: past maps and rainfall",
        ),
    ]
    for i, (c, a, b, r_) in enumerate(Q):
        y = 48.2 - i * 17
        card(68, y, 31, 14.8, "white", c, 1.2)
        T(69.6, y + 13.3, f"Task {i + 1}", 6.4, c, True)
        T(69.6, y + 10.6, a, 7.1, INK, True)
        T(69.6, y + 7.6, b, 6.4)
        T(69.6, y + 2.6, r_, 6.1, MUTED)
        arr((63.3, y + 7.4), (67.8, y + 7.4), INK2)
    card(68, 4.2, 31, 7.6, "#eaf1fb", BLUE_D, 1)
    T(69.6, 10.7, "Open release", 7.1, BLUE_D, True)
    T(69.6, 7.7, "data on Zenodo, code in Python and R", 6.4)
    save(fig, "f02_workflow")
