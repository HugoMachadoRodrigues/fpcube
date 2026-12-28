"""Figures of the data set: opening, setting, land use, coverage, seasons, decade and physical consistency."""
import json

import cmcrameri.cm as cmc
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

from common import (CACHE, GOLD, ICE, REGC, REL, REVISION, W, F, fmap, geo, head, save)
from figures import (AQUA, AXIS, BLUE, BLUE_D, INK, INK2, LAND, MUTED, ORANGE, USDM_C, VIOLET)

def sees():
    """Fig. 1: satellite images before and after a season, a freeze and a hurricane, and the change per field."""
    g = geo()
    f = g["f"]
    m = np.load(CACHE / "fieldmaps.npz")
    se = np.load(CACHE / "season.npz")["mclim"]
    cols = [
        ("season", "The dry and the wet season", "Hardee County, near Ona", "freeze"),
        ("freeze", "The freeze of January 2018", "Marion County, near Ocala", ""),
        ("ian", "Hurricane Ian, 2022", "Sarasota and DeSoto counties", ""),
    ]
    dates = {
        "season": ("26 Feb 2025, dry season", "26 Jul 2025, wet season"),
        "freeze": ("4 Jan 2018, before", "24 Jan 2018, after"),
        "ian": ("4 Sep 2022, before", "30 Sep 2022, two days after"),
    }
    files = {"season": ("season_a", "season_b"), "freeze": ("freeze_a", "freeze_b"), "ian": ("ian_a", "ian_b")}
    val = {"season": se[:, 6] - se[:, 1], "freeze": m["freeze_excess"], "ian": m["ian_dmndwi"]}
    lab = {
        "season": "NDVI, July minus February\n(mean of 2016–2025)",
        "freeze": "NDVI change beyond the\nusual winter change",
        "ian": "rise of the water index MNDWI\nin the landfall period",
    }
    cm = {"season": (cmc.bam, 0.4), "freeze": (cmc.vik_r, 0.25), "ian": (cmc.broc_r, 0.3)}
    fig = plt.figure(figsize=(W, 7.1))
    w = 0.300
    h = w * W / 7.1
    x0 = 0.043
    gx = 0.0225
    ys = [0.683, 0.683 - h - 0.010, 0.683 - 2 * h - 0.020]
    for i, (k, t, sub, _) in enumerate(cols):
        x = x0 + i * (w + gx)
        for r in range(2):
            c = np.load(CACHE / f"chip_{files[k][r]}.npz")
            a = np.dstack([c["swir1"] / 0.40, c["nir"] / 0.46, c["red"] / 0.24])
            a = np.clip(np.nan_to_num(a), 0, 1) ** 0.85
            ax = fig.add_axes([x, ys[r], w, h])
            H = float(c["H"])
            X, Y = float(c["x"]), float(c["y"])
            ext = (X - H, X + H, Y - H, Y + H)
            ax.imshow(a, extent=ext, interpolation="lanczos")
            sub_ = f.cx[X - H : X + H, Y - H : Y + H]
            sub_.boundary.plot(ax=ax, color="white", linewidth=0.25, alpha=0.75)
            ax.set_xlim(X - H, X + H)
            ax.set_ylim(Y - H, Y + H)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_xlabel("")
            ax.set_ylabel("")
            for s in ax.spines.values():
                s.set_visible(False)
            ax.text(
                0.025,
                0.972,
                dates[k][r],
                transform=ax.transAxes,
                fontsize=6.6,
                color="white",
                va="top",
                fontweight="bold",
                bbox=dict(fc=(0, 0, 0, 0.62), ec="none", pad=2),
            )
            if r == 0:
                head(ax, "abc"[i], t, sub)
            if i == 0 and r == 0:
                ax.add_patch(Rectangle((X + H - 4000 - 500, Y - H + 450), 4000, 170, color="white", zorder=5))
                ax.text(
                    X + H - 2500,
                    Y - H + 800,
                    "4 km",
                    color="white",
                    fontsize=6.5,
                    ha="center",
                    fontweight="bold",
                    path_effects=[mpl.patheffects.withStroke(linewidth=1.5, foreground="black")],
                )
        ax = fig.add_axes([x, ys[2], w, h])
        ax.set_facecolor(LAND)
        d = f.cx[X - H : X + H, Y - H : Y + H]
        v = val[k][d.index.to_numpy()]
        cmap, l = cm[k]
        n = mpl.colors.Normalize(-l, l)
        d.plot(ax=ax, color="#d6d4cb", linewidth=0)
        q = np.isfinite(v)
        d[q].plot(ax=ax, color=cmap(n(v[q])), edgecolor="white", linewidth=0.2)
        ax.set_xlim(X - H, X + H)
        ax.set_ylim(Y - H, Y + H)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_xlabel("")
        ax.set_ylabel("")
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(AXIS)
        cax = fig.add_axes([x, ys[2] - 0.018, w, 0.009])
        q = fig.colorbar(mpl.cm.ScalarMappable(n, cmap), cax=cax, orientation="horizontal", extend="both")
        q.outline.set_visible(False)
        q.set_ticks([-l, 0, l])
        q.set_ticklabels([f"−{l:g}", "0", f"+{l:g}"])
        q.ax.tick_params(length=0, labelsize=6.2, pad=1.5)
        fig.text(x + w / 2, ys[2] - 0.038, lab[k], fontsize=6.6, color=INK, ha="center", va="top", linespacing=1.15)
    for r, t in enumerate(("satellite image, earlier", "satellite image, later", "what the cube records per field")):
        fig.text(
            0.026, ys[r] + h / 2, t, rotation=90, fontsize=7.2, color=INK, ha="center", va="center", fontweight="bold"
        )
    yk = 0.016
    for xk, col, t in (
        (0.05, "#5c9a28", "green: growing grass and trees"),
        (0.30, "#d88a6a", "orange and pink: dry or dormant grass, bare soil"),
        (0.665, "#16211a", "near black: water or very wet ground"),
    ):
        fig.patches.append(Rectangle((xk, yk - 0.004), 0.022, 0.012, transform=fig.transFigure, color=col))
        fig.text(xk + 0.028, yk + 0.002, t, fontsize=6.6, color=INK2, va="center")
    save(fig, "f01_sees")


# ---------------------------------------------------------------------------------------------------- setting
def setting():
    """Fig. 5: climate, soil and terrain of the fields."""
    g = geo()
    f = g["f"]
    c = pd.read_parquet(CACHE / "clim.parquet")
    N = mpl.colors
    fig, axs = plt.subplots(2, 3, figsize=(W, 4.55))
    fig.subplots_adjust(0.005, 0.01, 0.995, 0.905, 0.03, 0.30)
    dr = f.drainage_code.to_numpy(float)
    P = [
        (
            c.rain.to_numpy(),
            cmc.oslo_r,
            N.Normalize(1200, 1800),
            "mm per year",
            [1200, 1500, 1800],
            "both",
            "Rainfall",
            "wettest in the Panhandle",
        ),
        (
            c.tmin_jan.to_numpy(),
            cmc.vik,
            N.TwoSlopeNorm(8, 2, 14),
            "°C",
            [2, 8, 14],
            "both",
            "January night temperature",
            "coldest in the north",
        ),
        (
            dr,
            mpl.colors.ListedColormap(cmc.roma(np.linspace(0.08, 0.92, 7))),
            N.BoundaryNorm(np.arange(0.5, 8), 7),
            "drainage class",
            [1, 7],
            "neither",
            "Soil drainage",
            "poorly drained in the south",
        ),
        (
            f.hand_mean_m.to_numpy(),
            cmc.lapaz,
            N.LogNorm(0.3, 30),
            "m",
            [0.3, 1, 3, 10, 30],
            "both",
            "Height above the nearest stream",
            "dark blue: lowest in the landscape",
        ),
        (
            f.soc0_100_gm2.to_numpy() / 1000,
            cmc.lajolla_r,
            N.LogNorm(3, 60),
            "kg C m⁻²",
            [3, 10, 30, 60],
            "both",
            "Soil organic carbon, top metre",
            "higher on the wet soils of the south",
        ),
        (
            100 * f.wetland_frac_500m.to_numpy(),
            cmc.devon_r,
            N.Normalize(0, 60),
            "% within 500 m",
            [0, 30, 60],
            "max",
            "Wetland around each field",
            "most in the south and centre",
        ),
    ]
    for ax, l, (v, cm, n, lab, tk, ex, t, s) in zip(axs.ravel(), "abcdef", P):
        fmap(
            fig,
            ax,
            v,
            cm,
            n,
            lab,
            ticks=tk,
            extend=ex,
            s=0.6,
            ticklabels=["excessive", "very poor"] if "class" in lab else [f"{q:g}".replace("-", "−") for q in tk],
        )
        head(ax, l, t, s, pad=1)
    save(fig, "f05_setting")


# ---------------------------------------------------------------------------------------------------- land use
def landuse():
    """Fig. 10: official land use inside the fields, and where the official pasture is."""
    S = json.loads((REL / "validation/summary.json").read_text())["stats"]["reference_landuse"]
    grp = [
        ("pasture", ["pasture"], "#4f8f3a"),
        ("crops", ["crops"], "#d9b44a"),
        ("livestock facilities\nand other farms", ["specialty_farms", "rural_open"], "#c98a5b"),
        ("rangeland, forest,\nwetland", ["rangeland", "forest", "wetland"], "#7fb0a3"),
        (
            "residential, urban,\nmining, other",
            ["rural_residential", "urban", "mining_reclaimed", "water", "barren", "no_reference"],
            "#c9c7bf",
        ),
    ]
    D = {
        "NWFWMD": "Northwest Florida",
        "SRWMD": "Suwannee River",
        "SJRWMD": "St. Johns River",
        "SWFWMD": "Southwest Florida",
        "SFWMD": "South Florida",
    }
    rows = (
        [("all", S["all"], "Tiers A and B")]
        + [("tier", S["tier"][t], f"Tier {t}") for t in "AB"]
        + [("size", v, k.replace("--", "–").replace("$\\geq$", "≥ ")) for k, v in S["size"].items()]
        + [("district", S["district"][k], D[k]) for k in D if k in S["district"]]
    )
    fig = plt.figure(figsize=(W, 3.75))
    ax = fig.add_axes([0.165, 0.17, 0.445, 0.70])
    y = 0
    last = None
    yt = []
    for kind, v, name in rows:
        if last and kind != last:
            y += 0.7
        x = 0
        for lab, ks, col in grp:
            q = 100 * sum(v[k] for k in ks)
            ax.barh(y, q, left=x, color=col, height=0.8, edgecolor="white", linewidth=0.7)
            if lab == "pasture":
                ax.text(
                    q / 2, y, f"{q:.0f} %", color="white", ha="center", va="center", fontsize=6.8, fontweight="bold"
                )
            x += q
        yt.append((y, name))
        last = kind
        y += 1
    ax.set_yticks([a for a, _ in yt], [b for _, b in yt])
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of field area (%)")
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    head(
        ax,
        "a",
        "What the official maps show inside the fields",
        "land use mapped from aerial photographs, 2019–2023",
        x=-68,
    )
    ax.legend(
        handles=[Patch(color=c, label=l) for l, _, c in grp],
        loc="upper left",
        bbox_to_anchor=(-0.36, -0.135),
        ncol=5,
        fontsize=6.1,
        handlelength=0.9,
        handleheight=0.9,
        columnspacing=0.9,
        handletextpad=0.4,
    )
    a = fig.add_axes([0.665, 0.30, 0.32, 0.32 * W / 3.75 * 1.0])
    a.set_aspect("equal")
    om = S["omission"]
    share = [round(100 * om[k]) for k in ("in_fields", "recovered_tier_c", "cdl_lt_persistence", "cdl_never")]
    labels = [(BLUE, "in fields of tiers A and B"), (AQUA, "in fields of tier C"),
              ("#e3b98f", "labelled pasture by the satellite\nmap in only 1–5 of ten years"),
              ("#cf7f4f", "never labelled pasture by it"),
              ("#d2d0c8", "removed by the woody, parcel,\nsize or selection rules")]
    parts = [(n, c, t) for n, (c, t) in zip(share + [100 - sum(share)], labels)]
    k = 0
    for n, col, _ in parts:
        for _i in range(n):
            a.add_patch(
                FancyBboxPatch(
                    (k % 10 + 0.09, 9 - k // 10 + 0.09),
                    0.82,
                    0.82,
                    boxstyle="round,pad=0,rounding_size=.14",
                    fc=col,
                    ec="none",
                )
            )
            k += 1
    a.set_xlim(0, 10)
    a.set_ylim(0, 10)
    a.axis("off")
    a.set_position([0.655, 0.42, 0.335, 0.45])
    head(a, "b", "Where the official pasture is",
         f"100 squares = {om['reference_pasture_kha']:.0f} thousand hectares", x=-2)
    yy = 0.375
    for n, col, t in parts:
        nl = t.count("\n")
        fig.patches.append(Rectangle((0.668, yy - 0.012), 0.016, 0.026, transform=fig.transFigure, color=col))
        fig.text(0.695, yy + 0.016, f"{n} %", fontsize=6.8, fontweight="bold", color=INK, va="top")
        fig.text(0.745, yy + 0.016, t, fontsize=6.5, color=INK2, va="top", linespacing=1.1)
        yy -= 0.05 + 0.035 * nl + 0.008
    save(fig, "f10_landuse")


# ---------------------------------------------------------------------------------------------------- coverage
def coverage():
    """Fig. 11: observations per year, observed and filled periods by month, and the error of filled values."""
    c = pd.read_csv(CACHE / "coverage.csv").set_index("year")
    m = pd.read_csv(CACHE / "monthly.csv", index_col=0)
    fig, axs = plt.subplots(2, 2, figsize=(W, 4.7))
    fig.subplots_adjust(0.075, 0.09, 0.93, 0.905, 0.36, 0.62)
    ax = axs[0, 0]
    h = ["//////" if y == 2026 else "" for y in c.index]
    ax.bar(c.index, c.L30, color=BLUE, width=0.8, edgecolor="white", lw=0.6, hatch=h)
    ax.bar(c.index, c.S30, bottom=c.L30, color=AQUA, width=0.8, edgecolor="white", lw=0.6, hatch=h)
    tot = c.L30 + c.S30
    for y, t in ((2017, "Sentinel-\n2B joins"), (2022, "Landsat 9\njoins"), (2025, "Sentinel-2C\njoins")):
        ax.annotate(
            t,
            (y, tot[y]),
            xytext=(-9 if y == 2017 else 0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=6,
            color=INK2,
            linespacing=1,
        )
    ax.legend(
        handles=[Patch(color=AQUA, label="Sentinel-2"), Patch(color=BLUE, label="Landsat 8 and 9")],
        loc="upper left",
        handlelength=0.9,
        handleheight=0.9,
        borderaxespad=0,
    )
    ax.set_ylim(0, 86)
    ax.set_ylabel("Usable days per field")
    head(
        ax,
        "a",
        "Clear optical views tripled in ten years",
        "mean days per field and year; hatched: to October",
        x=-26,
    )
    ax = axs[0, 1]
    ax.bar(c.index, c.radar, color=VIOLET, width=0.8, edgecolor="white", lw=0.6, hatch=h)
    ax.set_ylim(0, 52)
    ax.set_ylabel("Radar days per field")
    ax.annotate(
        "Sentinel-1B stops,\nDecember 2021",
        (2021.55, 38.3),
        xytext=(2022.3, 44),
        fontsize=6,
        color=INK2,
        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6),
        linespacing=1,
    )
    head(ax, "b", "Radar sees through cloud, less often", "Sentinel-1 days per field and year", x=-26)
    for a in axs[0]:
        a.grid(axis="x", visible=False)
        a.set_xticks(range(2016, 2027, 2))
    ax = axs[1, 0]
    x = np.arange(1, 13)
    n = 100 - m.obs - m.gap
    ax.axvspan(5.5, 9.5, color="#e3edf8", lw=0, zorder=0)
    ax.text(7.5, 103, "wet season", ha="center", fontsize=6.2, color=BLUE_D, va="bottom")
    ax.bar(x, m.obs, 0.8, color="#4f8f3a")
    ax.bar(x, m.gap, 0.8, bottom=m.obs, color="#b5d3a4")
    ax.bar(x, n, 0.8, bottom=m.obs + m.gap, color="#dddbd3")
    for i in (1, 8):
        ax.text(
            i,
            m.obs[i] / 2,
            f"{m.obs[i]:.0f}",
            ha="center",
            va="center",
            color="white",
            fontsize=6.3,
            fontweight="bold",
        )
    for v, t in ((m.obs[12] / 2, "seen"), (m.obs[12] + m.gap[12] / 2, "filled"), (98.6, "empty")):
        ax.annotate(
            t,
            (12.5, v),
            xytext=(2, 0),
            textcoords="offset points",
            fontsize=6.5,
            color=INK2,
            va="center",
            annotation_clip=False,
        )
    ax.set_xticks(x, list("JFMAMJJASOND"))
    ax.set_xlim(0.5, 12.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("5-day periods (%)")
    ax.grid(axis="x", visible=False)
    head(ax, "c", "Clouds hide pastures in summer", "optical composites by month, 2016–2026", pad=11, x=-26)
    ax = axs[1, 1]
    g = pd.read_csv(REVISION / "interp_error_by_gap_season.csv")
    for s, col, t in (("Jun-Sep", ORANGE, "June–September"), ("Oct-May", BLUE, "October–May")):
        q = g[g.season == s]
        ax.plot(q.gap_days, q.rmse, "o-", color=col, ms=4, mec="white", mew=0.6)
        ax.annotate(
            t,
            (q.gap_days.iloc[2], q.rmse.iloc[2]),
            xytext=(0, 8 if s[0] == "J" else -13),
            textcoords="offset points",
            color=col,
            fontsize=6.6,
            fontweight="bold",
            ha="center",
        )
    ax.set_ylim(0, 0.06)
    ax.set_xlim(3, 32)
    ax.set_xticks(range(5, 31, 5))
    ax.set_xlabel("Length of the gap (days)")
    ax.set_ylabel("NDVI error (RMSE)")
    head(
        ax,
        "d",
        "Filled values are less certain in long gaps",
        "error of interpolation in artificial gaps",
        pad=11,
        x=-26,
    )
    save(fig, "f11_coverage")


# ---------------------------------------------------------------------------------------------------- season
def season():
    """Fig. 12: the mean year of greenness and rain."""
    z = np.load(CACHE / "season.npz")
    t = pd.DatetimeIndex(z["time"])
    mc = z["mclim"]
    fig = plt.figure(figsize=(W, 4.7))
    n = mpl.colors.Normalize(0.35, 0.8)
    for i, (m, t_) in enumerate(((1, "February"), (4, "May"), (7, "August"), (10, "November"))):
        ax = fig.add_axes([0.005 + i * 0.249, 0.615, 0.243, 0.315])
        fmap(fig, ax, mc[:, m], cmc.bamako_r, n, "", s=0.45, bar=False)
        ax.text(0.06, 0.42, t_, transform=ax.transAxes, fontsize=8, fontweight="bold", color=INK)
        ax.text(0.06, 0.33, f"median {np.nanmedian(mc[:, m]):.2f}", transform=ax.transAxes, fontsize=6.5, color=INK2)
        if i == 0:
            head(
                ax,
                "a",
                "Florida's pastures brown in winter and green up with the summer rain",
                "mean NDVI of each field, 2016–2025; February is the statewide minimum and August the maximum",
                pad=0,
            )
    cax = fig.add_axes([0.30, 0.578, 0.4, 0.013])
    q = fig.colorbar(mpl.cm.ScalarMappable(n, cmc.bamako_r), cax=cax, orientation="horizontal", extend="both")
    q.outline.set_visible(False)
    q.ax.tick_params(length=0, labelsize=6.3, pad=1.5)
    q.set_ticks([0.4, 0.5, 0.6, 0.7, 0.8])
    fig.text(0.292, 0.584, "less green", ha="right", va="center", fontsize=6.6, color=INK2)
    fig.text(0.708, 0.584, "greener  (NDVI)", ha="left", va="center", fontsize=6.6, color=INK2)
    b = (t.day_of_year - 1) // 5
    ok = (t.year <= 2025) & (b < 73)
    xx = pd.Timestamp("2021-01-01") + pd.to_timedelta(np.arange(73) * 5 + 2, unit="D")
    ax = [fig.add_axes([0.07, 0.06, 0.40, 0.36]), fig.add_axes([0.575, 0.06, 0.40, 0.36])]
    ends = []
    for r, col in REGC.items():
        s = (
            pd.Series(np.where(z[r + "_n"] >= 30, z[r + "_ndvi"], np.nan)[ok])
            .groupby(b[ok])
            .mean()
            .rolling(5, center=True, min_periods=1)
            .mean()
        )
        ax[0].plot(xx, s, color=col, lw=1.6)
        ends.append((s.iloc[-1], r, col))
        q = pd.Series(z[r + "_rain"][ok]).groupby(b[ok]).mean().rolling(7, center=True, min_periods=1).mean() / 5
        ax[1].plot(xx, q, color=col, lw=1.6)
    ax[0].legend(
        handles=[Line2D([], [], color=c, lw=1.8, label=r) for r, c in REGC.items()],
        loc="upper left",
        bbox_to_anchor=(0, 1.02),
        fontsize=6.4,
        handlelength=1.3,
        labelspacing=0.3,
    )
    for a in ax:
        a.xaxis.set_major_locator(mpl.dates.MonthLocator((1, 3, 5, 7, 9, 11)))
        a.xaxis.set_major_formatter(mpl.dates.DateFormatter("%b"))
        a.set_xlim(xx[0], xx[-1])
        a.axvspan(pd.Timestamp("2021-06-01"), pd.Timestamp("2021-09-30"), color="#e3edf8", lw=0, zorder=0)
        a.grid(axis="x", visible=False)
    ax[1].text(pd.Timestamp("2021-08-01"), 0.2, "wet season", fontsize=6.3, color=BLUE_D, ha="center")
    ax[1].set_ylim(0)
    ax[0].set_ylabel("Median NDVI")
    ax[1].set_ylabel("Rain (mm per day)")
    head(ax[0], "b", "The green season is shorter in the north", "mean course of the year, observed values", x=-26)
    head(ax[1], "c", "The south has the sharpest wet season", "mean rainfall at the fields", x=-26)
    save(fig, "f12_season")


# ---------------------------------------------------------------------------------------------------- decade
def decade():
    """Fig. 13: 2016-2026 in one page."""
    z = np.load(CACHE / "decade.npz")
    t = pd.DatetimeIndex(z["time"])
    mo = pd.PeriodIndex(z["months"], freq="M")
    e = z["edges"]
    fig = plt.figure(figsize=(W, 5.6))
    gs = GridSpec(
        5,
        1,
        figure=fig,
        left=0.105,
        right=0.90,
        top=0.93,
        bottom=0.055,
        height_ratios=[0.30, 2.1, 0.85, 1.05, 0.6],
        hspace=0.30,
    )
    D = lambda s: pd.Timestamp(s)
    x0, x1 = D("2016-01-01"), D("2026-10-31")
    ax = fig.add_subplot(gs[0])
    lf = F._landfalls()
    lf = lf[lf.time <= x1]
    ax.set_ylim(0, 1)
    grp = []
    for tt, nm in zip(lf.time, lf.name):
        if grp and (tt - grp[-1][0]).days < 95:
            grp[-1][1].append(nm.title())
        else:
            grp.append((tt, [nm.title()]))
    for tt in lf.time:
        ax.plot(tt, 0.12, "v", ms=4.5, color=VIOLET, mec="white", mew=0.4)
    for i, (tt, n) in enumerate(grp):
        ax.text(
            tt,
            0.42,
            "\n".join(n[::-1]) if len(n) < 4 else "\n".join(n[::-1]),
            fontsize=6,
            color=INK2,
            ha="center",
            va="bottom",
            linespacing=0.98,
        )
    ax.axis("off")
    ax.text(
        -0.012,
        0.12,
        "hurricane\nlandfalls",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=6.6,
        color=VIOLET,
        linespacing=1,
    )
    ax1 = fig.add_subplot(gs[1])
    xe = np.r_[mo.start_time.to_numpy(), (mo[-1] + 1).start_time.to_datetime64()]
    n = mpl.colors.Normalize(-1.6, 1.6)
    ax1.set_facecolor("#dddbd3")
    im = ax1.pcolormesh(xe, e, np.ma.masked_invalid(z["hov"]), cmap="BrBG", norm=n, rasterized=True)
    ax1.set_ylabel("Latitude (°N)")
    ax1.set_ylim(26, 31)
    ax1.grid(False)
    cax = fig.add_axes([0.915, ax1.get_position().y0 + 0.02, 0.012, ax1.get_position().height - 0.04])
    q = fig.colorbar(im, cax=cax, extend="both")
    q.outline.set_visible(False)
    q.set_ticks([-1.5, 0, 1.5])
    q.set_ticklabels(["−1.5 s.d.\nbrowner", "usual\nNDVI", "+1.5 s.d.\ngreener"])
    q.ax.tick_params(length=0, labelsize=6.2, pad=2)
    ax2 = fig.add_subplot(gs[2])
    r = pd.Series(z["rain"], index=t).rolling(12, min_periods=12).sum()
    b = (t.day_of_year - 1) // 5
    an = r - r.groupby(b).transform("mean")
    ax2.fill_between(t, 0, an.clip(lower=0), color="#3b73b9", lw=0)
    ax2.fill_between(t, 0, an.clip(upper=0), color=GOLD, lw=0)
    ax2.axhline(0, color=INK2, lw=0.5)
    ax2.set_ylabel("60-day rain\nanomaly (mm)")
    ax2.text(
        1.012, 0.80, "wetter", transform=ax2.transAxes, fontsize=6.4, color="#3b73b9", fontweight="bold", va="center"
    )
    ax2.text(1.012, 0.16, "drier", transform=ax2.transAxes, fontsize=6.4, color=GOLD, fontweight="bold", va="center")
    ax3 = fig.add_subplot(gs[3])
    u = pd.read_parquet(REL / "labels/usdm_county_weekly.parquet")
    u["valid_start"] = pd.to_datetime(u.valid_start)
    cnt = geo()["f"].groupby("county_fips").area_ha.sum()
    u["w"] = u.county_fips.map(cnt).fillna(0)
    s = {
        c: (u[c] * u.w).groupby(u.valid_start).sum() / u.w.groupby(u.valid_start).sum()
        for c in ("D0", "D1", "D2", "D3", "D4")
    }
    for c, col in zip(s, USDM_C[1:]):
        ax3.fill_between(s[c].index, 0, s[c], color=col, lw=0)
    ax3.set_ylim(0, 100)
    ax3.set_ylabel("Field area in\ndrought (%)")
    for i, (c, l) in enumerate((("D0", "D0 dry"), ("D1", "D1"), ("D2", "D2"), ("D3", "D3"), ("D4", "D4 worst"))):
        ax3.add_patch(
            Rectangle(
                (1.012, 0.06 + 0.185 * i),
                0.016,
                0.13,
                transform=ax3.transAxes,
                fc=USDM_C[1 + i],
                ec=AXIS,
                lw=0.3,
                clip_on=False,
            )
        )
        ax3.text(1.034, 0.125 + 0.185 * i, l, transform=ax3.transAxes, fontsize=6.2, color=INK2, va="center")
    ax4 = fig.add_subplot(gs[4])
    ax4.bar(t, 100 * z["frost"], width=9, color=ICE, align="edge")
    ax4.set_ylim(0, 100)
    ax4.set_ylabel("Fields\n≤ 2 °C (%)")
    k = int(np.argmax(np.where(t.year == 2018, z["frost"], 0)))
    ax4.annotate(
        "January 2018",
        (t[k], 100 * z["frost"][k]),
        xytext=(-4, 1),
        ha="right",
        textcoords="offset points",
        fontsize=6.3,
        color=INK2,
    )
    for a in (ax, ax1, ax2, ax3, ax4):
        a.set_xlim(x0, x1)
    for a in (ax1, ax2, ax3, ax4):
        a.xaxis.set_major_locator(mpl.dates.YearLocator())
        a.xaxis.set_major_formatter(mpl.dates.DateFormatter("%Y"))
        a.yaxis.set_label_coords(-0.062, 0.5)
        a.grid(axis="y", visible=False)
    for a in (ax1, ax2, ax3):
        a.tick_params(labelbottom=False)
    fig.text(
        0.012,
        1.0,
        "Ten years of Florida's pastures: greenness against rain, drought, freezes and hurricanes",
        fontsize=8.2,
        fontweight="bold",
        color=INK,
        va="center",
    )
    save(fig, "f13_decade")


# ---------------------------------------------------------------------------------------------------- physical
def physical():
    """Fig. 14: rain, radar and ground reports against the record of the fields."""
    z = np.load(CACHE / "phys.npz")
    fig = plt.figure(figsize=(W, 4.6))
    gs = GridSpec(2, 2, figure=fig, left=0.08, right=0.985, top=0.90, bottom=0.085, hspace=0.72, wspace=0.30)
    ax = fig.add_subplot(gs[0, 0])
    x = np.linspace(-2.25, 2.25, 10)
    q = z["q"]
    g_ = np.isfinite(q[:, 1])
    ax.fill_between(x[g_], q[g_, 0], q[g_, 2], color="#3f8a3a", alpha=0.18, lw=0)
    ax.plot(x[g_], q[g_, 1], "-", color="#3f8a3a", lw=1.8)
    ax.scatter(
        x[g_],
        q[g_, 1],
        s=14 + 70 * q[g_, 3] / np.nanmax(q[:, 3]),
        color="#3f8a3a",
        edgecolor="white",
        lw=0.8,
        zorder=4,
    )
    ax.axhline(0, color=INK2, lw=0.5)
    ax.axvline(0, color=INK2, lw=0.5)
    ax.set_ylim(-2.1, 2.1)
    ax.set_xlim(-1.6, 1.6)
    ax.set_xlabel("60-day rain, s.d. from the field's mean")
    ax.set_ylabel("NDVI, s.d. from the usual value")
    ax.text(0.98, 0.05, f"r = {float(z['r']):.2f}", transform=ax.transAxes, ha="right", fontsize=7, fontweight="bold")
    ax.grid(False)
    ax.text(
        0.03,
        0.93,
        "line: median; band:\nmiddle half; dot size: number of pairs",
        transform=ax.transAxes,
        fontsize=6.2,
        color=INK2,
        va="top",
        linespacing=1.1,
    )
    head(ax, "a", "Wetter springs are greener", "April and May, 3.4 million field and period pairs", x=-28)
    ax = fig.add_subplot(gs[0, 1])
    d = z["dvv"]
    d = d[np.isfinite(d)]
    bi = np.linspace(-1, 3, 61)
    h, _ = np.histogram(d, bi)
    ce = (bi[1:] + bi[:-1]) / 2
    ax.bar(ce, 100 * h / len(d), width=bi[1] - bi[0], color=np.where(ce > 0, VIOLET, "#c9c7bf"), lw=0)
    ax.axvline(0, color=INK2, lw=0.7)
    me = np.median(d)
    ax.axvline(me, color=INK, lw=0.9, ls=(0, (2, 1.5)))
    ax.annotate(
        f"median +{me:.1f} dB",
        (me, ax.get_ylim()[1] * 0.98),
        xytext=(5, 0),
        textcoords="offset points",
        va="top",
        fontsize=6.8,
        fontweight="bold",
    )
    ax.text(
        0.985,
        0.55,
        f"stronger echo after rain\nin {100 * (d > 0).mean():.0f} % of fields",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=6.8,
        color=VIOLET,
    )
    ax.set_xlabel("Radar echo (VV), wet minus dry periods (dB)")
    ax.set_ylabel("Fields (%)")
    ax.grid(axis="x", visible=False)
    head(
        ax,
        "b",
        "Radar responds to rain in almost every field",
        "periods with ≥ 25 mm against periods with ≤ 1 mm",
        x=-24,
    )
    ax = fig.add_subplot(gs[1, :])
    n = pd.read_parquet(CACHE / "nass.parquet")
    n = n[n.sel].sort_values("week")
    s = lambda v: (v - v.mean()) / v.std()
    wk = n.week.reset_index(drop=True)
    br = (wk.diff().dt.days > 30).cumsum()
    for col, c in (("ca", "#8a6a1f"), ("x", "#3f8a3a")):
        v = s(n[col]).reset_index(drop=True)
        for _, i in wk.groupby(br).groups.items():
            if len(i) > 3:
                ax.plot(wk[i], v[i].rolling(3, center=True, min_periods=1).mean(), color=c, lw=1.3)
    ax.axhline(0, color=INK2, lw=0.5)
    ax.set_ylabel("Standard deviations")
    ax.set_ylim(-4.0, 3.2)
    ax.xaxis.set_major_locator(mpl.dates.YearLocator())
    ax.grid(axis="x", visible=False)
    ax.set_xlim(pd.Timestamp("2016-01-01"), pd.Timestamp("2026-11-01"))
    ax.legend(
        handles=[
            Line2D(
                [], [], color="#3f8a3a", lw=1.8, label="greenness seen by satellite (statewide median NDVI anomaly)"
            ),
            Line2D([], [], color="#8a6a1f", lw=1.8, label="pasture condition reported from the ground (USDA survey)"),
        ],
        loc="lower left",
        ncol=2,
        fontsize=6.5,
        handlelength=1.4,
        borderaxespad=0.1,
    )
    ax.text(
        0.995,
        0.95,
        f"r = {np.corrcoef(n.x, n.ca)[0, 1]:.2f}, {len(n)} weeks",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7,
        fontweight="bold",
    )
    head(
        ax,
        "c",
        "The satellite record and weekly ground reports of pasture condition move together",
        "both relative to the usual value for the time of year; three-week means",
        x=-28,
    )
    save(fig, "f14_physical")
