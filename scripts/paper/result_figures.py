"""Figures of the events and of the benchmark: Ian, the freeze, Tasks 1 to 3 and the synthesis."""

import cmcrameri.cm as cmc
import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

from common import (ALIGNED, BENCH, CACHE, KIND, REL, REVISION, W, fmap, geo, head, save)
from figures import (AQUA, BLUE, BLUE_L, HAND_C, INK, INK2, LAND, MUTED, ORANGE, REF_D, REF_L, STROKE,
                     map_axes, num)

def _track(ax, label=True):
    tr = pd.read_parquet(REL / "labels/hurricane_tracks_florida.parquet")
    tr = tr[tr.storm_id == "AL092022"].sort_values("time")
    f = geo()["f"]
    g = gpd.GeoSeries(gpd.points_from_xy(tr.lon, tr.lat), crs=4326).to_crs(f.crs)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    ax.plot(g.x, g.y, color=INK, lw=1.3, zorder=5)
    lf = pd.read_parquet(REL / "labels/hurricane_landfalls.parquet")
    lf = lf[(lf.storm_id == "AL092022") & (lf.status == "HU")]
    gl = gpd.GeoSeries(gpd.points_from_xy(lf.lon, lf.lat), crs=4326).to_crs(f.crs)
    ins = gl.within(geo()["st"].buffer(20000).iloc[0]).to_numpy()
    lf, gl = lf[ins], gl[ins]
    i = int(np.argmax(lf.vmax_kt.to_numpy()))
    ax.plot(gl.x.iloc[i], gl.y.iloc[i], "o", ms=4.5, color="white", mec=INK, mew=1, zorder=6)
    ax.annotate(
        "landfall\n28 September" if label else "",
        (gl.x.iloc[i], gl.y.iloc[i]),
        xytext=(-6, -1),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=6.4,
        color=INK,
        path_effects=STROKE,
        linespacing=1,
    )
    ax.set_xlim(xl)
    ax.set_ylim(yl)


def ian():
    """Fig. 15: Hurricane Ian."""
    m = np.load(CACHE / "fieldmaps.npz")
    fig = plt.figure(figsize=(W, 6.0))
    N = mpl.colors
    ax = fig.add_axes([0.0, 0.575, 0.49, 0.365])
    fmap(
        fig,
        ax,
        m["ian_rain"].astype(float),
        cmc.lapaz_r,
        N.Normalize(0, 400),
        "mm of rain, 26 Sep–5 Oct 2022",
        s=0.8,
        ticks=[0, 200, 400],
        extend="max",
        cb=(0.04, 0.12, 0.38, 0.03),
    )
    _track(ax)
    head(
        ax, "a", "Ian soaked a band across the peninsula", "rain at each field and the track of the storm", pad=0, x=6
    )
    d = m["ian_dmndwi"]
    ax = fig.add_axes([0.50, 0.575, 0.49, 0.365])
    g = geo()
    g["st"].plot(ax=ax, color=LAND, edgecolor="#a9a7a0", linewidth=0.4)
    ok = np.isfinite(d)
    lo = ok & (d <= 0.1)
    hi = ok & (d > 0.1)
    ax.scatter(g["x"][~ok], g["y"][~ok], s=0.3, color="#dedcd4", lw=0, rasterized=True)
    ax.scatter(g["x"][lo], g["y"][lo], s=0.5, color="#a9c4dd", lw=0, rasterized=True)
    ax.scatter(g["x"][hi], g["y"][hi], s=3.2, color="#c2371f", lw=0, rasterized=True)
    map_axes(ax, g["st"].total_bounds, 0.01)
    _track(ax, False)
    for i, (c_, t) in enumerate(
        (
            ("#c2371f", f"MNDWI up by more than 0.1\n({num(hi.sum())} fields)"),
            ("#a9c4dd", "seen, no such rise"),
            ("#dedcd4", "not seen through cloud"),
        )
    ):
        ax.add_patch(
            Rectangle((0.03, 0.30 - 0.085 * i - (0.045 if i else 0)), 0.026, 0.045, transform=ax.transAxes, color=c_)
        )
        ax.text(
            0.07,
            0.322 - 0.085 * i - (0.045 if i else 0),
            t,
            transform=ax.transAxes,
            fontsize=6.4,
            color=INK2,
            va="center",
            linespacing=1.05,
        )
    head(ax, "b", "Wetter fields lay near the storm's path", "optical images of 26–30 September", pad=0, x=6)
    lab = {
        "le1": ("low: ≤ 1 m", HAND_C[0]),
        "1to3": ("1–3 m", HAND_C[1]),
        "ge3": ("high: ≥ 3 m", HAND_C[2]),
        "lt50mm": ("little rain (< 50 mm)", REF_L),
    }
    ax = fig.add_axes([0.07, 0.085, 0.36, 0.355])
    io = pd.read_csv(ALIGNED / "ian_optical_periods.csv", parse_dates=["period"])
    su = pd.read_csv(ALIGNED / "ian_optical_summary.csv")
    su = su[su.threshold == 0.1].set_index("group")
    for k in ("lt50mm", "ge3", "1to3", "le1"):
        x = io[(io.group == k) & io.period.between("2022-08-20", "2022-11-10")].sort_values("period")
        dd = (x.period - pd.Timestamp("2022-09-26")).dt.days
        ax.plot(dd, x.s10, color=lab[k][1], marker="o", ms=2.8, mec="white", mew=0.4, lw=1.4)
        ax.plot([0, 0], su.loc[k, ["lo", "hi"]].to_numpy(float), color=lab[k][1], lw=1)
    ax.axvline(0, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax.set_ylim(-0.6, 25)
    ax.set_xlim(-33, 48)
    ax.set_xticks([-30, -15, 0, 15, 30, 45])
    ax.set_xlabel("Days from the landfall period")
    ax.set_ylabel("Fields with a water signal (%)")
    ax.annotate(
        f"{su.loc['le1', 'share']:.0f} % of the\nlow fields",
        (0, su.loc["le1", "share"]),
        xytext=(-8, 8),
        textcoords="offset points",
        ha="right",
        fontsize=6.8,
        color=HAND_C[0],
        fontweight="bold",
        linespacing=1.05,
    )
    ax.legend(
        handles=[Line2D([], [], color=c_, marker="o", ms=3, label=t) for t, c_ in lab.values()],
        loc="upper right",
        bbox_to_anchor=(1.04, 1.03),
        fontsize=6.2,
        handlelength=1.1,
        title="≥ 200 mm of rain,\nheight above stream",
        title_fontsize=6.2,
        labelspacing=0.3,
        alignment="left",
    )
    head(ax, "c", "The optical signal: brief, in low fields", "MNDWI rise above 0.1; bars: 95 % interval", x=-24)
    ax = fig.add_axes([0.655, 0.085, 0.33, 0.355])
    p = pd.read_csv(REVISION / "ian_equal_interval_pairs.csv")
    rng = np.random.default_rng(1)
    G = [
        ("HAND <= 1 m, >= 200 mm", "low fields\n≤ 1 m", HAND_C[0]),
        ("HAND 1-3 m, >= 200 mm", "1–3 m", HAND_C[1]),
        ("HAND >= 3 m, >= 200 mm", "high fields\n≥ 3 m", HAND_C[2]),
        ("< 50 mm", "little rain\n< 50 mm", REF_L),
    ]
    for i, (k, t, c_) in enumerate(G):
        x = p[(p.group == k) & ~p.ian]
        ax.scatter(100 * x.share_drop_gt3db, i + rng.uniform(-0.2, 0.2, len(x)), s=9, color="#c9c7bf", lw=0)
        y = p[(p.group == k) & p.ian].share_drop_gt3db.iloc[0] * 100
        ax.scatter([y], [i], s=46, color="#c2371f", edgecolor="white", lw=0.7, zorder=4)
        ax.annotate(
            f"{y:.1f} %",
            (y, i),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=6.6,
            color="#c2371f",
            fontweight="bold",
        )
    ax.set_yticks(range(4), [t for _, t, _ in G])
    ax.set_ylim(3.5, -0.55)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.2, 6.9)
    ax.set_xlabel("Fields with a radar drop > 3 dB (%)")
    ax.scatter([], [], s=40, color="#c2371f", label="across Ian")
    ax.scatter([], [], s=9, color="#c9c7bf", label="other 12-day pairs")
    ax.legend(loc="lower right", fontsize=6.4, handletextpad=0.2, borderaxespad=0)
    head(ax, "d", "The radar signal: again in low fields", "change between two passes 12 days apart", x=-48)
    save(fig, "f15_ian")


def freeze():
    """Fig. 16: the freeze of January 2018."""
    m = np.load(CACHE / "fieldmaps.npz")
    z = np.load(CACHE / "freeze_traj.npz")
    N = mpl.colors
    fig = plt.figure(figsize=(W, 5.6))
    ax = fig.add_axes([0.0, 0.555, 0.49, 0.38])
    fmap(
        fig,
        ax,
        m["tmin18"].astype(float),
        cmc.vik,
        N.TwoSlopeNorm(2, -4, 10),
        "mean night minimum (°C)",
        s=0.8,
        ticks=[-4, 2, 10],
        extend="both",
        cb=(0.04, 0.12, 0.38, 0.03),
        ticklabels=["−4", "2", "10"],
    )
    head(
        ax,
        "a",
        "The cold: 15–19 January 2018",
        f"{num((m['tmin18'] <= 2).sum())} fields at 2 °C or lower",
        pad=0,
        x=6,
    )
    e = m["freeze_excess"].astype(float)
    ax = fig.add_axes([0.50, 0.555, 0.49, 0.38])
    fmap(
        fig,
        ax,
        e,
        cmc.vik_r,
        N.Normalize(-0.2, 0.2),
        "NDVI change minus the usual change",
        s=0.8,
        ticks=[-0.2, 0, 0.2],
        extend="both",
        cb=(0.04, 0.12, 0.38, 0.03),
        ticklabels=["−0.2", "0", "+0.2"],
    )
    head(
        ax,
        "b",
        "The response: browning almost everywhere",
        "fields at 2 °C or lower with enough clear images",
        pad=0,
        x=6,
    )
    ax = fig.add_axes([0.075, 0.075, 0.45, 0.345])
    x = z["x"]
    ax.axvspan(0, 5, color="#d5e6f1", lw=0)
    ax.fill_between(x, z["lo"], z["hi"], color=ORANGE, alpha=0.14, lw=0)
    ax.plot(x, z["m"], color=ORANGE, marker="o", ms=3, mec="white", mew=0.4)
    ax.plot(x, z["u"], color=REF_D, lw=1.4, ls=(0, (3, 1.4)))
    ax.set_xticks([-60, -30, 0, 30, 60], ["16 Nov", "16 Dec", "15 Jan", "14 Feb", "16 Mar"])
    ax.set_xlim(-61, 61)
    ax.set_ylabel("NDVI")
    ax.text(2.5, 0.615, "freeze", ha="center", fontsize=6.6, color="#2d6f93", fontweight="bold")
    ax.set_ylim(0.3, 0.64)
    ax.text(-10, 0.335, "winter 2017–18", color=ORANGE, fontsize=6.9, fontweight="bold", ha="right")
    ax.text(
        59,
        0.557,
        "same fields,\nother winters",
        color=REF_D,
        fontsize=6.9,
        fontweight="bold",
        ha="right",
        va="bottom",
        linespacing=1.05,
    )
    ax.grid(axis="x", visible=False)
    head(
        ax,
        "c",
        "Deeper winter browning than in other years",
        "median of the cold fields; band: middle half in 2018",
        x=-28,
    )
    ax = fig.add_axes([0.625, 0.075, 0.36, 0.345])
    v = e[np.isfinite(e)]
    bi = np.linspace(-0.25, 0.15, 41)
    h, _ = np.histogram(np.clip(v, bi[0], bi[-1]), bi)
    ce = (bi[1:] + bi[:-1]) / 2
    ax.bar(ce, 100 * h / len(v), width=bi[1] - bi[0], color=np.where(ce < 0, ORANGE, "#c9c7bf"), lw=0)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xticks([-0.2, -0.1, 0, 0.1])
    ax.set_xlabel("NDVI change minus the usual change")
    ax.set_ylabel("Fields (%)")
    ax.grid(axis="x", visible=False)
    ax.text(
        0.03,
        0.95,
        f"{100 * (v < 0).mean():.0f} %",
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        color=ORANGE,
        va="top",
    )
    ax.text(
        0.03,
        0.80,
        "of fields fell\nbelow zero",
        transform=ax.transAxes,
        fontsize=6.8,
        color=INK2,
        va="top",
        linespacing=1.1,
    )
    head(ax, "d", "Nine in ten browned more than usual", f"one value per field, n = {num(len(v))}", x=-24)
    save(fig, "f16_freeze")


STY = {
    "persistence": (REF_D, (0, (3, 1.4)), "no change"),
    "climatology": (REF_L, "-", "usual value"),
    "anomaly_persistence": ("#7d7b74", (0, (1, 1.1)), "usual value plus\nlast anomaly"),
    "lightgbm": (BLUE, "-", "LightGBM"),
    "transformer": (ORANGE, "-", "transformer"),
}


def task1():
    """Fig. 17: greenness forecast."""
    r = pd.read_csv(BENCH / "task1_results.csv")
    ab = pd.read_csv(REVISION / "task1_ablation.csv")
    r = pd.concat([r, ab[ab.model == "anomaly persistence"].assign(model="anomaly_persistence")])
    L = [15, 30, 45, 60]
    fig = plt.figure(figsize=(W, 5.3))
    ax = fig.add_axes([0.075, 0.585, 0.33, 0.315])
    ends = []
    for m, (c, ls, t) in STY.items():
        d = r[(r.split == "test") & (r.model == m)].sort_values("horizon_days")
        ax.plot(d.horizon_days, d.rmse, color=c, ls=ls, marker="o", ms=3.6, mec="white", mew=0.5, lw=1.6)
        if m in ("lightgbm",):
            ax.fill_between(d.horizon_days, d.rmse_lo, d.rmse_hi, color=c, alpha=0.13, lw=0)
        ends.append((d.rmse.iloc[-1], c, t))
    for (y, c, t), yl in zip(ends, (0.1425, 0.0995, 0.1165, 0.0855, 0.0935)):
        ax.annotate(
            t,
            (60, yl),
            xytext=(5, 0),
            textcoords="offset points",
            fontsize=6.7,
            color=c,
            fontweight="bold",
            va="center",
            annotation_clip=False,
            linespacing=0.95,
        )
    ax.set_xticks(L)
    ax.set_xlim(12, 62)
    ax.set_ylim(0.05, 0.15)
    ax.set_xlabel("Days ahead")
    ax.set_ylabel("NDVI error (RMSE)")
    head(ax, "a", "Models beat the simple rules", "test years 2025–2026; band: 95 % interval, LightGBM", x=-28)
    ax = fig.add_axes([0.655, 0.585, 0.33, 0.315])
    for m, o in (("lightgbm", -1.6), ("transformer", 1.6)):
        c = STY[m][0]
        for sp, oo in (("test", -0.75), ("test_spatial", 0.75)):
            d = r[(r.split == sp) & (r.model == m)].sort_values("horizon_days")
            x = d.horizon_days + o + oo
            ax.vlines(x, 100 * d.skill_lo, 100 * d.skill_hi, color=c, lw=1, alpha=0.55)
            ax.plot(x, 100 * d.skill_vs_ref, "o", color=c, mfc=c if sp == "test" else "white", ms=4.2, mec=c, mew=1)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.text(10.5, -3, "no better than the usual value", fontsize=6.3, color=INK2, va="top")
    ax.set_xticks(L)
    ax.set_xlim(10, 65)
    ax.set_ylim(-16, 90)
    ax.set_xlabel("Days ahead")
    ax.set_ylabel("Error removed (skill, %)")
    ax.legend(
        handles=[
            Line2D([], [], color=BLUE, marker="o", ls="", ms=4, label="LightGBM"),
            Line2D([], [], color=ORANGE, marker="o", ls="", ms=4, label="transformer"),
            Line2D([], [], color=INK2, marker="o", ls="", ms=4, label="later years"),
            Line2D([], [], color=INK2, marker="o", mfc="white", ls="", ms=4, label="and unseen counties"),
        ],
        ncol=2,
        loc="upper right",
        bbox_to_anchor=(1.02, 1.03),
        handletextpad=0.1,
        columnspacing=0.7,
        fontsize=6.2,
    )
    head(ax, "b", "The advantage fades with time", "and holds in counties never used for training", x=-28)
    ax = fig.add_axes([0.215, 0.075, 0.38, 0.335])
    M = [
        "anomaly persistence",
        "M1 NDVI history",
        "M2 + season",
        "M3 + EVI, NDMI",
        "M4 + weather",
        "M5 + Sentinel-1",
        "M6 + soil and terrain",
    ]
    lab = [
        "Usual value plus last anomaly",
        "Greenness history",
        "+ time of year",
        "+ EVI and NDMI",
        "+ weather",
        "+ radar",
        "+ soil and terrain",
    ]
    q = ab[ab.split == "test"].pivot(index="model", columns="horizon_days", values="skill_vs_ref").loc[M] * 100
    n = mpl.colors.TwoSlopeNorm(0, -60, 60)
    cm = plt.get_cmap("RdBu")
    ax.set_xlim(0, 4)
    ax.set_ylim(7, 0)
    for i in range(7):
        for j in range(4):
            v = q.iloc[i, j]
            ax.add_patch(
                FancyBboxPatch(
                    (j + 0.04, i + 0.06),
                    0.92,
                    0.88,
                    boxstyle="round,pad=0,rounding_size=.08",
                    fc=cm(n(np.clip(v, -60, 60))),
                    ec="none",
                    mutation_aspect=1,
                )
            )
            ax.text(
                j + 0.5,
                i + 0.5,
                f"{v:+.0f}".replace("-", "−"),
                ha="center",
                va="center",
                fontsize=7.2,
                color="white" if abs(v) > 38 else INK,
                fontweight="bold",
            )
    ax.set_xticks(np.arange(4) + 0.5, [f"{h} days" for h in L])
    ax.set_yticks(np.arange(7) + 0.5, lab)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=2)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    head(
        ax,
        "c",
        "The season and the weather carry the skill",
        "skill (%) of LightGBM as inputs are added, by days ahead",
        pad=14,
        x=-84,
    )
    ax = fig.add_axes([0.705, 0.075, 0.28, 0.335])
    cp = pd.read_csv(REVISION / "task1_common_population.csv")
    cp = cp[cp.split == "test"]
    for m, c, ls, t, dy in (
        ("M6 + soil and terrain", BLUE, "-", "LightGBM", 9),
        ("anomaly persistence", "#7d7b74", (0, (1, 1.1)), "usual value plus\nlast anomaly", 9),
        ("persistence", REF_D, (0, (3, 1.4)), "no change", 0),
    ):
        x = cp[cp.model == m].sort_values("horizon_days")
        ax.plot(
            x.horizon_days, 100 * x.skill_vs_ref, color=c, ls=ls, marker="o", ms=3.6, mec="white", mew=0.5, lw=1.6
        )
        if m[0] == "M":
            ax.fill_between(x.horizon_days, 100 * x.skill_lo, 100 * x.skill_hi, color=c, alpha=0.13, lw=0)
    ax.text(47, 40, "LightGBM", color=BLUE, fontsize=6.7, fontweight="bold")
    ax.text(
        62.5, -42, "last anomaly", color="#7d7b74", fontsize=6.7, fontweight="bold", ha="right", va="center"
    )
    ax.text(43, -66, "no change", color=REF_D, fontsize=6.7, fontweight="bold", ha="right")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylim(-110, 80)
    ax.set_xticks(L)
    ax.set_xlim(12, 63)
    ax.set_xlabel("Days ahead")
    ax.set_ylabel("Skill (%)")
    head(ax, "d", "Same result on a fixed sample", f"{num(cp.n.iloc[0])} dates scored at all leads", pad=14, x=-24)
    save(fig, "f17_task1")


def task2():
    """Fig. 18: event exposure."""
    b = pd.read_csv(ALIGNED / "task2_buffered.csv")
    k = pd.read_csv(ALIGNED / "task2_kind_buffered.csv")
    ru = pd.read_csv(ALIGNED / "task2_results.csv")
    ru = ru[
        (ru.model == "rule_dNDVI_dMNDWI")
        & (ru.experiment == "leave_one_event_out")
        & ~ru.event_id.astype(str).str.startswith("pooled_")
    ]
    sb = pd.read_csv(ALIGNED / "task2_buffered_summary.csv").set_index("kind")
    sk = pd.read_csv(ALIGNED / "task2_kind_buffered_summary.csv").set_index("kind")
    order = ["freeze", "drought", "extreme_rain", "hurricane"]
    rng = np.random.default_rng(4)
    fig = plt.figure(figsize=(W, 3.95))
    for p, (d, s, t, sub, l) in enumerate(
        (
            (
                b,
                sb,
                "Other events of the same kind seen in training",
                "freezes and drought onsets are recognised",
                "a",
            ),
            (k, sk, "This kind of event never seen in training", "little is left once the kind is unknown", "b"),
        )
    ):
        ax = fig.add_axes([0.135 + p * 0.455, 0.155, 0.39, 0.70])
        ax.axvspan(0, 0.5, color="#f1f0eb", lw=0, zorder=0)
        ax.axvline(0.5, color=INK2, lw=0.8, ls=(0, (3, 2)))
        for i, kd in enumerate(order):
            v = d[~d.event_id.astype(str).str.startswith("pooled_") & (d.kind == kd)].auroc.dropna().to_numpy()
            c = KIND[kd][1]
            ax.scatter(v, i + 0.17 + rng.uniform(-0.13, 0.13, len(v)), s=11, color=c, alpha=0.42, lw=0)
            m, lo, hi = s.loc[kd, ["median", "lo", "hi"]]
            assert abs(np.median(v) - m) < 1e-6
            ax.plot([lo, hi], [i - 0.18] * 2, color=c, lw=3.2, alpha=0.5, solid_capstyle="round")
            ax.plot(m, i - 0.18, "o", ms=7, color=c, mec="white", mew=1, zorder=4)
            ax.annotate(
                f"{m:.2f}",
                (m, i - 0.18),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                fontsize=7.2,
                fontweight="bold",
                color=c,
            )
            rm = ru[ru.kind == kd].auroc.median()
            ax.plot(rm, i - 0.18, "D", ms=4, mfc="white", mec=INK2, mew=1, zorder=5)
        ax.set_yticks(range(4), [f"{KIND[q][0]}\n{int(s.loc[q, 'count'])} events" for q in order] if p == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(3.5, -0.62)
        ax.set_xlim(0, 1.02)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5\nchance", "0.75", "1\nperfect"])
        ax.grid(axis="y", visible=False)
        head(ax, l, t, sub, x=-60 if p == 0 else -2)
    fig.text(0.545, 0.045, "Separation of exposed and unexposed fields (AUROC)", ha="center", fontsize=7, color=INK2)
    fig.legend(
        handles=[
            Line2D([], [], marker="o", ls="", ms=3.4, color=MUTED, alpha=0.6, label="one event"),
            Line2D([], [], marker="o", ms=6, color=MUTED, lw=3, label="median and 95 % interval, LightGBM"),
            Line2D([], [], marker="D", ls="", ms=4, mfc="white", mec=INK2, label="median, simple rule"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.545, -0.012),
        ncol=3,
        fontsize=6.4,
        handletextpad=0.4,
        columnspacing=1.6,
    )
    save(fig, "f18_task2")


def task3():
    """Fig. 19: county drought."""
    r = pd.read_csv(BENCH / "task3_results.csv")
    r = r[r.split == "test"].set_index("model")
    z = pd.read_csv(REVISION / "task3_sensitivity.csv")
    z = z[
        (z.split == "test")
        & (z.model == "transition climatology + rainfall")
        & (z.metric == "auroc")
        & z.minus.isna()
    ].iloc[0]
    r.loc["cr", ["auroc_worse", "auroc_worse_lo", "auroc_worse_hi"]] = [z.value, z.lo_month, z.hi_month]
    P = [
        ("transition_climatology", "#8f8d86", "Usual change of the map"),
        ("cr", ORANGE, "… and county rainfall"),
        ("lightgbm_usdm_only", BLUE_L, "LightGBM, map history"),
        ("lightgbm_with_fields", BLUE, "LightGBM, with the fields"),
        ("attention_mil", AQUA, "Attention, with the fields"),
    ]
    fig = plt.figure(figsize=(W, 5.5))
    ax = fig.add_axes([0.215, 0.60, 0.27, 0.30])
    ax.axvspan(0.3, 0.5, color="#f1f0eb", lw=0)
    ax.axvline(0.5, color=INK2, lw=0.8, ls=(0, (3, 2)))
    for i, (m, c, t) in enumerate(P):
        v, lo, hi = r.loc[m, ["auroc_worse", "auroc_worse_lo", "auroc_worse_hi"]].astype(float)
        ax.plot([lo, hi], [i, i], color=c, lw=3.2, alpha=0.5, solid_capstyle="round")
        ax.plot(v, i, "o", ms=6.5, color=c, mec="white", mew=0.9, zorder=4)
        ax.annotate(f"{v:.2f}", (0.955, i), fontsize=7, fontweight="bold", color=INK, va="center")
    ax.set_yticks(range(5), [t for *_, t in P])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(4.5, -0.5)
    ax.set_xlim(0.4, 1.03)
    ax.set_xticks([0.5, 0.7, 0.9], ["0.5\nchance", "0.7", "0.9"])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Ranking of worsening counties (AUROC)")
    head(
        ax,
        "a",
        "Fields help over the drought map alone",
        "not over its usual change or rainfall; bars: 95 % interval",
        x=-88,
    )
    ax = fig.add_axes([0.625, 0.60, 0.36, 0.30])
    c = pd.read_csv(REVISION / "task3_pr_curves.csv")
    e = pd.read_csv(REVISION / "task3_extra.csv")
    e = e[e.split == "test"].set_index("model")
    for m, col, t in (
        ("transition climatology", "#8f8d86", "usual change"),
        ("USDM only", BLUE_L, "map history"),
        ("transition climatology + rainfall", ORANGE, "usual change and rainfall"),
        ("USDM + rainfall + vegetation and radar", BLUE, "with the fields"),
    ):
        x = c[c.model == m]
        x = x[x.recall >= 0.03]
        ax.plot(x.recall, x.precision, color=col, lw=1.4)
        ax.plot(
            e.loc[m, "recall_at_thr"],
            e.loc[m, "precision_at_thr"],
            "o",
            ms=5.5,
            color=col,
            mec="white",
            mew=0.9,
            zorder=5,
        )
    bl = e.base_rate_worse.iloc[0]
    ax.axhline(bl, color=INK2, lw=0.8, ls=(0, (1, 1.4)))
    ax.text(0.99, bl - 0.02, "warning always", fontsize=6.3, color=INK2, ha="right", va="top")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.85)
    ax.set_xlabel("Share of worsenings found (recall)")
    ax.set_ylabel("Share of warnings\nthat were right (precision)")
    ax.legend(
        handles=[
            Line2D([], [], color=c_, lw=1.8, label=f"{t} ({e.loc[m, 'auprc_worse']:.2f})")
            for m, c_, t in (
                ("transition climatology + rainfall", ORANGE, "usual change and rainfall"),
                ("USDM + rainfall + vegetation and radar", BLUE, "LightGBM, with the fields"),
                ("transition climatology", "#8f8d86", "usual change"),
                ("USDM only", BLUE_L, "LightGBM, map history"),
            )
        ],
        loc="upper right",
        fontsize=6.2,
        handlelength=1.3,
        labelspacing=0.3,
        title="area under the curve in brackets",
        title_fontsize=6.1,
        borderaxespad=0,
    )
    head(ax, "b", "More worsenings found, many false alarms", "dots: threshold set on 2023–2024", x=-36)
    ax = fig.add_axes([0.075, 0.085, 0.545, 0.335])
    d = pd.read_parquet(BENCH / "task3_predictions.parquet")
    d["valid_start"] = pd.to_datetime(d.valid_start)
    g = d[d.split == "test"].groupby("valid_start")
    ob = 100 * g.direction.apply(lambda v: (v == 2).mean())
    ax.fill_between(ob.index, 0, ob, color="#e8b9a4", lw=0, step="mid")
    for m, col in (("lightgbm_with_fields", BLUE), ("transition_climatology", "#8f8d86")):
        ax.plot(100 * g[f"p_worse_{m}"].mean(), color=col, lw=1.7)
    ax.set_ylim(0, 100)
    ax.set_xlim(ob.index[0], ob.index[-1])
    ax.xaxis.set_major_locator(mpl.dates.MonthLocator((1, 4, 7, 10)))
    ax.xaxis.set_major_formatter(mpl.dates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.set_ylabel("Counties (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(
        handles=[
            Patch(color="#e8b9a4", label="worse four weeks later"),
            Line2D([], [], color=BLUE, lw=1.8, label="mean probability, LightGBM with the fields"),
            Line2D([], [], color="#8f8d86", lw=1.8, label="mean probability, usual change"),
        ],
        loc="upper right",
        bbox_to_anchor=(1.01, 1.02),
        fontsize=6.3,
        handlelength=1.3,
    )
    head(
        ax,
        "c",
        "The largest waves of drought were underestimated",
        "share of counties that worsened, by map date",
        x=-28,
    )
    ax = fig.add_axes([0.71, 0.085, 0.275, 0.335])
    k = pd.read_csv(REVISION / "task3_calibration.csv")
    k = k[k.split == "test"]
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=(0, (1, 1.4)))
    ax.fill_between([0, 0.6], [0, 0.6], 0.6, color="#f6ece7", lw=0)
    ax.text(0.015, 0.585, "worse than forecast", fontsize=6.4, color="#a0522d", va="top")
    ax.text(0.585, 0.02, "better than forecast", fontsize=6.4, color=INK2, ha="right")
    for m, col in (
        ("transition climatology", "#8f8d86"),
        ("transition climatology + rainfall", ORANGE),
        ("USDM + rainfall + vegetation and radar", BLUE),
    ):
        x = k[k.model == m].sort_values("bin")
        ax.plot(x.mean_predicted, x.observed_rate, color=col, marker="o", ms=3.4, mec="white", mew=0.5, lw=1.4)
    ax.set_xlim(0, 0.6)
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    head(ax, "d", "Probabilities are too low", "colours as in b; ten bins", x=-24)
    save(fig, "f19_task3")


def synth():
    """Fig. 20: what the fields add to each question."""
    r = pd.read_csv(BENCH / "task1_results.csv")
    r = r[(r.split == "test") & (r.model == "lightgbm")].set_index("horizon_days")
    sb = pd.read_csv(ALIGNED / "task2_buffered_summary.csv").set_index("kind")
    ru = pd.read_csv(ALIGNED / "task2_results.csv")
    ru = (
        ru[
            (ru.model == "rule_dNDVI_dMNDWI")
            & (ru.experiment == "leave_one_event_out")
            & ~ru.event_id.astype(str).str.startswith("pooled_")
        ]
        .groupby("kind")
        .auroc.median()
    )
    t3 = pd.read_csv(REVISION / "task3_sensitivity.csv")
    t3 = t3[(t3.split == "test") & (t3.metric == "auroc") & t3.minus.isna()].set_index("model")
    G, Y, R_ = "#3f8a3a", "#d39a1e", "#b5402a"
    f3 = t3.loc["USDM + all field evidence"]
    S = [
        ("Greenness 15 days ahead", r, 15, "clear gain", G),
        ("Greenness 30 days ahead", r, 30, "clear gain", G),
        ("Greenness 60 days ahead", r, 60, "smaller gain", Y),
    ]
    A = [
        ("Freeze", *sb.loc["freeze", ["median", "lo", "hi"]], ru["freeze"], "recognised", G),
        (
            "Drought onset",
            *sb.loc["drought", ["median", "lo", "hi"]],
            ru["drought"],
            "recognised, little\nbeyond the rule",
            G,
        ),
        ("Extreme rain", *sb.loc["extreme_rain", ["median", "lo", "hi"]], ru["extreme_rain"], "weak", Y),
        ("Hurricane", *sb.loc["hurricane", ["median", "lo", "hi"]], ru["hurricane"], "not recognised", R_),
        ("against models of past maps", f3.value, f3.lo_month, f3.hi_month, t3.loc["USDM only"].value, "gain", G),
        (
            "against their usual change",
            f3.value,
            f3.lo_month,
            f3.hi_month,
            t3.loc["transition climatology"].value,
            "no shown gain",
            R_,
        ),
        (
            "… and rainfall",
            f3.value,
            f3.lo_month,
            f3.hi_month,
            t3.loc["transition climatology + rainfall"].value,
            "no shown gain",
            R_,
        ),
    ]
    fig = plt.figure(figsize=(W, 5.4))
    L, wd = 0.285, 0.50

    def rows(ax, data, x1):
        for i, (nm, m, lo, hi, ref, v, c) in enumerate(data):
            ax.plot([lo, hi], [i, i], color=c, lw=5, alpha=0.25, solid_capstyle="round")
            ax.annotate("", (m, i), xytext=(ref, i), arrowprops=dict(arrowstyle="-", color=c, lw=1.8), zorder=3)
            ax.plot(ref, i, "D", ms=5, mfc="white", mec=INK2, mew=1.1, zorder=7 if abs(ref - m) < 0.02 else 5)
            ax.plot(m, i, "o", ms=8, color=c, mec="white", mew=1, zorder=6)
            ax.text(
                1.03, i, v, transform=ax.get_yaxis_transform(), fontsize=7.4, fontweight="bold", color=c, va="center"
            )
        ax.set_yticks(range(len(data)), [d[0] for d in data])
        ax.tick_params(axis="y", length=0, labelsize=7.2, labelcolor=INK)
        ax.set_ylim(len(data) - 0.5, -0.5)
        ax.grid(axis="y", visible=False)

    ax = fig.add_axes([L, 0.765, wd, 0.145])
    rows(
        ax,
        [
            (n, 100 * d.loc[h, "skill_vs_ref"], 100 * d.loc[h, "skill_lo"], 100 * d.loc[h, "skill_hi"], 0, v, c)
            for n, d, h, v, c in S
        ],
        0,
    )
    ax.set_xlim(-5, 82)
    ax.set_xlabel("Error removed relative to the usual value (skill, %)", labelpad=2)
    head(ax, "a", "How green will the field be?", "reference: the usual value for the time of year", x=-117, pad=2)
    ax = fig.add_axes([L, 0.44, wd, 0.19])
    rows(ax, A[:4], 1)
    ax.axvline(0.5, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=0)
    ax.set_xlim(0.18, 0.95)
    ax.set_xlabel("Separation of exposed and unexposed fields (AUROC; 0.5 = chance)", labelpad=2)
    head(
        ax,
        "b",
        "Which fields did an extreme event reach?",
        "reference: a simple rule on the change of NDVI and MNDWI",
        x=-117,
        pad=2,
    )
    ax = fig.add_axes([L, 0.145, wd, 0.15])
    rows(ax, A[4:], 1)
    ax.axvline(0.5, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=0)
    ax.set_xlim(0.18, 0.95)
    ax.set_xlabel("Ranking of counties that worsen (AUROC; 0.5 = chance)", labelpad=2)
    head(
        ax,
        "c",
        "Will the county's drought get worse in four weeks?",
        "reference: a forecast without the pasture fields",
        x=-117,
        pad=2,
    )
    fig.legend(
        handles=[
            Line2D([], [], marker="D", ls="", ms=5, mfc="white", mec=INK2, label="simple reference"),
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                ms=7,
                color=MUTED,
                label="with the satellite and weather record of the fields",
            ),
            Line2D([], [], lw=5, color=MUTED, alpha=0.35, label="95 % interval"),
        ],
        loc="lower center",
        ncol=3,
        fontsize=6.7,
        bbox_to_anchor=(0.5, 0.0),
        columnspacing=1.6,
        handletextpad=0.5,
    )
    save(fig, "f20_synthesis")
