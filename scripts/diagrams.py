"""Diagrams for the manuscript and the READMEs: the field delineation, the processing workflow, the
release data model and the benchmark design. They share the style of scripts/figures.py (180 mm wide, Helvetica, same
palette). scripts/paper/draw.py draws the figures of the paper by number and calls three of them.

python scripts/diagrams.py [workflow delineation benchmark_design data_model] [--release v1.3]
python scripts/diagrams.py readme      # 1600 px copies of the README figures in assets/readme

Numbers come from the release (fields.parquet, delineation_stats.json, cube.zarr) where they are drawn; the text of
the boxes repeats the rules of the manuscript.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figures import (AQUA, BLUE, GROUP_COL, INK, INK2, MUTED, ORANGE, REF_D, VIOLET, W, num, save)  # noqa: E402

from fpcube import config  # noqa: E402

MM = 1 / 25.4
C_FIELDS = "#8a6a1f"            # land cover and parcels (ochre)
C_STATIC = REF_D                # soil, terrain, wetlands
C_OPT = GROUP_COL["optical"]
C_RAD = VIOLET
C_WX = GROUP_COL["weather"]
C_LAB = "#a8432a"               # labels (brick)
C_OUT = "#2b2a27"               # release, checks and access
PT = 0.3528                     # mm per point
MONO = ["Menlo", "DejaVu Sans Mono"]


def canvas(h_mm):
    fig = plt.figure(figsize=(W, h_mm * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 180)
    ax.set_ylim(0, h_mm)
    ax.axis("off")
    return fig, ax


def tint(col, a):
    """Colour `col` mixed with white, `a` = share of the colour."""
    c = np.array(plt.matplotlib.colors.to_rgb(col))
    return plt.matplotlib.colors.to_hex(1 - a * (1 - c))


def block_h(body, fs=5.4, tfs=5.9, ls=1.3, title=True):
    n = body.count("\n") + 1 if body else 0
    return (tfs * PT * 1.15 + 0.9 if title else 0) + n * fs * PT * ls


def box(ax, x, y, w, h, title, body, col, fc="white", lw=0.6, fs=5.4, tfs=5.9, tcol=None, ls=1.3, pad=1.7,
        valign="center", z=3, ec=None, round_=1.2, bcol=INK2, foot=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={round_}", fc=fc,
                                ec=ec or col, lw=lw, zorder=z))
    bh = block_h(body, fs, tfs, ls, bool(title)) + (fs * PT * ls + 0.8 if foot else 0)
    top = y + h / 2 + bh / 2 if valign == "center" else y + h - pad
    if title:
        ax.text(x + pad, top, title, fontsize=tfs, fontweight="bold", color=tcol or col, va="top", ha="left",
                zorder=z + 1)
        top -= tfs * PT * 1.15 + 0.9
    if body:
        ax.text(x + pad, top, body, fontsize=fs, color=bcol, va="top", ha="left", linespacing=ls, zorder=z + 1)
        top -= (body.count("\n") + 1) * fs * PT * ls + 0.8
    if foot:
        ax.text(x + pad, top, foot, fontsize=fs - 0.6, color=INK, va="top", ha="left", family=MONO, zorder=z + 1)


def arrow(ax, pts, col, lw=0.7, ls="-", ms=5.5, z=2):
    """Polyline through `pts` with an arrow head at the end."""
    pts = np.asarray(pts, float)
    if len(pts) > 2:
        ax.plot(pts[:-1, 0], pts[:-1, 1], color=col, lw=lw, ls=ls, zorder=z, solid_capstyle="butt",
                solid_joinstyle="miter")
    ax.add_patch(FancyArrowPatch(tuple(pts[-2]), tuple(pts[-1]), arrowstyle="-|>", mutation_scale=ms, color=col,
                                 lw=lw, linestyle=ls, shrinkA=0, shrinkB=0, zorder=z))


def chip(ax, x, y, h, col, title, body, fs=5.4, tfs=5.9):
    """Source chip: a coloured bar and a name with a short description, as in the source list of Fig. 2."""
    ax.add_patch(FancyBboxPatch((x, y + 1.0), 1.5, h - 2.0, boxstyle="round,pad=0,rounding_size=0.5", fc=col,
                                ec="none", zorder=3))
    bh = block_h(body, fs, tfs)
    top = y + h / 2 + bh / 2
    ax.text(x + 3.2, top, title, fontsize=tfs, fontweight="bold", color=INK, va="top", ha="left", zorder=4)
    ax.text(x + 3.2, top - tfs * PT * 1.15 - 0.9, body, fontsize=fs, color=INK2, va="top", ha="left",
            linespacing=1.3, zorder=4)


# --------------------------------------------------------------------------------------------------------------------
def workflow(rel):
    """From public archives to the release: one lane per source, columns for the processing stages."""
    f = _fields(rel)
    n_fields, mha = len(f), f.area_ha.sum() / 1e6
    cube = _cube_dims(rel)
    H = 118.0
    fig, ax = canvas(H)
    xA, xB, xC, xD, xE = 0.0, 34.0, 75.5, 115.5, 148.5
    wA, wB, wC, wD, wE = 31.5, 38.5, 37.0, 28.5, 31.5
    top = H - 9.5
    for x, t in [(xA + 3.8, "Public archives"), (xB, "Per field and acquisition"),
                 (xC, "Screening and 5-day composites"), (xD, "Release files"), (xE, "Checks and access")]:
        ax.text(x, H - 3.2, t.upper(), fontsize=5.2, color=MUTED, fontweight="bold", va="center", ha="left")
    ax.plot([0, 180], [H - 6.2, H - 6.2], color="#d9d7cf", lw=0.5)

    lanes = [("fields", C_FIELDS, 19.0), ("static", C_STATIC, 13.0), ("optical", C_OPT, 19.5),
             ("radar", C_RAD, 13.0), ("weather", C_WX, 13.0), ("labels", C_LAB, 16.0)]
    gap = 2.0
    Y = {}
    y = top
    for k, col, h in lanes:
        y -= h
        Y[k] = (y, h)
        ax.add_patch(Rectangle((0, y), xE - 4.5, h, fc=tint(col, 0.07), ec="none", zorder=0))
        y -= gap

    def mid(k):
        return Y[k][0] + Y[k][1] / 2

    def lane_box(k, x, w, title, body, col, inset=1.4, **kw):
        y0, h = Y[k]
        box(ax, x, y0 + inset, w, h - 2 * inset, title, body, col, **kw)

    src = {
        "fields": ("Land cover and parcels", "CDL 2012–2025, 30 m\nFDOR tax parcels 2025\nFLUCCS land use, WorldCover"),
        "static": ("Soil, terrain, wetlands", "gNATSGO, 3DEP, C-CAP"),
        "optical": ("Landsat + Sentinel-2 (HLS)", "LP DAAC, Planetary Computer\n30 m, every 2–3 days"),
        "radar": ("Sentinel-1 RTC", "Planetary Computer\n20 m, every 6–12 days"),
        "weather": ("PRISM daily weather", "4 km, daily"),
        "labels": ("Drought, condition, storms", "US Drought Monitor, county\nNASS Crop Progress, state\nHURDAT2, NHC best tracks"),
    }
    for k, col, h in lanes:
        chip(ax, xA + 0.6, Y[k][0], Y[k][1], col, *src[k])

    lane_box("fields", xB, wB, "Persistent pasture",
             "pasture or hay in ≥ 6 of 10 CDL years;\nwoody in ≥ 2 of 2012–2016 removed;\n"
             "split by parcel into parts ≥ 2 ha", C_FIELDS)
    lane_box("fields", xC, wC, "Fields and tiers",
             "A  grazing-land parcels\nB  other parcels, pasture ≥ 9.5 of 10 yr\n"
             "C  official pasture, open, CDL woody/wet\nfields with land-use change dropped", C_FIELDS)
    y0, h = Y["static"]
    box(ax, xB, y0 + 1.4, xC + wC - xB, h - 2.8, "Field attributes",
        "majority soil map unit, water storage and organic carbon to 1 m;\n"
        "slope, TWI, HAND; wetland share in the field and in a 500 m ring", C_STATIC)
    lane_box("optical", xB, wB, "Field means per granule",
             "Fmask-clear pixels, 15 m inward buffer;\n6 bands; NDVI, EVI, NDMI, MNDWI, NBR;\n"
             "geometric shift against a reference", C_OPT)
    lane_box("optical", xC, wC, "Screen, then composite",
             "used if ≥ max(3, 0.3 n) clear pixels,\nshift ≤ 1 px, reflectance in [−0.01, 1],\n"
             "blue ≤ 0.25; median per period; gaps\n≤ 30 days interpolated and flagged", C_OPT)
    lane_box("radar", xB, wB, "Field means per acquisition",
             "border noise masked (IPF < 2.90);\n20 m inward buffer; VV, VH, VH/VV", C_RAD)
    lane_box("radar", xC, wC, "Composite", "mean of linear γ⁰ per period,\nthen decibels", C_RAD)
    lane_box("weather", xB, wB, "Field value per day", "PRISM cell at the field's\nrepresentative point", C_WX)
    lane_box("weather", xC, wC, "Composite", "5-day sums (rain) and means\n(temperature, VPD)", C_WX)
    y0, h = Y["labels"]
    box(ax, xB, y0 + 1.4, xC + wC - xB, h - 2.8, "Kept at their own unit and date",
        "weekly county drought classes D0–D4 and severity index (USDM);\n"
        "weekly Florida pasture condition (NASS); every storm within 3° of\n"
        "Florida, with landfalls (derived for storms not yet in HURDAT2)", C_LAB)

    # release files
    yf0, yf1 = Y["static"][0] + 1.4, Y["fields"][0] + Y["fields"][1] - 1.4
    box(ax, xD, yf0, wD, yf1 - yf0, "Fields",
        f"{num(n_fields)} fields, {mha:.2f} Mha;\ngeometry (EPSG:5070),\nattributes and flags;\n"
        "parent field in v1.0", C_OUT, lw=0.8, foot="fields.parquet\nlineage.parquet")
    yc0, yc1 = Y["weather"][0] + 1.4, Y["optical"][0] + Y["optical"][1] - 1.4
    box(ax, xD, yc0, wD, yc1 - yc0, "Composites",
        f"field × {cube['time']} periods ×\n{cube['vars']} variables, observation\ncounts and gap flag",
        C_OUT, lw=0.8, foot="cube.zarr\ncomposites/YYYY.parquet", valign="top", pad=2.2)
    # the per-acquisition tables in the lower part of the same column
    yo = Y["weather"][0] + 1.4
    ax.plot([xD + 1.7, xD + wD - 1.7], [yo + 17.6, yo + 17.6], color="#d9d7cf", lw=0.5, zorder=4)
    box(ax, xD, yo, wD, 17.4, "Observations", "one row per field and\nacquisition, every QA flag", C_OUT,
        lw=0, fc="none", ec="none", foot="optical_observations/\nradar_observations/")
    lane_box("labels", xD, wD, "Labels", "drought, condition,\ntracks, landfalls", C_OUT, lw=0.8,
             foot="labels/")

    for k, col in [("fields", C_FIELDS), ("static", C_STATIC), ("optical", C_OPT), ("radar", C_RAD),
                   ("weather", C_WX), ("labels", C_LAB)]:
        m = mid(k)
        arrow(ax, [(xA + wA, m), (xB, m)], col)
        if k in ("fields", "optical", "radar", "weather"):
            arrow(ax, [(xB + wB, m), (xC, m)], col)
        arrow(ax, [(xC + wC, m), (xD, m)], col)
    # per-acquisition records bypass the compositing (dashed, along the foot of the lane)
    for k, col, yt in [("optical", C_OPT, yo + 10.0), ("radar", C_RAD, yo + 6.5)]:
        yb = Y[k][0] + 0.7
        arrow(ax, [(xB + wB - 5, Y[k][0] + 1.4), (xB + wB - 5, yb), (xD - 2.2, yb), (xD - 2.2, yt), (xD, yt)],
              col, lw=0.55, ls=(0, (2.2, 1.2)))

    # checks and access, fed by a bus from the release files
    bus = xE - 2.6
    ytop, ybot = Y["fields"][0] + Y["fields"][1], Y["labels"][0]
    for yy in (mid("fields"), mid("optical"), mid("labels")):
        ax.plot([xD + wD, bus], [yy, yy], color=C_OUT, lw=0.7, zorder=2)
    ax.plot([bus, bus], [mid("labels"), mid("fields")], color=C_OUT, lw=0.7, zorder=2, solid_capstyle="butt")
    gapE = 2.4
    hE = (ytop - ybot - 2 * gapE) / 3
    eboxes = [
        ("Technical validation", "agreement with FLUCCS and\nWorldCover; observation\ndensity; rain, "
                                 "Hurricane Ian,\nthe 2018 freeze, NASS\npasture condition", "validation/"),
        ("Benchmark", "1  NDVI 15–60 days ahead\n2  exposure to an event\n3  county drought class\n"
                      "    four weeks ahead", "benchmark/"),
        ("Release v1.3.1 on Zenodo", "DOI 10.5281/zenodo.24702238\nSTAC catalogue, checksums,\n"
                                   "datasheet; read with\nfpcubeR (R) and\nfpcube.read (Python)", None),
    ]
    for i, (t, b, foot) in enumerate(eboxes):
        y0 = ytop - (i + 1) * hE - i * gapE
        last = i == 2
        box(ax, xE, y0, wE, hE, t, b, C_OUT, fc=tint(BLUE, 0.10) if last else tint(C_OUT, 0.04), lw=0.8, fs=5.5,
            tfs=6.3,
            tcol="#0d366b" if last else INK, round_=1.4, foot=foot, ec="#0d366b" if last else C_OUT)
        arrow(ax, [(bus, y0 + hE / 2), (xE, y0 + hE / 2)], C_OUT)
    save(fig, "workflow")


# --------------------------------------------------------------------------------------------------------------------
WIN = (1352865.0, 750735.0, 1357875.0, 755745.0)     # 5 x 5 km window in Sumter County (EPSG:5070) with tiers A, B, C and both removals


def _window(path, bounds):
    import rasterio
    from rasterio.windows import from_bounds
    with rasterio.open(path) as r:
        return r.read(1, window=from_bounds(*bounds, r.transform))


def _parcels(bounds):
    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import box as sbox
    b = sbox(*bounds)
    out = []
    for n in ("fl_grazing_parcels_2025", "fl_parcels_near_pasture_2025", "fl_parcels_near_recovery_2025"):
        g = gpd.read_parquet(config.RAW / "parcels" / f"{n}.parquet", columns=["geometry", "DOR_UC"])
        out.append(g[g.intersects(b)])
    g = pd.concat(out, ignore_index=True)
    g = gpd.GeoDataFrame(g, geometry="geometry", crs=out[0].crs)
    g = g[~g.geometry.normalize().to_wkb().duplicated()]
    g["grazing"] = g.DOR_UC.astype(str).str.zfill(3).isin(config.DOR_GRAZING)
    return g.clip(b)


def ribbon_turn(ax, x0, yb, t, r, y_end, col, z=1):
    """A flow of thickness t leaving the bottom of a band at x0 (band bottom yb) and turning down to y_end."""
    th = np.linspace(np.pi / 2, 0, 24)
    cx, cy = x0, yb - r
    inner = np.c_[cx + r * np.cos(th), cy + r * np.sin(th)]              # bottom edge, small radius
    outer = np.c_[cx + (r + t) * np.cos(th), cy + (r + t) * np.sin(th)]  # top edge, large radius
    tip = 1.2
    pts = np.r_[outer, [[x0 + r + t, y_end + tip]], [[x0 + r + t / 2, y_end]], [[x0 + r, y_end + tip]], inner[::-1]]
    ax.add_patch(plt.Polygon(pts, closed=True, fc=col, ec="none", zorder=z))
    return x0 + r + t / 2


def ribbon_s(ax, x0, ya0, ya1, x1, yb0, yb1, col, z=1, n=40):
    """S-shaped flow from [ya0, ya1] at x0 to [yb0, yb1] at x1 (smoothstep)."""
    u = np.linspace(0, 1, n)
    sm = u * u * (3 - 2 * u)
    x = x0 + (x1 - x0) * u
    lo = ya0 + (yb0 - ya0) * sm
    hi = ya1 + (yb1 - ya1) * sm
    ax.add_patch(plt.Polygon(np.r_[np.c_[x, lo], np.c_[x[::-1], hi[::-1]]], closed=True, fc=col, ec="none", zorder=z))


def delineation(rel):
    """How fields are made: four maps of one 5 km window, then the area accounting as a flow diagram."""
    import matplotlib.colors as mcolors
    from matplotlib.patches import Patch
    from figures import LAND, head
    st = json.loads((config.vdir("fields", "v1.3") / "delineation_stats.json").read_text())
    f = _fields(rel)
    d = config.vdir("fields", "v1.3")
    freq = _window(d / "pasture_frequency.tif", WIN)
    pp = _window(d / "persistent_pasture.tif", WIN)
    lab = _window(d / "field_labels.tif", WIN)
    tier = np.zeros(int(f.field_id.str[3:].astype(int).max()) + 1, np.uint8)
    tier[f.field_id.str[3:].astype(int).to_numpy()] = f.tier.map({"A": 1, "B": 2, "C": 3}).to_numpy()
    T = tier[lab]
    par = _parcels(WIN)
    from shapely.geometry import box as sbox
    fw = f[f.intersects(sbox(*WIN))].clip(sbox(*WIN))
    ext = (WIN[0], WIN[2], WIN[1], WIN[3])

    H = 128.0
    fig = plt.figure(figsize=(W, H * MM))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, 180); bg.set_ylim(0, H); bg.axis("off")
    size, gap, x_0, y_0 = 39.0, 6.0, 2.5, 72.0
    axs = []
    for i in range(4):
        x = x_0 + i * (size + gap)
        ax = fig.add_axes([x / 180, y_0 / H, size / 180, size / H])
        ax.set_xlim(WIN[0], WIN[2]); ax.set_ylim(WIN[1], WIN[3]); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#c9c7bf"); sp.set_linewidth(0.5)
        axs.append(ax)
        if i:
            arrow(bg, [(x - gap + 1.2, y_0 + size / 2), (x - 1.2, y_0 + size / 2)], INK2, lw=0.8, ms=6)
    bg.text(0.5, H - 2.5, "a", fontsize=8.5, fontweight="bold", color=INK, va="top", ha="left")
    bg.text(4.0, H - 2.5, "From satellite land cover to fields", fontsize=7.2, fontweight="bold", color=INK,
            va="top", ha="left")
    bg.text(4.0, H - 6.3, "one 5 × 5 km window in Sumter County; 30 m pixels", fontsize=6, color=INK2,
            va="top", ha="left")
    titles = [("1  CDL pasture, 2016–2025", "years labelled pasture or hay"),
              ("2  Persistent pasture", "≥ 6 of 10 years, woody screen"),
              ("3  Split by tax parcel", "parcels coded as grazing land shaded"),
              ("4  Fields", "connected parts ≥ 2 ha, by tier")]
    for ax, (t, sub) in zip(axs, titles):
        ax.text(0, 1.115, t, transform=ax.transAxes, fontsize=6.3, fontweight="bold", color=INK, va="bottom")
        ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=5.6, color=INK2, va="bottom")

    # 1: pasture frequency
    greens = mcolors.ListedColormap(plt.get_cmap("YlGn")(np.linspace(0.12, 0.95, 10)))
    fr = np.ma.masked_equal(freq, 0)
    axs[0].imshow(np.zeros_like(freq), extent=ext, cmap=mcolors.ListedColormap([LAND]), interpolation="nearest")
    im = axs[0].imshow(fr, extent=ext, cmap=greens, vmin=0.5, vmax=10.5, interpolation="nearest")
    cax = fig.add_axes([x_0 / 180, (y_0 - 5.2) / H, size / 180, 1.6 / H])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[1, 6, 10])
    cb.outline.set_visible(False); cax.tick_params(length=0, labelsize=5.4, pad=1.2)
    cax.axvline(5.5, color=INK, lw=0.8)
    cax.text(10.5, -2.6, "≥ 6: persistent", transform=cax.get_xaxis_transform(), fontsize=5.3, color=INK,
             va="top", ha="right")

    # 2: persistent pasture and woody screen
    c_keep, c_wood = "#8fbf6a", "#7d6b4a"
    rgb = np.zeros(pp.shape + (3,)); rgb[:] = mcolors.to_rgb(LAND)
    rgb[pp == 1] = mcolors.to_rgb(c_keep); rgb[pp == 2] = mcolors.to_rgb(c_wood)
    axs[1].imshow(rgb, extent=ext, interpolation="nearest")
    # 3: parcels over persistent pasture
    rgb3 = np.zeros(pp.shape + (3,)); rgb3[:] = mcolors.to_rgb(LAND)
    rgb3[pp == 1] = mcolors.to_rgb(c_keep)
    axs[2].imshow(rgb3, extent=ext, interpolation="nearest")
    par[par.grazing].plot(ax=axs[2], fc=tint(BLUE, 0.16), ec="none", zorder=1)
    axs[2].images[0].set_zorder(0)
    axs[2].imshow(np.ma.masked_where(pp != 1, rgb3[..., 0]), extent=ext, interpolation="nearest",
                  cmap=mcolors.ListedColormap([c_keep]), zorder=2)
    par.boundary.plot(ax=axs[2], color=INK, lw=0.35, zorder=3)
    # 4: fields by tier; persistent pasture left out shown pale
    rgb4 = np.zeros(pp.shape + (3,)); rgb4[:] = mcolors.to_rgb(LAND)
    rgb4[(pp == 1) & (lab == 0)] = mcolors.to_rgb("#d9d6c8")
    for k, c in ((1, BLUE), (2, ORANGE), (3, AQUA)):
        rgb4[T == k] = mcolors.to_rgb(c)
    axs[3].imshow(rgb4, extent=ext, interpolation="nearest")
    fw.boundary.plot(ax=axs[3], color="white", lw=0.3)
    for ax in axs:
        ax.set_xlim(WIN[0], WIN[2]); ax.set_ylim(WIN[1], WIN[3])
        ax.set_xlabel(""); ax.set_ylabel("")
    # scale bar on map 4
    from figures import scalebar
    scalebar(axs[3], WIN[0] + 250, WIN[1] + 250, 1, h=70)
    for t in axs[3].texts[-2:]:
        t.set_path_effects([plt.matplotlib.patheffects.withStroke(linewidth=1.6, foreground="white")])

    legs = [
        (1, [Patch(fc=c_keep, label="pasture ≥ 6 years"), Patch(fc=c_wood, label="removed: woody in 2012–16")]),
        (2, [Patch(fc=tint(BLUE, 0.16), ec=INK, lw=0.35, label="grazing-land parcel"),
             Patch(fc="none", ec=INK, lw=0.35, label="other parcel")]),
        (3, [Patch(fc=BLUE, label="tier A"), Patch(fc=ORANGE, label="tier B"), Patch(fc=AQUA, label="tier C"),
             Patch(fc="#d9d6c8", label="left out")]),
    ]
    for i, hs in legs:
        x = x_0 + i * (size + gap)
        lg = fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(x / 180, (y_0 - 0.8) / H), ncol=2 if i == 3 else 1,
                        fontsize=5.3, handlelength=1.0, handleheight=0.8, columnspacing=0.8, handletextpad=0.4,
                        borderaxespad=0, labelspacing=0.3)

    # b: area flow (thousand hectares)
    sel = st["selection"]; rec = st["recovery"]
    P = st["persistent_pasture_ha"] / 1e3
    Lw = st["removed_by_woody_screen_ha"] / 1e3
    Lp = (st["kept_pasture_ha"] - st["kept_in_grazing_parcels_ha"]) / 1e3
    Ls = (st["kept_in_grazing_parcels_ha"] - st["in_fields_ha"]) / 1e3
    D = st["in_fields_ha"] / 1e3
    Lc = sel["removed_landuse_change_ha"] / 1e3
    Lb = sel["removed_tier_b_persistence_ha"] / 1e3
    AB = st["selected_ha"] / 1e3
    A, B = st["area_ha_tier_A"] / 1e3, st["area_ha_tier_B"] / 1e3
    Cm = rec["mask_ha"] / 1e3
    Cp = (rec["mask_ha"] - rec["mask_in_parcels_ha"]) / 1e3
    C = rec["area_ha"] / 1e3
    Cs = Cm - Cp - C
    nA = st["n_fields_tier_A"]; nC = st["n_fields_tier_C"]; nB = st["n_fields"] - nA - nC

    bg.text(0.5, 57.5, "b", fontsize=8.5, fontweight="bold", color=INK, va="top", ha="left")
    bg.text(4.0, 57.5, "Area accounting, from persistent pasture to fields", fontsize=7.2, fontweight="bold",
            color=INK, va="top", ha="left")
    bg.text(4.0, 53.7, "thousand hectares (kha); band width proportional to area", fontsize=6, color=INK2,
            va="top", ha="left")
    s = 0.0155
    yt = 41.0
    c_main, c_loss = tint(C_FIELDS, 0.42), "#dddbd3"
    xS0, xS1, xS2, xC0, xS3 = 6.0, 57.0, 93.0, 113.0, 150.0
    y_end, r = 12.5, 2.2
    lab_kw = dict(fontsize=5.4, color=INK2, ha="center", va="top", linespacing=1.15)

    def loss(x0, yb, val, text):
        t = val * s
        xc = ribbon_turn(bg, x0, yb, t, r, y_end, c_loss)
        bg.text(xc, y_end - 1.0, f"−{val:,.0f}".replace(",", " "), fontsize=5.6, fontweight="bold", color=INK,
                ha="center", va="top")
        bg.text(xc, y_end - 3.6, text, **lab_kw)
        return yb + t

    yb = yt - P * s
    segs = []
    x_prev = xS0
    for x0, val, text in [(13.0, Lw, "woody\nscreen"), (27.0, Lp, "outside\nparcels"), (41.0, Ls, "parts\n< 2 ha")]:
        segs.append((x_prev, x0, yb)); yb = loss(x0, yb, val, text); x_prev = x0
    segs.append((x_prev, xS1, yb))
    for x0, val, text in [(64.0, Lc, "land-use\nchange"), (76.0, Lb, "tier B, pasture\n< 9.5 of 10 yr")]:
        segs.append((x_prev if x_prev > xS1 else xS1, x0, yb)); yb = loss(x0, yb, val, text); x_prev = x0
    segs.append((x_prev, xS2, yb))
    for xa, xb_, ybot in segs:
        bg.add_patch(Rectangle((xa, ybot), xb_ - xa, yt - ybot, fc=c_main, ec="none", zorder=1))
    # tiers A and B from S2 to S3
    yA = yt - A * s
    bg.add_patch(Rectangle((xS2, yA), xS3 - xS2, yt - yA, fc=BLUE, ec="none", zorder=1, alpha=0.9))
    bg.add_patch(Rectangle((xS2, yt - AB * s), xS3 - xS2, B * s, fc=ORANGE, ec="none", zorder=1, alpha=0.9))
    # tier C stream
    yc1 = 21.5
    yc0 = yc1 - Cm * s
    c_cs = tint(AQUA, 0.45)
    bg.add_patch(Rectangle((xC0, yc0), 119.0 - xC0, Cm * s, fc=c_cs, ec="none", zorder=1))
    ybc = loss(119.0, yc0, Cp, "outside\nparcels")
    bg.add_patch(Rectangle((119.0, ybc), 128.0 - 119.0, yc1 - ybc, fc=c_cs, ec="none", zorder=1))
    ybc = loss(128.0, ybc, Cs, "parts\n< 2 ha")
    bg.add_patch(Rectangle((128.0, ybc), 134.0 - 128.0, yc1 - ybc, fc=AQUA, ec="none", zorder=1, alpha=0.9))
    yAB = yt - AB * s
    ribbon_s(bg, 134.0, ybc, yc1, xS3, yAB - C * s, yAB, AQUA, z=1)
    bg.add_patch(Rectangle((xC0 - 0.6, yc0), 0.6, Cm * s, fc=INK, ec="none", zorder=3))
    bg.text(xC0 - 1.8, (yc0 + yc1) / 2 + 0.3, f"{Cm:,.0f}".replace(",", " "), fontsize=6.2, fontweight="bold",
            color="#0c6b48", ha="right", va="bottom")
    bg.text(xC0 - 1.8, (yc0 + yc1) / 2 - 0.2, "official pasture that the CDL\nmaps woody or wet, open in\nWorldCover",
            fontsize=5.4, color=INK2, ha="right", va="top", linespacing=1.15)
    # node bars and labels
    for x, top_, bot, val, text in [(xS0, yt, yt - P * s, P, "persistent pasture\nCDL ≥ 6 of 10 years"),
                                     (xS1, yt, yt - D * s, D, "in connected parts\n≥ 2 ha inside parcels"),
                                     (xS2, yt, yt - AB * s, AB, f"tiers A and B\n{num(nA + nB)} fields")]:
        bg.add_patch(Rectangle((x - 0.3, bot), 0.6, top_ - bot, fc=INK, ec="none", zorder=3))
        bg.text(x - 0.3, top_ + 6.2, f"{val:,.0f} kha".replace(",", " "), fontsize=6.6, fontweight="bold", color=INK,
                ha="left", va="bottom")
        bg.text(x - 0.3, top_ + 0.9, text, fontsize=5.4, color=INK2, ha="left", va="bottom", linespacing=1.15)
    bg.add_patch(Rectangle((xS3, yt - (AB + C) * s), 0.6, (AB + C) * s, fc=INK, ec="none", zorder=3))
    bg.text(xS3, yt + 6.2, f"{AB + C:,.0f} kha".replace(",", " "), fontsize=6.6, fontweight="bold", color=INK, ha="left",
            va="bottom")
    bg.text(xS3, yt + 0.9, f"fields, v1.3\n{num(len(f))} fields", fontsize=5.4, color=INK2, ha="left", va="bottom",
            linespacing=1.15)
    for (y0_, y1_), name, val, n, col in [((yt - A * s, yt), "A", A, nA, BLUE),
                                          ((yt - AB * s, yt - A * s), "B", B, nB, ORANGE),
                                          ((yt - (AB + C) * s, yt - AB * s), "C", C, nC, AQUA)]:
        ym = (y0_ + y1_) / 2
        yl = {"A": ym, "B": ym + 0.6, "C": ym - 2.2}[name]
        bg.plot([xS3 + 0.9, xS3 + 2.6], [ym, yl], color=col, lw=0.6)
        bg.text(xS3 + 3.0, yl, f"tier {name}  {val:,.0f} kha, {num(n)} fields".replace(",", " ", 1)
                if False else f"tier {name}  {val:.0f} kha · {num(n)}", fontsize=5.6, color=INK, ha="left",
                va="center", fontweight="bold" if name == "A" else "normal")
    save(fig, "delineation")


# --------------------------------------------------------------------------------------------------------------------
def _head(bg, x, y, letter, title, sub=None):
    bg.text(x - 3.5, y, letter, fontsize=8.5, fontweight="bold", color=INK, va="top", ha="left")
    bg.text(x, y, title, fontsize=7.2, fontweight="bold", color=INK, va="top", ha="left")
    if sub:
        bg.text(x, y - 3.7, sub, fontsize=6, color=INK2, va="top", ha="left")


def _card(bg, x, ytop, w, rows, col):
    """Task card: label/value rows, top-aligned at ytop; returns its bottom."""
    lh = 5.3 * PT * 1.22
    h = 2.4 + sum((v.count("\n") + 1) * lh + 1.15 for _, v in rows) + 0.4
    bg.add_patch(FancyBboxPatch((x, ytop - h), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=tint(col, 0.06),
                                ec=tint(col, 0.5), lw=0.6, zorder=1))
    yy = ytop - 1.9
    for lab_, val in rows:
        bg.text(x + 1.8, yy, lab_.upper(), fontsize=4.7, color=MUTED, fontweight="bold", va="top", ha="left")
        bg.text(x + 13.2, yy, val, fontsize=5.3, color=INK, va="top", ha="left", linespacing=1.22)
        yy -= (val.count("\n") + 1) * lh + 1.15
    return ytop - h


def benchmark_design(rel):
    """The three benchmark tasks drawn on real examples, and the splits they share."""
    import pandas as pd
    import xarray as xr
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.lines import Line2D
    from figures import BLUE_D, BLUE_L, REF_L, USDM_C, counties
    from fpcube.benchmark import tasks
    cube = xr.open_zarr(rel / "cube.zarr")
    times = pd.DatetimeIndex(cube.time.values)
    fid = {v: i for i, v in enumerate(cube.field.values)}
    f = _fields(rel)

    H = 150.0
    fig, bg = canvas(H)
    XL, XR = 11.0, 118.0              # schematic column
    xc, wc = 123.0, 57.0              # task cards
    SHADE = "#efeee8"

    def period(day0):
        return int(np.searchsorted(times, pd.Timestamp(day0), side="right")) - 1

    # ---- Task 1 -------------------------------------------------------------------------------------------------
    _head(bg, 3.5, H - 1.0, "a", "Task 1 · how green will the field be?",
          "field FPC067081 (Hardee County), issue date 27 Feb 2025")
    i1 = fid["FPC067081"]
    t0 = period("2025-02-27")
    nd = cube.ndvi.isel(field=i1, time=slice(t0 - 12, t0 + 12)).values
    no = cube.n_optical_obs.isel(field=i1, time=slice(t0 - 12, t0 + 12)).values
    nr = cube.n_radar_obs.isel(field=i1, time=slice(t0 - 12, t0)).values
    d0, d1 = -62.0, 64.0
    X = lambda d: XL + (d - d0) / (d1 - d0) * (XR - XL)
    ylo, yhi = 117.5, 132.0
    v = nd[np.isfinite(nd)]
    lo_, hi_ = np.nanmin(v) - 0.02, np.nanmax(v) + 0.02
    Yv = lambda val: ylo + (val - lo_) / (hi_ - lo_) * (yhi - ylo)
    bg.add_patch(Rectangle((X(-60), 106.6), X(0) - X(-60), 28.6, fc=SHADE, ec="none", zorder=0))
    bg.text(X(-60), 136.3, "inputs: 12 periods (60 days), observed values only", fontsize=6.0, color=INK2,
            va="bottom", ha="left")
    for j, (val, n) in enumerate(zip(nd, no)):
        dc = (j - 12) * 5 + 2.5
        if not np.isfinite(val):
            continue
        if j < 12:
            if n > 0:
                bg.plot(X(dc), Yv(val), "o", ms=2.8, color=C_OPT, mec="white", mew=0.4, zorder=4)
            else:
                bg.plot(X(dc), Yv(val), "x", ms=2.3, color=MUTED, mew=0.6, zorder=4)
        elif n > 0:
            bg.plot(X(dc), Yv(val), "o", ms=2.0, color="#d2d0c8", zorder=3)
    for h in (3, 6, 9, 12):
        j = 12 + h - 1
        dc = 5 * (h - 1) + 2.5
        bg.plot([X(dc)] * 2, [106.0, Yv(nd[j]) - 0.9], color=ORANGE, lw=0.5, ls=(0, (1.5, 1)), zorder=2)
        bg.plot(X(dc), Yv(nd[j]), "D", ms=3.1, color=ORANGE, mec="white", mew=0.5, zorder=5)
        bg.text(X(dc), 105.4, f"+{5 * h} d", fontsize=5.9, color=ORANGE, ha="center", va="top", fontweight="bold")
    bg.text(X(3), 136.3, "targets: observed NDVI 15–60 days ahead", fontsize=6.0, color=ORANGE, va="bottom",
            ha="left")
    bg.plot([X(0)] * 2, [104.5, 135.8], color=INK, lw=0.8, zorder=5)
    bg.text(X(0) - 0.6, 104.6, "issue date", fontsize=5.8, color=INK, va="bottom", ha="right")
    bg.text(XL - 1.0, (ylo + yhi) / 2, "NDVI", fontsize=6.1, color=C_OPT, ha="right", va="center", fontweight="bold")
    strips = [("optical", no[:12] > 0, C_OPT), ("radar", nr > 0, C_RAD), ("weather", np.ones(12, bool), C_WX)]
    for r_, (name, ok, col) in enumerate(strips):
        yy = 113.6 - r_ * 2.7
        bg.text(XL - 1.0, yy + 0.9, name, fontsize=5.6, color=col, ha="right", va="center")
        for j in range(12):
            bg.add_patch(Rectangle((X((j - 12) * 5) + 0.18, yy), X(5) - X(0) - 0.36, 1.8, fc=col if ok[j] else "white",
                                   ec=col, lw=0.35, zorder=3))
    bg.text(X(-60), 106.0, "+ soil and terrain attributes", fontsize=5.8, color=INK2, va="top", ha="left")
    # direct labels on the first marker of each kind
    obs_j = [j for j in range(12) if no[j] > 0 and np.isfinite(nd[j])]
    gap_j = [j for j in range(12) if no[j] == 0 and np.isfinite(nd[j])]
    lat_j = [j for j in range(12, 24) if no[j] > 0 and np.isfinite(nd[j]) and j - 11 not in (3, 6, 9, 12)]
    kw = dict(fontsize=5.6, ha="center", linespacing=1.05)
    if gap_j:
        j = gap_j[len(gap_j) // 2]
        bg.text(X((j - 12) * 5 + 2.5), Yv(nd[j]) - 1.6, "gap-filled:\nremoved", color=MUTED, va="top", **kw)
    if obs_j:
        j = obs_j[0]
        bg.text(X((j - 12) * 5 + 2.5) + 2.6, Yv(nd[j]) - 2.6, "observed", color=C_OPT, va="top", **kw)
    if lat_j:
        j = lat_j[-1]
        bg.text(X((j - 12) * 5 + 2.5) + 2, Yv(nd[j]), "not used", color=MUTED, va="center", fontsize=6.2, ha="left")
    _card(bg, xc, H - 9.0, wc, [
        ("inputs", "NDVI, NDMI, EVI, VV, VH, rain,\ntemperature, VPD; observation counts;\nsoil and terrain"),
        ("target", "observed NDVI composite\n15, 30, 45 and 60 days ahead"),
        ("samples", "every 30 days; ≥ 2 observed NDVI\ncomposites in the window"),
        ("baselines", "persistence, field climatology,\nLightGBM, transformer"),
        ("metric", "RMSE; MSE skill against climatology")], C_OPT)

    # ---- Task 2 -------------------------------------------------------------------------------------------------
    _head(bg, 3.5, 101.8, "b", "Task 2 · which fields did an event reach?",
          "Hurricane Ian, landfall 28 Sep 2022: two fields, 30 days either side")
    te = period("2022-09-28")
    off = (pd.Timestamp("2022-09-28") - times[te]).days
    d0, d1 = -36.0, 36.0
    X2 = lambda d: XL + (d - d0) / (d1 - d0) * (XR - XL)
    yA2, yB2, hr = 79.5, 67.0, 8.0
    rows = [("FPC067081", "Hardee County: exposed", ORANGE, yA2), ("FPC004444", "Escambia County: not exposed",
                                                                    REF_D, yB2)]
    for sgn in (-1, 1):
        w0 = -30 - off if sgn < 0 else 5 - off             # six periods before and after the event period
        bg.add_patch(Rectangle((X2(w0), 64.0), X2(30) - X2(0), 27.5, fc=SHADE, ec="none", zorder=0))
    bg.text(X2(-15 - off), 92.0, "six periods before", fontsize=6.0, color=INK2, ha="center", va="bottom")
    bg.text(X2(20 - off), 92.0, "six periods after", fontsize=6.0, color=INK2, ha="center", va="bottom")
    bg.text(X2(2.5 - off), 92.0, "event period", fontsize=5.6, color=MUTED, ha="center", va="bottom")
    allv = []
    data = []
    for fid_, name, col, yb in rows:
        i = fid[fid_]
        sl = slice(te - 6, te + 7)
        v_ = cube.ndvi.isel(field=i, time=sl).values
        n_ = cube.n_optical_obs.isel(field=i, time=sl).values
        rain = float(cube.ppt_sum.isel(field=i, time=te).values)
        data.append((v_, n_, rain))
        allv += list(v_[(n_ > 0) & np.isfinite(v_)])
    lo2, hi2 = min(allv) - 0.03, max(allv) + 0.03
    for (fid_, name, col, yb), (v_, n_, rain) in zip(rows, data):
        Yr = lambda val: yb + (val - lo2) / (hi2 - lo2) * hr
        for j, (val, nn) in enumerate(zip(v_, n_)):
            dc = (j - 6) * 5 + 2.5 - off
            if nn > 0 and np.isfinite(val):
                bg.plot(X2(dc), Yr(val), "o", ms=2.8, color=col, mec="white", mew=0.4, zorder=4)
        bg.text(X2(-29.5 - off), yb + hr + 1.6, name, fontsize=6.0, color=col, ha="left", va="center", fontweight="bold")
        bg.text(X2(34.5 - off), yb + hr + 1.6, f"{rain:.0f} mm of rain in the landfall period", fontsize=5.7,
                color=INK2, ha="right", va="center")
        bg.plot([X2(-30 - off), X2(35 - off)], [yb - 0.6, yb - 0.6], color="#d4d2c9", lw=0.4, zorder=1)
        bg.text(XL - 1.0, yb + hr / 2, "NDVI", fontsize=5.8, color=col, ha="right", va="center")
    bg.plot([X2(0)] * 2, [62.5, 92.0], color=INK, lw=0.8, zorder=5)
    bg.text(X2(0) + 0.6, 62.6, "event date", fontsize=5.8, color=INK, va="bottom", ha="left")
    res2 = pd.read_csv(rel / "benchmark" / "task2_results.csv")          # events that were scored
    res2 = res2[(res2.experiment == "leave_one_event_out") & ~res2.event_id.str.startswith("pooled_")]
    kinds = res2.drop_duplicates("event_id").kind.value_counts()
    _card(bg, xc, 92.0, wc, [
        ("inputs", "observed NDVI, NDMI, MNDWI, EVI, VV, VH,\nsix periods before and after the event period"),
        ("label", "exposed or not, from rain, distance to\nthe track, frost or drought maps,\n"
                  "none of which is an input"),
        ("events", f"{kinds.get('hurricane', 0)} hurricanes, {kinds.get('extreme_rain', 0)} extreme rains,\n"
                   f"{kinds.get('freeze', 0)} freezes, {kinds.get('drought', 0)} drought onsets"),
        ("baselines", "ΔNDVI–ΔMNDWI rule, LightGBM,\ntransformer"),
        ("metric", "AUROC per event; events within 60 days\nof the test events removed from training")], ORANGE)

    # ---- Task 3 -------------------------------------------------------------------------------------------------
    smp = pd.read_parquet(rel / "benchmark" / "task3_samples.parquet")
    cs = smp[smp.county_fips == "12049"].set_index("valid_start")
    md = pd.Timestamp("2025-03-25")
    cls_names = ["no drought", "D0", "D1", "D2+"]
    key = lambda d: d.strftime("%Y-%m-%d")
    y_now = int(cs.loc[key(md), "y"])
    fut = md + pd.Timedelta(weeks=4)
    y_fut = int(cs.loc[key(fut), "y"])
    _head(bg, 3.5, 59.0, "c", "Task 3 · will the county’s drought get worse in four weeks?",
          f"Hardee County, US Drought Monitor map of 25 Mar 2025: {cls_names[y_now]}, unchanged for four weeks")
    d0, d1 = -66.0, 33.0
    X3 = lambda d: XL + (d - d0) / (d1 - d0) * (XR - XL)
    yb3 = 46.0
    bg.text(XL - 1.0, yb3 + 1.7, "county\nclass", fontsize=5.6, color=INK2, ha="right", va="center",
            linespacing=1.05)
    for k in range(-8, 1):
        wk = md + pd.Timedelta(weeks=k)
        if key(wk) not in cs.index:
            continue
        dd = (wk - md).days
        bg.add_patch(Rectangle((X3(dd - 6.6), yb3), X3(7) - X3(0) - 0.4, 3.4, fc=USDM_C[int(cs.loc[key(wk), "y"])],
                               ec="none", zorder=3))
        if k in (-8, -4, 0):
            bg.text(X3(dd - 3.3), yb3 + 3.9, f"{k:+d} wk" if k else "now", fontsize=5.5, color=INK2, ha="center",
                    va="bottom")
    bg.add_patch(Rectangle((X3(28 - 6.6), yb3), X3(7) - X3(0) - 0.4, 3.4, fc=USDM_C[y_fut], ec=INK, lw=0.6,
                           zorder=3))
    bg.text(X3(28 - 3.3), yb3 + 3.9, f"{cls_names[y_fut]}: worse", fontsize=6.0, color="#b00000", ha="center",
            va="bottom", fontweight="bold")
    bg.annotate("", (X3(20.5), yb3 + 1.7), xytext=(X3(1.5), yb3 + 1.7),
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.6, mutation_scale=6, ls=(0, (2, 1.2))))
    bg.text(X3(11), yb3 + 2.3, "4 weeks", fontsize=5.7, color=INK2, ha="center", va="bottom")
    tm = period(md)
    hf = f[f.county == "Hardee"].sort_values("field_id")
    idx = np.array([fid[x] for x in hf.field_id])
    nd3 = cube.ndvi.isel(field=idx).values.astype(float)
    ob3 = cube.n_optical_obs.isel(field=idx).values
    nd3[ob3 == 0] = np.nan
    poy = (np.arange(len(times)) % 73)                      # 5-day period of the year (73 per year)
    ref_years = times.year <= 2022
    win = list(range(tm - 5, tm + 1))
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            clim = np.stack([np.nanmean(nd3[:, ref_years & (poy == poy[k])], axis=1) for k in win], axis=1)
    an = nd3[:, win] - clim
    keep = np.isfinite(an).sum(1) >= 3
    rng = np.random.default_rng(3)
    show = np.sort(rng.choice(np.nonzero(keep)[0], 12, replace=False))
    cm = plt.get_cmap("BrBG")
    norm = TwoSlopeNorm(0, -0.15, 0.15)
    hh, ytop_bag = 1.3, yb3 - 2.6
    for r_, k in enumerate(show):
        for j in range(6):
            dd = (j - 6) * 5 + 0.0
            val = an[k, j]
            fin = np.isfinite(val)
            bg.add_patch(Rectangle((X3(dd), ytop_bag - (r_ + 1) * hh), X3(5) - X3(0) - 0.25, hh - 0.25,
                                   fc=cm(norm(val)) if fin else "white", ec="none" if fin else "#dcdad2", lw=0.25,
                                   zorder=3))
    ybag = ytop_bag - len(show) * hh
    bg.text(X3(-31.5), (ytop_bag + ybag) / 2, f"every field of the\ncounty ({num(len(hf))}),\n"
            f"{len(show)} shown", fontsize=5.8, color=INK2, ha="right", va="center", linespacing=1.15)
    cax = fig.add_axes([X3(-25) / 180, (ybag - 2.6) / H, (X3(0) - X3(-25)) / 180, 1.0 / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm, cm), cax=cax, orientation="horizontal", ticks=[-0.15, 0, 0.15])
    cb.outline.set_visible(False); cax.tick_params(length=0, labelsize=4.8, pad=0.8)
    bg.text(X3(-25) - 3.2, ybag - 2.1, "NDVI anomaly,\n6 periods", fontsize=5.6, color=INK2, ha="right",
            va="center", linespacing=1.05)
    bg.plot([X3(0) + 0.3] * 2, [ybag - 0.5, yb3 + 3.6], color=INK, lw=0.8, zorder=5)
    yP = (ytop_bag + ybag) / 2
    box(bg, X3(4.5), yP - 4.3, X3(19) - X3(4.5), 8.6, "attention", "pooling over\nthe fields", INK2, fs=5.0,
        tfs=5.4, tcol=INK, lw=0.5, pad=1.2)
    arrow(bg, [(X3(0) + 0.9, yP), (X3(4.5), yP)], INK2, lw=0.6)
    arrow(bg, [(X3(19), yP), (X3(24.7), yP), (X3(24.7), yb3 - 0.2)], INK2, lw=0.6)
    _card(bg, xc, 51.0, wc, [
        ("inputs", "current class, its change over 4 weeks,\nseason; every field of the county: NDVI\n"
                   "anomaly, NDMI, VV, rain (6 periods)"),
        ("target", "class 4 weeks later: better, same, worse"),
        ("baselines", "no change, momentum, NDVI rule,\ntransition climatology; LightGBM with\n"
                      "and without fields; attention MIL"),
        ("metric", "AUROC of worse and of better; macro F1")], "#b00000")

    # ---- splits -------------------------------------------------------------------------------------------------
    _head(bg, 3.5, 19.5, "d", "Splits")
    yy = 3.0
    cw, xs0 = 3.7, 3.5
    for k, yr in enumerate(range(2016, 2027)):
        col = REF_L if yr <= 2022 else (BLUE_L if yr <= 2024 else BLUE_D)
        bg.add_patch(Rectangle((xs0 + k * cw, yy + 3.0), cw - 0.3, 2.6, fc=col, ec="none", zorder=2))
    for a_, b_, t_, lab_ in [(2016, 2022, "train", "2016–2022"), (2023, 2024, "validation", "2023, 24"),
                             (2025, 2026, "test", "2025, 26")]:
        xa, xb = xs0 + (a_ - 2016) * cw, xs0 + (b_ - 2016 + 1) * cw - 0.3
        bg.text((xa + xb) / 2, yy + 6.3, t_, fontsize=5.9, color=INK, ha="center", va="bottom")
        bg.text((xa + xb) / 2, yy + 2.4, lab_, fontsize=5.0, color=INK2, ha="center", va="top")
    bg.text(xs0, yy - 1.6, "Tasks 1 and 3: issue date and target fall in the same split", fontsize=5.7,
            color=INK2, ha="left", va="top")
    co = counties()
    grp = tasks.county_groups(f)
    co["withheld"] = co.NAME.map(lambda n: grp.get(n, -1) == 0)
    axm = fig.add_axes([50.0 / 180, 0.0, 18.0 / 180, 16.0 / H])
    co.plot(ax=axm, fc=["#0d366b" if w_ else "#e4e2da" for w_ in co.withheld], ec="white", lw=0.15)
    axm.set_aspect("equal"); axm.axis("off")
    bg.text(69.5, 11.0, f"withheld counties ({int(co.withheld.sum())} of 67,\nabout one fifth of the fields),\n"
            "a second test set for Tasks 1 and 3", fontsize=5.7, color=INK2, ha="left", va="top", linespacing=1.15)
    xe = 112.0
    for r_, (k, name) in enumerate([("hurricane", "hurricane"), ("extreme_rain", "extreme rain"),
                                    ("freeze", "freeze"), ("drought", "drought onset")]):
        n = int(kinds.get(k, 0))
        ye = 12.0 - r_ * 2.6
        bg.text(xe + 12.0, ye, name, fontsize=5.6, color=INK2, ha="right", va="center")
        for j in range(n):
            fc = ORANGE if (k == "hurricane" and j == 4) else ("#0d366b" if k == "freeze" else "#c9c7bf")
            bg.plot(xe + 13.4 + j * 0.92, ye, "o", ms=1.35, color=fc, mew=0, zorder=3)
    bg.text(xe + 12.0, 15.4, "Task 2:", fontsize=5.9, color=INK, ha="right", va="bottom", fontweight="bold")
    bg.text(xe + 13.0, 15.4, "test on one event", fontsize=5.9, color=ORANGE, ha="left", va="bottom")
    bg.text(xe + 34.0, 15.4, "or on a whole event type", fontsize=5.9, color="#0d366b", ha="left", va="bottom")
    save(fig, "benchmark_design")


# --------------------------------------------------------------------------------------------------------------------
def _table(ax, x, ytop, w, name, meta, keys, rows, readers, col, fs=5.1):
    """A file drawn as a table card: coloured header with the path, key columns, other columns, readers.
    Returns (bottom, {key: y})."""
    lh = fs * PT * 1.32
    n = len(keys) + sum(r.count("\n") + 1 for r in rows)
    h = 5.4 + n * lh + 1.6 + (3.6 if readers else 0)
    y0 = ytop - h
    ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=col,
                                lw=0.7, zorder=3))
    ax.add_patch(FancyBboxPatch((x, ytop - 5.0), w, 5.0, boxstyle="round,pad=0,rounding_size=1.2", fc=col, ec=col,
                                lw=0.7, zorder=4))
    ax.add_patch(Rectangle((x, ytop - 5.0), w, 2.0, fc=col, ec="none", zorder=4))
    ax.text(x + 1.6, ytop - 2.5, name, fontsize=5.6, color="white", fontweight="bold", family=MONO, va="center",
            ha="left", zorder=5)
    ax.text(x + w - 1.6, ytop - 2.5, meta, fontsize=4.8, color="white", va="center", ha="right", zorder=5)
    yy = ytop - 5.0 - 1.1
    ky = {}
    for k, d in keys:
        ax.add_patch(FancyBboxPatch((x + 1.5, yy - lh * 0.78), 1.6, lh * 0.62, boxstyle="round,pad=0,rounding_size=0.3",
                                    fc=col, ec="none", zorder=5))
        ax.text(x + 4.0, yy, k, fontsize=fs, color=INK, fontweight="bold", family=MONO, va="top", ha="left", zorder=5)
        if d:
            ax.text(x + w - 1.6, yy, d, fontsize=fs - 0.4, color=MUTED, va="top", ha="right", zorder=5)
        ky[k] = yy - lh * 0.45
        yy -= lh
    for r in rows:
        ax.text(x + 4.0, yy, r, fontsize=fs - 0.2, color=INK2, va="top", ha="left", linespacing=1.32, zorder=5)
        yy -= (r.count("\n") + 1) * lh
    if readers:
        ax.plot([x + 1.5, x + w - 1.5], [y0 + 4.2, y0 + 4.2], color="#e2e0d8", lw=0.5, zorder=5)
        ax.text(x + 1.6, y0 + 2.0, readers, fontsize=fs - 0.3, color=col, family=MONO, va="center", ha="left",
                zorder=5)
    return y0, ky


def data_model(rel):
    """The release as linked tables: what each file holds, the keys that join them and the functions that read them."""
    import pandas as pd
    import pyarrow.parquet as pq
    from figures import BLUE_D
    f = _fields(rel)
    nrow = lambda p: pq.ParquetFile(p).metadata.num_rows
    n_lin = nrow(rel / "lineage.parquet")
    n_usdm = nrow(rel / "labels" / "usdm_county_weekly.parquet")
    n_comp = nrow(sorted((rel / "composites").glob("*.parquet"))[-2])
    n_t1 = nrow(rel / "benchmark" / "task1_samples.parquet")
    cube = _cube_dims(rel)
    H = 106.0
    fig, ax = canvas(H)
    C_CUBE, C_ID, C_GREY = BLUE_D, C_FIELDS, REF_D
    xl, xm, xr = 1.0, 64.0, 129.0
    wl, wm, wr = 51.0, 52.0, 50.0
    big = lambda n: f"{n / 1e6:.1f} M" if n >= 1e6 else num(n)

    # centre: fields
    fb, fk = _table(ax, xm, H - 1.0, wm, "fields.parquet", f"{num(len(f))} rows · GeoParquet",
                    [("field_id", "FPC000001…"), ("fid", "integer form"), ("county_fips", "")],
                    ["tier, county, dor_use_code, ag_exempt",
                     "geometry (EPSG:5070), area_ha, lon, lat,\nperimeter_m, compactness, n_parts",
                     "pasture_frac_2016 … _2025,\npasture_years_mean",
                     "soil: mukey, aws0_100_mm, soc0_100_gm2,\ndrainage_class, hydrologic_group,\n"
                     "flooding_frequency, water_table_min_cm",
                     "terrain: elev_mean_m, slope_mean_deg,\nhand_mean_m, twi_mean",
                     "wetland_frac, wetland_frac_500m",
                     "n_optical_periods, n_radar_periods",
                     "flag_few_interior, flag_no_optical,\nflag_no_observations"],
                    "fpc_fields()   read.fields()", C_ID)
    sb, sk = _table(ax, xm, fb - 6.0, wm, "labels/ (statewide)", "weekly · 6-hourly",
                    [("week_ending", "nass"), ("time", "tracks, landfalls")],
                    ["nass_fl_pasture_condition_weekly:\nvery_poor … excellent, condition_index",
                     "hurricane_tracks_florida, _landfalls:\nstorm_id, name, lat, lon, vmax_kt"],
                    'fpc_labels("nass")', C_LAB)
    # right: time series
    cb, ck = _table(ax, xr, H - 1.0, wr, "cube.zarr", f"field × time = {num(len(f))} × {cube['time']}",
                    [("field", "= field_id"), ("time", "period start")],
                    [f"{cube['vars']} variables: blue … swir2, ndvi,\nevi, ndmi, mndwi, nbr, ndvi_sd,\n"
                     "water_frac, vv_db, vh_db, vh_vv_db,\nppt_sum, tmin/tmean/tmax_mean,\nvpdmax_mean, "
                     "n_optical_obs,\nn_radar_obs, gap_filled"],
                    "xarray.open_zarr()", C_CUBE)
    pb, pk = _table(ax, xr, cb - 3.0, wr, "composites/YYYY.parquet", f"{big(n_comp)} rows a year",
                    [("field_id", ""), ("date", "period start")],
                    ["the same values as cube.zarr,\none row per field and period"],
                    "fpc_composites()   read.composites()", C_CUBE)
    ob, ok_ = _table(ax, xr, pb - 3.0, wr, "optical_observations/", "per HLS granule",
                     [("fid", ""), ("date", "acquisition")],
                     ["sensor, tile, item, n_clear_px,\nblue … swir2, ndvi … nbr,\n"
                      "qa_clear, qa_range, qa_haze,\nqa_geometry, qa_use"],
                     'fpc_observations("optical")', C_OPT)
    rb, rk = _table(ax, xr, ob - 3.0, wr, "radar_observations/", "per acquisition",
                    [("fid", ""), ("date", "acquisition")],
                    ["vv_db, vh_db, vh_vv_db, vv_lin, vh_lin,\nplatform, orbit_state, relative_orbit"],
                    'fpc_observations("radar")', C_RAD)
    # left: county labels, lineage, validation, benchmark
    lh_k = 5.1 * PT * 1.32           # key rows: align county_fips with the same key of fields.parquet
    ub, uk = _table(ax, xl, H - 1.0 - 2 * lh_k, wl, "labels/usdm_county_weekly", f"{num(n_usdm)} rows",
                    [("county_fips", ""), ("valid_start", "week")],
                    ["None, D0 … D4 (% of county area,\ncumulative), dominant_class, dsci"],
                    'fpc_labels("usdm")  fpc_add_drought()', C_LAB)
    lb, lk = _table(ax, xl, ub - 3.0, wl, "lineage.parquet", f"{num(n_lin)} rows",
                    [("fid", "this version"), ("parent_fid", "v1.0 field")],
                    ["status: unchanged, reshaped, new,\nremoved; n_pixels, obs_version"],
                    "fpc_lineage()   read.lineage()", C_GREY)
    vb, vk = _table(ax, xl, lb - 3.0, wl, "validation/", "CSV, JSON",
                    [("field_id", "per-field tables")],
                    ["fluccs_by_field, worldcover_by_field,\ncoverage_by_year, quality_by_stratum,\n"
                     "delineation_accounting, summary.json"],
                    "fpc_validation()", C_GREY)
    bb, bk = _table(ax, xl, vb - 3.0, wl, "benchmark/", "Parquet, CSV, JSON",
                    [("f", "row of fields.parquet"), ("t, h", "period, horizon")],
                    [f"task1_samples ({big(n_t1)}), task2_events,\ntask3_samples, results, predictions"],
                    "fpc_benchmark()", C_GREY)

    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]

    def link(p0, p1, col, at):
        """Orthogonal link between two key columns; the vertical leg runs at x = at."""
        (x0_, y0_), (x1_, y1_) = p0, p1
        pts = np.asarray([(x0_, y0_), (at, y0_), (at, y1_), (x1_, y1_)] if abs(y0_ - y1_) > 0.2 else
                         [(x0_, y0_), (x1_, y1_)])
        ax.plot(pts[:, 0], pts[:, 1], color=col, lw=0.65, zorder=2, solid_joinstyle="round", path_effects=halo)
        for (xx, yy) in (pts[0], pts[-1]):
            ax.plot(xx, yy, "o", ms=2.2, color=col, mec="white", mew=0.4, zorder=6)

    link((xm + wm, fk["field_id"]), (xr, ck["field"]), C_CUBE, 0)
    link((xm + wm, fk["field_id"]), (xr, pk["field_id"]), C_CUBE, xm + wm + 3.0)
    link((xm + wm, fk["fid"]), (xr, ok_["fid"]), C_OPT, xm + wm + 5.5)
    link((xm + wm, fk["fid"]), (xr, rk["fid"]), C_RAD, xm + wm + 7.5)
    link((xm + wm, sk["week_ending"]), (xr, pk["date"]), C_LAB, xm + wm + 10.0)
    link((xm, fk["county_fips"]), (xl + wl, uk["county_fips"]), C_LAB, xm - 4.0)
    for k_ in ("field_id", "fid"):
        ax.plot(xm, fk[k_], "o", ms=2.2, color=C_GREY, mec="white", mew=0.4, zorder=7)
    link((xm, fk["fid"]), (xl + wl, lk["fid"]), C_GREY, xm - 7.0)
    link((xm, fk["field_id"]), (xl + wl, vk["field_id"]), C_GREY, xm - 9.5)
    link((xm, fk["field_id"]), (xl + wl, bk["f"]), C_GREY, xm - 9.5)
    save(fig, "data_model")


# --------------------------------------------------------------------------------------------------------------------
def _fields(rel):
    import geopandas as gpd
    p = rel / "fields.parquet" if rel and (rel / "fields.parquet").exists() else config.FIELDS_DIR / "fields.parquet"
    return gpd.read_parquet(p)


def _cube_dims(rel):
    try:
        import xarray as xr
        c = xr.open_zarr(rel / "cube.zarr")
        return {"time": c.sizes["time"], "fields": c.sizes["field"],
                "vars": sum(1 for v in c.data_vars if set(c[v].dims) == {"field", "time"})}
    except Exception:
        return {"time": 791, "fields": None, "vars": 24}


README_FIGS = {"fig2_data_cube": "cube", "workflow": "workflow", "fig1_study_area": "fields_map",
               "delineation": "delineation", "data_model": "data_model", "fig3_field_series": "field_series",
               "benchmark_design": "benchmark_design", "fig6_benchmark": "benchmark_results"}


def readme(rel=None, width=1600):
    """Copies of the figures for the README, 1600 px wide, in assets/readme (tracked by git)."""
    from PIL import Image
    from figures import OUT
    dst = Path(__file__).resolve().parents[1] / "assets" / "readme"
    dst.mkdir(parents=True, exist_ok=True)
    for src, name in README_FIGS.items():
        im = Image.open(OUT / f"{src}.png").convert("RGB")
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        im = im.quantize(256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
        im.save(dst / f"{name}.png", optimize=True)
        print("wrote", dst / f"{name}.png", f"{(dst / f'{name}.png').stat().st_size / 1e3:.0f} kB")


FIGS = {"workflow": workflow, "delineation": delineation, "benchmark_design": benchmark_design,
        "data_model": data_model, "readme": readme}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("figs", nargs="*", default=[k for k in FIGS if k != "readme"])
    ap.add_argument("--release", default="v1.3")
    a = ap.parse_args()
    rel = config.DATA / "release" / a.release
    plt.rcParams["text.hinting"] = "none"        # hinting fails on some small Helvetica glyphs
    for name in a.figs:
        FIGS[name](rel)
