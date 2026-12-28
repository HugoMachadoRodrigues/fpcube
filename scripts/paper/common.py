"""Style and helpers shared by the figures of the paper: 6.5 in (165 mm) wide, drawn at print size with 7 pt text.

Palette, counties and map helpers come from scripts/figures.py. Aggregates are read from CACHE (written by prepare.py
and chips.py) and the figures are written to $FPCUBE_FIG_OUT (default: the folder used by scripts/figures.py).
"""
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figures as F
from figures import BLUE, INK, INK2, LAND, OUT, VIOLET, map_axes

from fpcube import config

warnings.simplefilter("ignore", RuntimeWarning)
W = 6.5
RELEASE = "v1.3"
REL = config.RELEASE / RELEASE
BENCH = REL / "benchmark"
REVISION = REL / "revision"          # tables written by scripts/revision
ALIGNED = REVISION / "aligned"
CACHE = config.INTERIM / "paper_figures"
mpl.rcParams.update(
    {
        "font.size": 7,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "savefig.bbox": None,
        "axes.titlesize": 7,
        "lines.linewidth": 1.4,
    }
)
GOLD = "#b8790a"
ICE = "#3f8fb5"
KIND = {
    "drought": ("Drought onset", GOLD),
    "extreme_rain": ("Extreme rain", BLUE),
    "freeze": ("Freeze", ICE),
    "hurricane": ("Hurricane", VIOLET),
}
REGC = {"Northwest": "#0d366b", "Northeast": "#2a78d6", "Central": "#1baf7a", "South": "#eb6834"}


def save(fig, name):
    """PNG and PDF at 6.5 in width; says so when something sticks out of the page width."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.set_dpi(330)
    fig.canvas.draw()
    bb = fig.get_tightbbox()
    w0, h0 = fig.get_size_inches()
    if bb.x0 < -0.02 or bb.x1 > w0 + 0.02:
        print("  WIDTH", name, round(bb.x0, 2), round(bb.x1, 2))
    box = mpl.transforms.Bbox([[min(0, bb.x0), bb.y0 - 0.03], [max(w0, bb.x1), bb.y1 + 0.03]])
    fig.savefig(OUT / f"{name}.png", dpi=330, bbox_inches=box)
    fig.savefig(OUT / f"{name}.pdf", dpi=330, bbox_inches=box)
    plt.close(fig)
    print("wrote", name, flush=True)


def head(ax, letter, title, sub=None, pad=4, x=0):
    """Panel letter, a title that states the finding, and an optional subtitle saying what is plotted."""
    kw = dict(xycoords="axes fraction", textcoords="offset points", va="bottom", annotation_clip=False, ha="left")
    n = sub.count("\n") + 1 if sub else 0
    y = pad + 8.6 * n + (1 if n else 0)
    ax.annotate(letter, (0, 1), xytext=(x, y), fontsize=8.5, fontweight="bold", color=INK, **kw)
    ax.annotate(title, (0, 1), xytext=(x + 10, y + 0.4), fontsize=7.8, fontweight="bold", color=INK, **kw)
    if sub:
        ax.annotate(sub, (0, 1), xytext=(x + 10, pad), fontsize=6.5, color=INK2, linespacing=1.15, **kw)


_g = {}


def geo():
    """Fields, counties, state outline and one point per field, read once."""
    if not _g:
        f = gpd.read_parquet(REL / "fields.parquet")
        co = F.counties().to_crs(f.crs)
        p = f.geometry.representative_point()
        _g.update(f=f, co=co, st=co.dissolve(), x=p.x.to_numpy(), y=p.y.to_numpy())
    return _g


def fmap(
    fig,
    ax,
    v,
    cmap,
    norm,
    label,
    s=0.7,
    ticks=None,
    extend="neither",
    order=None,
    ticklabels=None,
    bar=True,
    cb=(0.04, 0.1, 0.40, 0.035),
):
    """Statewide map with one dot per field, coloured by `v`, and its colour bar."""
    g = geo()
    ax.set_facecolor("white")
    g["st"].plot(ax=ax, color=LAND, edgecolor="#a9a7a0", linewidth=0.4)
    ok = np.isfinite(v)
    o = np.nonzero(ok)[0]
    o = o[np.argsort(order[o])] if order is not None else np.random.default_rng(0).permutation(o)
    ax.scatter(g["x"][o], g["y"][o], c=v[o], s=s, cmap=cmap, norm=norm, linewidths=0, rasterized=True)
    map_axes(ax, g["st"].total_bounds, 0.01)
    if bar:
        cax = ax.inset_axes(cb)
        q = fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), cax=cax, orientation="horizontal", extend=extend)
        q.outline.set_visible(False)
        q.ax.tick_params(length=0, pad=1.5, labelsize=6)
        if ticks is not None:
            q.set_ticks(ticks)
        if ticklabels:
            q.set_ticklabels(ticklabels)
        q.minorticks_off()
        cax.text(
            0, 1.5, label, transform=cax.transAxes, fontsize=6.3, color=INK, ha="left", va="bottom", linespacing=1.1
        )
