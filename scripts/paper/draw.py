"""Draw the figures of the paper by number, all 20 by default.

FPCUBE_FIELDS=v1.3 python scripts/paper/prepare.py      # once: aggregates, checked against the validation
FPCUBE_FIELDS=v1.3 python scripts/paper/chips.py        # once: satellite images of Fig. 1
FPCUBE_FIELDS=v1.3 python scripts/paper/draw.py [1 2 13 ...]

Figs. 11, 15 and 17 to 20 also read the tables written by scripts/revision. Files go to $FPCUBE_FIG_OUT.
"""
import argparse

import common
import data_figures as data
import diagrams
import figures
import matplotlib as mpl
import result_figures as res
import workflow_figure

NO_HINTING = {"text.hinting": "none"}      # hinting fails on some small Helvetica glyphs


def benchmark():
    """Fig. 9: the diagram of scripts/diagrams.py, saved like the other figures of the paper."""
    keep, diagrams.save = diagrams.save, lambda fig, _: common.save(fig, "f09_benchmark")
    try:
        with mpl.rc_context({"figure.dpi": 330} | NO_HINTING):
            diagrams.benchmark_design(common.REL)
    finally:
        diagrams.save = keep


def shared(fn):
    """A figure drawn by scripts/figures.py or scripts/diagrams.py in the style of those scripts."""
    def draw():
        with mpl.rc_context(figures.STYLE | NO_HINTING):
            fn(common.REL)
    return draw


FIGS = {1: data.sees, 2: workflow_figure.workflow, 3: shared(diagrams.delineation), 4: shared(figures.fig1),
        5: data.setting, 6: shared(figures.fig2), 7: shared(figures.fig3), 8: shared(diagrams.data_model),
        9: benchmark, 10: data.landuse, 11: data.coverage, 12: data.season, 13: data.decade, 14: data.physical,
        15: res.ian, 16: res.freeze, 17: res.task1, 18: res.task2, 19: res.task3, 20: res.synth}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("figs", nargs="*", type=int, choices=list(FIGS), metavar="N", default=list(FIGS))
    for n in ap.parse_args().figs:
        FIGS[n]()
