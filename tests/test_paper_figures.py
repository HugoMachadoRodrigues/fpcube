"""The figure scripts of the paper import without data and cover Figs. 1 to 20."""
import subprocess
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "scripts" / "paper"


def test_every_figure_has_a_function():
    code = "import draw; assert list(draw.FIGS) == list(range(1, 21)); assert all(map(callable, draw.FIGS.values()))"
    subprocess.run([sys.executable, "-c", code], cwd=PAPER, check=True)


def test_preparation_scripts_import():
    code = "import prepare, chips; assert len(chips.CHIPS) == 6"
    subprocess.run([sys.executable, "-c", code], cwd=PAPER, check=True)
