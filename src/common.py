"""Paths, data loading and chart style shared by all modules."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "output"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#898781"
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#52514e", "xtick.color": "#52514e",
    "ytick.color": "#52514e", "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e1e0d9",
    "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.dpi": 160})


def read(name):
    df = pd.read_csv(DATA / f"{name}.csv", index_col="date", parse_dates=True).sort_index()
    df.columns = [int(c) if str(c).isdigit() else c for c in df.columns]
    return df


def svensson(p, n):
    """Bund zero yield (% p.a., annual compounding) at maturity n years."""
    a, b = n / p["T1"], n / p["T2"]
    f, g = (1 - np.exp(-a)) / a, (1 - np.exp(-b)) / b
    return p["B0"] + p["B1"] * f + p["B2"] * (f - np.exp(-a)) + p["B3"] * (g - np.exp(-b))


def overnight():
    """Euro overnight rate: EONIA less its fixed 8.5 bp spread, then EURSTR."""
    s = read("ecb_short_rates")
    return s["estr"].fillna(s["eonia"] - 0.085).dropna()
