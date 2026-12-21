"""Clean dark-mode matplotlib styling tuned for technical X posts."""

import matplotlib.pyplot as plt

PALETTE = {
    "bg": "#0d1117",
    "panel": "#161b22",
    "grid": "#30363d",
    "text": "#e6edf3",
    "muted": "#8b949e",
    "bf16": "#58a6ff",
    "fp8": "#3fb950",
    "int8": "#d29922",
    "int4": "#f85149",
    "nvfp4": "#bc8cff",
    "control": "#6e7681",
}


def apply_dark_style() -> None:
    """Apply crisp high-contrast dark theme for figures."""
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["panel"],
            "axes.edgecolor": PALETTE["grid"],
            "axes.labelcolor": PALETTE["text"],
            "axes.titlecolor": PALETTE["text"],
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.alpha": 0.45,
            "grid.linestyle": "--",
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "text.color": PALETTE["text"],
            "legend.facecolor": PALETTE["panel"],
            "legend.edgecolor": PALETTE["grid"],
            "savefig.facecolor": PALETTE["bg"],
            "savefig.dpi": 220,
            "font.family": "DejaVu Sans",
        }
    )
