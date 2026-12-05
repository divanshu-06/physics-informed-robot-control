"""Shared figure style: one colour per model everywhere, quiet axes."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .sim import ROOT  # noqa: E402

FIG_DIR = ROOT / "figures"

# colour follows the model, in every figure (line style / marker repeat the identity)
STYLE = {
    "MuJoCo":             dict(color="#0b0b0b", ls="-",  marker="",  lw=2.0),
    "DeLaN":              dict(color="#2a78d6", ls="-",  marker="o", lw=2.0),
    "Black-box MLP":      dict(color="#eb6834", ls="-",  marker="s", lw=2.0),
    "Black-box MLP (10k)": dict(color="#b8862b", ls="-.", marker="v", lw=2.0),
    "Analytical (full)":  dict(color="#1baf7a", ls="--", marker="^", lw=2.0),
    "Analytical (URDF)":  dict(color="#8a8985", ls=":",  marker="D", lw=2.0),
    "PD only":            dict(color="#b9b8b2", ls="-.", marker="x", lw=2.0),
}
MODEL_ORDER = ["Analytical (URDF)", "Analytical (full)", "Black-box MLP", "Black-box MLP (10k)", "DeLaN"]
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"


def setup():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.axisbelow": True, "lines.linewidth": 2.0, "lines.markersize": 6,
        "legend.frameon": False, "legend.fontsize": 9, "figure.dpi": 110, "savefig.dpi": 200,
        "savefig.bbox": "tight", "axes.titlelocation": "left", "axes.titleweight": "bold",
    })


def line_kw(name, markers=False):
    s = STYLE[name]
    kw = dict(color=s["color"], ls=s["ls"], lw=s["lw"], label=name)
    if markers and s["marker"]:
        kw.update(marker=s["marker"], markeredgecolor=SURFACE, markeredgewidth=1.2, markersize=7)
    return kw


def save(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png")
    fig.savefig(FIG_DIR / f"{name}.pdf")
    plt.close(fig)
    print("saved figures/" + name + ".png")
