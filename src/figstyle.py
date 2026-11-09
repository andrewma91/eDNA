
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import r2_score, mean_absolute_error

INK, MUTED, GRID, EDGE = "#101826", "#3F4A5A", "#E3E8EF", "#8795A8"
BLUE, ORANGE, TEAL, PURPLE, GOLD, GREY = "#1F6FB2", "#D9642B", "#2A9D8F", "#8A6FBF", "#C9A227", "#9AA5B4"
CAT = [BLUE, ORANGE, TEAL, PURPLE, GOLD]
LW = 2.8

def apply():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": EDGE, "axes.linewidth": 2.0, "axes.labelcolor": INK, "axes.labelweight": "bold", "axes.labelsize": 12.5, "axes.titleweight": "bold", "axes.titlesize": 14, "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.2, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": 1.8, "ytick.major.width": 1.8, "xtick.major.size": 5, "ytick.major.size": 5, "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.frameon": True, "legend.framealpha": 0.95, "legend.edgecolor": GRID, "legend.fontsize": 10.5, "figure.facecolor": "white", "savefig.facecolor": "white", "lines.solid_capstyle": "round"})

def age_panel(ax, y, pred, groups=None, title=None, max_legend_groups=6, group_label="Group"):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    lims = [0, max(y.max(), pred.max())*1.06]
    ax.plot(lims, lims, "--", color=GREY, lw=2.6, zorder=2, label="Perfect prediction")
    ug = sorted(np.unique(groups)) if groups is not None else []
    if 0<len(ug)<=max_legend_groups:
        for i, g in enumerate(ug):
            m = np.asarray(groups)==g
            ax.scatter(y[m], pred[m], s=70, color=CAT[i%len(CAT)], alpha=0.8, edgecolor="white", linewidth=1.0, zorder=3, label=str(g))
    else:
        ax.scatter(y, pred, s=60, color=BLUE, alpha=0.38, edgecolor="white", linewidth=0.8, zorder=3, label="Individual samples")
    order = np.argsort(y); cl = np.zeros(len(y), int); c = 0; prev = None
    for i in order:
        if prev is not None and y[i]-prev>max(1.0, 0.04*y[i]):
            c += 1
        cl[i] = c; prev = y[i]
    ts = np.array([y[cl==k].mean() for k in range(c+1)])
    med = np.array([np.median(pred[cl==k]) for k in range(c+1)])
    ax.plot(ts, med, "-", color=INK, lw=LW, zorder=4)
    ax.scatter(ts, med, s=150, marker="D", color=INK, edgecolor="white", linewidth=1.6, zorder=5, label="Median prediction")
    ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect("equal", adjustable="box")
    r2, mae = r2_score(y, pred), mean_absolute_error(y, pred)
    ax.text(0.04, 0.96, f"R² = {r2:.2f}\nMAE = {mae:.1f} h", transform=ax.transAxes, va="top", fontsize=13, fontweight="bold", color=INK, bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=EDGE, lw=1.8), zorder=6)
    ax.set_xlabel("Observed time since release (h)")
    ax.set_ylabel("Predicted time since release (h)")
    if title:
        ax.set_title(title, loc="left", pad=10)
    return r2, mae

def legend_header(text):
    return Line2D([], [], color="none", label=text)
