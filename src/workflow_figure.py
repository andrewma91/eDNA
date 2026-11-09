
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG = os.environ.get("EDNA_FIG_DIR", os.path.join(os.path.dirname(__file__), "..", "figures"))
INK, MUTED, SURF, LINE = "#101826", "#3F4A5A", "#FFFFFF", "#8795A8"
A, B = "#1F6FB2", "#D9642B"
TINT = {A: "#E8F1FA", B: "#FBEDE5"}
DS = ["#1F6FB2", "#2A9D8F", "#8A6FBF", "#D9642B", "#C9A227"]

plt.rcParams["font.family"] = "DejaVu Sans"
fig, ax = plt.subplots(figsize=(13.15, 6.2))
ax.set_xlim(0, 131.5); ax.set_ylim(0, 62); ax.axis("off")

def card(x, y, w, h, fc=SURF, ec=LINE, lw=2.4, r=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))

def header(x, w, label, title):
    ax.text(x, 59.2, label, fontsize=9, color=MUTED, fontweight="bold", va="bottom")
    ax.text(x, 56.6, title, fontsize=13, color=INK, fontweight="bold", va="top")

def arrow(x1, y1, x2, y2, color=MUTED, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=22, lw=3.4, color=color, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))

XA, WA = 1, 26
XB, WB = 32, 34
XC, WC = 71, 31
XD, WD = 107, 23.5

header(XA, WA, "STEP 1", "Published datasets")
header(XB, WB, "STEP 2", "Harmonize")
header(XC, WC, "STEP 3", "Model")
header(XD, WD, "STEP 4", "Report")

names = [("Dolphin", "4 markers, 120 samples"), ("Carp", "3 temperatures"), ("Steelhead", "3 temperatures"), ("Jo Tanks", "temperature × biomass"), ("Streams", "particle size × length")]
ch, gap = 9.06, 1.5
for i, (n, s) in enumerate(names):
    y = 53.9-ch-i*(ch+gap)
    card(XA, y, WA, ch)
    ax.add_patch(plt.Rectangle((XA, y+0.9), 1.6, ch-1.8, fc=DS[i], ec="none"))
    ax.text(XA+2.6, y+ch*0.66, n, fontsize=11, fontweight="bold", color=INK, va="center")
    ax.text(XA+2.6, y+ch*0.30, s, fontsize=8.4, fontweight="bold", color=MUTED, va="center")

hy = 2.4+0.0
card(XB, 2.6, WB, 51.3)
steps = ["One schema: hours, length,\nparticle size, temperature,\nconcentration", "Average technical\nreplicates (Dolphin\n390 → 120 rows)", "Non-detects set to LOD/2,\nnever dropped", "Drop pre-release\nsamples (Jo, hours < 0)", "Flag missing covariates\nwith indicators"]
n = len(steps); top = 51.0; step_h = 9.6
for i, t in enumerate(steps):
    yy = top-i*step_h
    ax.add_patch(plt.Circle((XB+3.2, yy-1.6), 1.55, fc=INK, ec="none"))
    ax.text(XB+3.2, yy-1.6, str(i+1), color="white", fontsize=9, fontweight="bold", ha="center", va="center")
    ax.text(XB+6.2, yy-1.6, t, fontsize=9.4, fontweight="bold", color=INK, va="center", linespacing=1.35)

card(XC, 29.5, WC, 24.4, fc=TINT[A], ec=A, lw=3.0)
ax.text(XC+1.8, 51.2, "3a  Per-dataset model", fontsize=10.8, fontweight="bold", color=A, va="center")
ax.text(XC+1.8, 46.9, "Predict hours since release\nfrom log concentration\nRandom Forest, leave-one-\nreplicate-out CV\nRaw vs normalized vs both", fontsize=9.8, color=INK, va="top", linespacing=1.4)
card(XC, 2.6, WC, 24.4, fc=TINT[B], ec=B, lw=3.0)
ax.text(XC+1.8, 24.3, "3b  Pooled model", fontsize=10.8, fontweight="bold", color=B, va="center")
ax.text(XC+1.8, 20.0, "Predict ln(C_t / C_first)\nacross all four datasets\n99 groups, 1,417 rows\nLeave-one-experiment-out\nvs time-only baseline", fontsize=9.8, color=INK, va="top", linespacing=1.4)

card(XD, 29.5, WD, 24.4)
ax.text(XD+1.8, 51.2, "Per-dataset", fontsize=10.8, fontweight="bold", color=A, va="center")
ax.text(XD+1.8, 46.9, "R² 0.48 to 0.94", fontsize=12, fontweight="bold", color=INK, va="top")
ax.text(XD+1.8, 42.4, "MAE and RMSE\nin hours\nPredicted vs true age\nSaved models and\npredict.py", fontsize=9.6, color=INK, va="top", linespacing=1.4)
card(XD, 2.6, WD, 24.4)
ax.text(XD+1.8, 24.3, "Pooled", fontsize=10.8, fontweight="bold", color=B, va="center")
ax.text(XD+1.8, 20.0, "R² 0.75", fontsize=12, fontweight="bold", color=INK, va="top")
ax.text(XD+1.8, 17.4, "95% CI 0.68–0.80\nPer-experiment R²\nUnseen-experiment\ntransfer", fontsize=9.6, color=INK, va="top", linespacing=1.4)

arrow(XA+WA+0.4, 28.5, XB-0.4, 28.5)
arrow(XB+WB+0.4, 36, XC-0.4, 41.7, color=A, rad=-0.15)
arrow(XB+WB+0.4, 21, XC-0.4, 14.8, color=B, rad=0.15)
arrow(XC+WC+0.4, 41.7, XD-0.4, 41.7, color=A)
arrow(XC+WC+0.4, 14.8, XD-0.4, 14.8, color=B)

fig.savefig(f"{FIG}/fig_workflow.png", dpi=200, bbox_inches="tight", facecolor="white")
