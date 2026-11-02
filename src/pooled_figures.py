import os
import importlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

m2 = importlib.import_module("02_train_pooled_model")
OUT, FIG = m2.OUT_DIR, os.environ.get("EDNA_FIG_DIR", os.path.join(os.path.dirname(__file__), "..", "figures"))
NAVY, DEEP, CORAL = "#1E2761", "#065A82", "#F96167"
LABEL = {"carp_warming": "Carp/Warming", "dolphin": "Dolphin", "jo_tanks": "Jo Tanks", "streams": "Streams"}
plt.rcParams.update({"font.family": "sans-serif", "axes.grid": True, "grid.alpha": 0.25})

df = pd.read_csv(f"{OUT}/pooled_4of4_normalized.csv")
loeo = pd.read_csv(f"{OUT}/results_loeo.csv").set_index("held_out_experiment")
pooled = m2.run_pooled_logo(df, n_bootstrap=1000)
per = pooled["per_experiment"].set_index("experiment")

fig, ax = plt.subplots(figsize=(8.5, 5))
exps = sorted(loeo.index)
x = np.arange(len(exps))
ax.bar(x - 0.2, [loeo.loc[e, "R2"] for e in exps], 0.38, color=CORAL, label="Leave-one-experiment-out (unseen design)")
ax.bar(x + 0.2, [per.loc[e, "R2_within_pooled_model"] for e in exps], 0.38, color=DEEP, label="Pooled leave-one-replicate-out")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels([LABEL[e] for e in exps])
ax.set_ylabel("R²"); ax.legend(fontsize=8.5, loc="lower right")
ax.set_title("Generalization gap: unseen experiment vs. unseen replicate", color=NAVY, fontweight="bold")
fig.tight_layout(); fig.savefig(f"{FIG}/fig_loeo_vs_pooled.png", dpi=200); plt.close(fig)

y, p, g = df["y_ratio"].values, pooled["oof_predictions"], df["group"].values
ug = np.unique(g); rng = np.random.default_rng(42); boots = []
for _ in range(1000):
    idx = np.concatenate([np.where(g == k)[0] for k in rng.choice(ug, len(ug), replace=True)])
    boots.append(r2_score(y[idx], p[idx]))
lo, hi = np.percentile(boots, [2.5, 97.5]); r2 = r2_score(y, p)
fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.hist(boots, bins=30, color=DEEP, alpha=0.8)
ax.axvline(r2, color="k", lw=2, label=f"Observed R² = {r2:.3f}")
ax.axvline(lo, color="red", ls="--", label=f"95% CI [{lo:.3f}, {hi:.3f}]"); ax.axvline(hi, color="red", ls="--")
ax.set_xlabel("Bootstrapped pooled R² (resampled by replicate group)"); ax.set_ylabel("Count"); ax.legend()
fig.tight_layout(); fig.savefig(f"{FIG}/fig_bootstrap_ci.png", dpi=200); plt.close(fig)

model, medians = m2.train_final_model(df)
imp = pd.Series(model.feature_importances_, index=m2.FEATURE_COLS).sort_values()
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.barh(imp.index, imp.values, color=DEEP)
ax.set_xlabel("Feature importance (mean decrease in impurity)")
ax.set_title("Feature importance, final pooled model", color=NAVY, fontweight="bold")
fig.tight_layout(); fig.savefig(f"{FIG}/fig_feature_importance.png", dpi=200); plt.close(fig)
print(f"R2={r2:.3f} CI [{lo:.3f},{hi:.3f}]"); print(per.round(3)); print(imp.sort_values(ascending=False).round(3))
