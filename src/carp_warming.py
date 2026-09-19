# step 4
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
RNG = 42
DATA_DIR = os.environ.get("EDNA_DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))
OUT_DIR = os.environ.get("EDNA_OUT_DIR", os.path.join(os.path.dirname(__file__), "..", "output"))
FIG_DIR = os.environ.get("EDNA_FIG_DIR", os.path.join(os.path.dirname(__file__), "..", "figures"))
NAVY, DEEP, CORAL, MINT = "#1E2761", "#065A82", "#F96167", "#02C39A"
plt.rcParams.update({"font.family": "sans-serif", "axes.edgecolor": "#4a4a4a", "axes.linewidth": 0.8, "axes.grid": True, "grid.alpha": 0.25, "figure.facecolor": "white", "savefig.facecolor": "white"})

def load_carp(xlsx_path):
    df = pd.read_excel(xlsx_path, sheet_name="ddPCR eDNA concentrations")
    df["GC.mL"] = pd.to_numeric(df["GC.mL"], errors="coerce")
    df = df.dropna(subset=["GC.mL"])
    piv = df.pivot_table(index=["Temp", "Rep", "Time", "Hours", "Target"], columns="Size", values="GC.mL", aggfunc="mean").reset_index()
    piv.columns = ["Temp", "Rep", "Time", "Hours", "Target", "c02", "c10"]
    piv = piv.dropna(subset=["c02", "c10"])
    key = piv["Temp"].astype(str) + "_" + piv["Rep"] + "_" + piv["Target"]
    piv["key"] = key
    piv["c02_norm"] = piv.groupby("key")["c02"].transform(lambda s: s / s.max())
    piv["c10_norm"] = piv.groupby("key")["c10"].transform(lambda s: s / s.max())
    return piv

def build_features(sub, n_features=5):
    l02 = np.log(sub["c02_norm"].clip(lower=1e-6))
    l10 = np.log(sub["c10_norm"].clip(lower=1e-6))
    full = np.column_stack([l02, l02 ** 2, l02 ** 3, l02 * l10, sub["Temp"].astype(float) * l02])
    return full[:, :n_features] if n_features < 5 else full

def loo_by_rep(X, y, reps):
    reps = np.asarray(reps)
    preds = np.full(len(y), np.nan)
    for r in np.unique(reps):
        test = reps == r
        m = RandomForestRegressor(n_estimators=800, max_depth=6, random_state=RNG, n_jobs=-1)
        m.fit(X[~test], y[~test])
        preds[test] = m.predict(X[test])
    return preds

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    piv = load_carp(f"{DATA_DIR}/carp_warming/Data_and_metadata_for_ddPCR_eDNA_concentrations_for_Warming_increases_environmental_DNA_(eDNA)_removal_rates_in_flowing_waters.xlsx")
    print(f"Loaded {len(piv)} rows: {piv['Target'].value_counts().to_dict()}")

    results = []
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6))
    for ax, species in zip(axes, ["CARP", "STLHD"]):
        sub = piv[piv["Target"] == species].reset_index(drop=True)
        X = build_features(sub)
        y = sub["Hours"].values
        reps = sub["Rep"].values
        preds = loo_by_rep(X, y, reps)
        r2 = r2_score(y, preds)
        print(f"{species}: LOGO-CV (by tank) R2 = {r2:.3f}")
        results.append({"species": species, "test": "within_species_LOGO", "R2": r2})

        for i, r in enumerate(sorted(np.unique(reps))):
            mask = reps == r
            ax.scatter(y[mask], preds[mask], s=40, alpha=0.85, label=r, color=["#065A82", "#F96167", "#02C39A", "#D4A017"][i % 4], edgecolor="white", linewidth=0.4)
        lims = [0, max(y.max(), preds.max()) * 1.05]
        ax.plot(lims, lims, "--", color="#555555", linewidth=1)
        ax.set_title(f"{'Common Carp' if species == 'CARP' else 'Steelhead Trout'} (R\u00b2 = {r2:.2f})", fontsize=13, color=NAVY, fontweight="bold")
        ax.set_xlabel("Observed elapsed time (hrs)")
        ax.set_ylabel("Predicted elapsed time (hrs, LOO)")
        ax.legend(fontsize=8, title="Tank")
    fig.suptitle("Carp/Warming: leave-one-tank-out, predicted vs. observed elapsed time", fontsize=14, fontweight="bold", color=NAVY, y=1.03)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/carp_warming_pred_vs_obs.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("\n CROSS SPECIES GENERALIZATION (only 2 features: log(0.2um), log(0.2um)^2)")
    carp = piv[piv["Target"] == "CARP"]
    stlhd = piv[piv["Target"] == "STLHD"]
    carp_X2, stlhd_X2 = build_features(carp, 2), build_features(stlhd, 2)
  
    m1 = RandomForestRegressor(n_estimators=800, max_depth=6, random_state=RNG, n_jobs=-1)
    m1.fit(carp_X2, carp["Hours"].values)
    pred_s = m1.predict(stlhd_X2)
    r2_c2s = r2_score(stlhd["Hours"].values, pred_s)
    print(f"Train Carp -> Test Steelhead: R2 = {r2_c2s:.3f}")
    results.append({"species": "carp_to_steelhead", "test": "cross_species", "R2": r2_c2s})
  
    m2 = RandomForestRegressor(n_estimators=800, max_depth=6, random_state=RNG, n_jobs=-1)
    m2.fit(stlhd_X2, stlhd["Hours"].values)
    pred_c = m2.predict(carp_X2)
    r2_s2c = r2_score(carp["Hours"].values, pred_c)
    print(f"Train Steelhead -> Test Carp: R2 = {r2_s2c:.3f}")
    results.append({"species": "steelhead_to_carp", "test": "cross_species", "R2": r2_s2c})

    pd.DataFrame(results).to_csv(f"{OUT_DIR}/carp_warming_results.csv", index=False)
    print(f"\nSaved {OUT_DIR}/carp_warming_results.csv. fig at {FIG_DIR}/")
