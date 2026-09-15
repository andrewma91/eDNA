"""
Step 3: Standalone models for each experiment on its own terms (its own
native covariates), predicting ELAPSED TIME SINCE RELEASE from
concentration -- the practical "molecular clock" use case -- rather than
predicting concentration from time. This matches the Carp/Warming model
design (04_carp_warming_time_model.py): concentration is normalized per
series to its own maximum (the first/pulse-release timepoint), then
log-transformed polynomial concentration features predict time.

Run: python 03_standalone_models.py
Output: ../output/standalone_results.csv, and per-dataset predicted-age-
        vs-observed-age figures in ../figures/
"""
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

NAVY, DEEP, TEAL, MINT, CORAL, GOLD = "#1E2761", "#065A82", "#1C7293", "#02C39A", "#F96167", "#D4A017"
COLORS = [DEEP, CORAL, MINT, GOLD, TEAL, "#8E44AD"]
RF_KWARGS = dict(n_estimators=500, max_depth=6, min_samples_leaf=4, random_state=RNG, n_jobs=-1)
plt.rcParams.update({"font.family": "sans-serif", "axes.edgecolor": "#4a4a4a", "axes.linewidth": 0.8, "axes.grid": True, "grid.alpha": 0.25, "figure.facecolor": "white", "savefig.facecolor": "white"})

def loo_predict_age(X, y, groups):
    groups = np.asarray(groups)
    preds = np.full(len(y), np.nan)
    for g in np.unique(groups):
        test = groups == g
        m = RandomForestRegressor(**RF_KWARGS)
        m.fit(X[~test], y[~test])
        preds[test] = m.predict(X[test])
    return preds

def load_dolphin(csv_path):
    MARKER_BP = {"Cytb": 79, "16S": 146, "Dloop": 390, "Bridge": 2746}
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df["Component"], df["Marker"] = df["Component"].astype(str).str.strip(), df["Marker"].astype(str).str.strip()
    df["copies_mL"] = pd.to_numeric(df["copies_mL"], errors="coerce")
    df["Hours_base"] = pd.to_numeric(df["Hours_base"], errors="coerce")
    df["Carboy"] = pd.to_numeric(df["Carboy"], errors="coerce")
    d = df[(df["Control"] == False) & (df["Component"] == "DNA") & df["Marker"].isin(MARKER_BP) & df["copies_mL"].notna() & df["Hours_base"].notna() & df["Carboy"].notna()].copy()
    d["is_nd"] = (d["copies_mL"] <= 0).astype(int)
    d["copies_floor"] = d["copies_mL"].clip(lower=1.6)
    d["series"] = d["Carboy"].astype(int).astype(str) + "_" + d["Marker"]
    d = d.sort_values(["series", "Hours_base"])
    d["conc_norm"] = d.groupby("series")["copies_floor"].transform(lambda s: s / s.max())
    d["length_bp"] = d["Marker"].map(MARKER_BP).astype(float)
    return d

def dolphin_model(d):
    l = np.log(d["conc_norm"].clip(lower=1e-6))
    X = np.column_stack([l, l ** 2, l ** 3, np.log(d["length_bp"]), np.log(d["length_bp"]) * l])
    y = d["Hours_base"].values
    groups = d["Carboy"].astype(int).astype(str).values
    pred = loo_predict_age(X, y, groups)
    r2 = r2_score(y, pred)
    return r2, pred, groups, y


def load_jo(xlsx_path):
    raw = pd.read_excel(xlsx_path, sheet_name="Table S4", header=None)
    block_starts = [i for i, v in enumerate(raw.iloc[4, :]) if v == "Fish size"]
    blocks = []
    for start in block_starts:
        b = raw.iloc[5:, start:start + 8].copy()
        b.columns = raw.iloc[4, start:start + 8].tolist()
        blocks.append(b.dropna(how="all"))
    df = pd.concat(blocks, ignore_index=True)
    df = df.rename(columns={"Fish size": "fish_size", "Time": "hours", "Temperature": "temp_raw", "Tank": "tank"})
    df["hours"] = pd.to_numeric(df["hours"], errors="coerce")
    df["temperature_C"] = pd.to_numeric(df["temp_raw"].astype(str).str.replace("\u2103", "", regex=False), errors="coerce")
    biomass_map = {"Small": 6.2, "Medium": 13.4, "Large": 106.5}
    df["biomass"] = df["fish_size"].map(biomass_map)
    df["conc"] = pd.to_numeric(df["Mean"], errors="coerce")
    df = df[df["conc"].notna() & df["hours"].notna() & df["temperature_C"].notna()].copy()
    LOD_HALF = 1.0 * (100.0 / 2.0) / 1000.0 / 2.0
    df["is_nd"] = (df["conc"] <= 0).astype(int)
    df["conc_floor"] = df["conc"].clip(lower=LOD_HALF)
    df["series"] = df["fish_size"] + "_" + df["tank"].astype(str) + "_" + df["temperature_C"].astype(str)
    df = df.sort_values(["series", "hours"])
    df["conc_norm"] = df.groupby("series")["conc_floor"].transform(lambda s: s / s.max())
    df["group"] = df["fish_size"] + "_" + df["tank"].astype(str)
    return df

def jo_model(df):
    l = np.log(df["conc_norm"].clip(lower=1e-6))
    X = np.column_stack([l, l ** 2, l ** 3, df["temperature_C"], df["temperature_C"] * l, np.log(df["biomass"])])
    y = df["hours"].values
    groups = df["group"].values
    pred = loo_predict_age(X, y, groups)
    r2 = r2_score(y, pred)
    return r2, pred, groups, y

def load_streams(csv_path):
    df = pd.read_csv(csv_path)
    df = df[~df["Background"]].copy()
    df = df[df["treatment"] != "Bucket"].copy()
    df = df[df["filter"] != "Total"].copy()
    filt_map = {"0.2": 0.2, "1": 1.0, "10": 10.0}
    df["particle_um"] = df["filter"].map(filt_map)
    len_map = {"Short": 86.0, "Long": 387.0}
    df["length_bp"] = df["Target"].map(len_map)
    df["copies_mL"] = pd.to_numeric(df["copies_mL"], errors="coerce")
    df = df[df["copies_mL"].notna()].copy()
    lod_map = {"Short": 1.7 / 48.0 / 2.0, "Long": 1.8 / 48.0 / 2.0}
    df["lod_half"] = df["Target"].map(lod_map)
    df["is_nd"] = (df["copies_mL"] <= df["lod_half"] * 2).astype(int)
    df["copies_floor"] = df[["copies_mL", "lod_half"]].max(axis=1)
    df["series"] = df["mesocosm"].astype(str) + "_" + df["treatment"] + "_" + df["particle_um"].astype(str) + "_" + df["length_bp"].astype(str)
    df = df.sort_values(["series", "hours"])
    df["conc_norm"] = df.groupby("series")["copies_floor"].transform(lambda s: s / s.max())
    return df


def streams_model(df):
    l = np.log(df["conc_norm"].clip(lower=1e-6))
    X = np.column_stack([l, l ** 2, l ** 3, np.log(df["particle_um"]), np.log(df["length_bp"]), np.log(df["particle_um"]) * l])
    y = df["hours"].values
    groups = df["mesocosm"].astype(str).values
    pred = loo_predict_age(X, y, groups)
    r2 = r2_score(y, pred)
    return r2, pred, groups, y

def make_age_scatter(y, pred, groups, title, out_path):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    unique_groups = sorted(np.unique(groups))
    for i, g in enumerate(unique_groups):
        mask = groups == g
        ax.scatter(y[mask], pred[mask], s=40, alpha=0.8, color=COLORS[i % len(COLORS)], edgecolor="white", linewidth=0.4, label=str(g))
    lims = [0, max(y.max(), pred.max()) * 1.05]
    ax.plot(lims, lims, "--", color="#555555", linewidth=1)
    ax.set_xlim(lims); ax.set_ylim(lims)
    r2 = r2_score(y, pred)
    ax.set_title(f"{title}  (R\u00b2 = {r2:.2f})", fontsize=13, color=NAVY, fontweight="bold")
    ax.set_xlabel("Observed elapsed time (hrs)", fontsize=10.5)
    ax.set_ylabel("Predicted elapsed time (hrs, LOO)", fontsize=10.5)
    ax.legend(fontsize=7.5, title="Group", title_fontsize=8.5, loc="lower right", ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    results = []

    d = load_dolphin(f"{DATA_DIR}/dolphin/41598_2025_12916_MOESM2_ESM.csv")
    r2, pred, groups, y = dolphin_model(d)
    print(f"Dolphin:  age-prediction R2 = {r2:.3f}  (n={len(d)})")
    make_age_scatter(y, pred, groups, "Dolphin", f"{FIG_DIR}/dolphin_pred_vs_obs.png")
    results.append({"dataset": "dolphin", "R2": r2, "n": len(d)})

    jo = load_jo(f"{DATA_DIR}/jo_tanks/ece34802-sup-0005-tables4.xlsx")
    r2, pred, groups, y = jo_model(jo)
    print(f"Jo Tanks: age-prediction R2 = {r2:.3f}  (n={len(jo)})")
    make_age_scatter(y, pred, groups, "Jo Tanks", f"{FIG_DIR}/jo_tanks_pred_vs_obs.png")
    results.append({"dataset": "jo_tanks", "R2": r2, "n": len(jo)})

    streams = load_streams(f"{DATA_DIR}/streams/Raw_data_supplement_partsizevsmollength.csv")
    r2, pred, groups, y = streams_model(streams)
    print(f"Streams:  age-prediction R2 = {r2:.3f}  (n={len(streams)})")
    make_age_scatter(y, pred, groups, "Streams", f"{FIG_DIR}/streams_pred_vs_obs.png")
    results.append({"dataset": "streams", "R2": r2, "n": len(streams)})

    pd.DataFrame(results).to_csv(f"{OUT_DIR}/standalone_results.csv", index=False)
    print(f"\nSaved {OUT_DIR}/standalone_results.csv/ figs to {FIG_DIR}/")

