# last step. reference run_all.sh for steps
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

RNG = 42
DATA_DIR = os.environ.get("EDNA_DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))
FIG_DIR = os.environ.get("EDNA_FIG_DIR", os.path.join(os.path.dirname(__file__), "..", "figures"))

NAVY, DEEP, TEAL, MINT, CORAL, GOLD, PURPLE = "#1E2761","#065A82","#1C7293","#02C39A","#F96167","#D4A017","#8E34AD"
COLORS = [DEEP, CORAL, MINT, GOLD, TEAL, PURPLE, "#555555", "#B33F62", "#3F8EFC", "#7A9E7E"]
RF_KWARGS = dict(n_estimators=500, max_depth=6, min_samples_leaf=4, random_state=RNG, n_jobs=-1)

plt.rcParams.update({"font.family": "sans-serif", "axes.edgecolor": "#4a4a4a", "axes.linewidth": 0.8, "axes.grid": True, "grid.alpha": 0.25, "figure.facecolor": "white", "savefig.facecolor": "white"})

def loo_predict_age(X, y, groups):
    groups = np.asarray(groups)
    preds = np.full(len(y), np.nan)
    for g in np.unique(groups):
        test =groups == g
        m = RandomForestRegressor(**RF_KWARGS)
        m.fit(X[~test], y[~test])
        preds[test] = m.predict(X[test])
    return preds

def trim_at_last_detection(df, series_col, is_nd_col, hours_col):
    keep_mask = pd.Series(True, index=df.index)
    for s, sub in df.groupby(series_col):
        detected = sub[sub[is_nd_col] == 0]
        if len(detected) == 0:
            continue
        last_detect_hour = detected[hours_col].max()
        drop_idx = sub[sub[hours_col] > last_detect_hour].index
        keep_mask.loc[drop_idx] = False
    return df[keep_mask].copy()


def age_panel(ax, y, pred, groups, title):
    unique_groups = sorted(np.unique(groups))
    for i,g in enumerate(unique_groups):
        mask = groups == g
        ax.scatter(y[mask], pred[mask], s=34, alpha=1.0, color=COLORS[i % len(COLORS)], edgecolor="white", linewidth=0.4, label=str(g))
    lims = [0, max(y.max(), pred.max()) * 1.05]
    ax.plot(lims, lims, "--", color="#555555", linewidth=1)
    ax.set_xlim(lims); ax.set_ylim(lims)
    r2 =r2_score(y, pred)
    ax.set_title(f"{title}\nPredicted age (LOO, R\u00b2 = {r2:.2f})", fontsize=12.5, color=NAVY, fontweight="bold")
    ax.set_xlabel("Observed elapsed time (hrs)", fontsize=10.5)
    ax.set_ylabel("Predicted elapsed time (hrs)", fontsize=10.5)

def load_dolphin(csv_path):
    MARKER_BP = {"Cytb": 79, "16S": 146, "Dloop": 390, "Bridge": 2746}
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df["copies_mL"] = pd.to_numeric(df["copies_mL"], errors="coerce")
    df["Hours_base"] =pd.to_numeric(df["Hours_base"], errors="coerce")
    df["Carboy"] = pd.to_numeric(df["Carboy"], errors="coerce")
    d = df[(df["Control"] == False) & (df["Component"] == "DNA") & df["Marker"].isin(MARKER_BP)&df["copies_mL"].notna() & df["Hours_base"].notna() & df["Carboy"].notna()].copy()
    d["is_nd"] = (d["copies_mL"] <= 0).astype(int)
    d["copies_floor"]= d["copies_mL"].clip(lower=1.6)
    d["series"] = d["Carboy"].astype(int).astype(str) + "_" + d["Marker"]
    d = d.sort_values(["series", "Hours_base"])
    d["conc_norm"] = d.groupby("series")["copies_floor"].transform(lambda s: s / s.max())
    d["length_bp"] = d["Marker"].map(MARKER_BP).astype(float)
    d["log_conc"] = np.log10(d["copies_floor"])

def dolphin_figured(d, out_path):
    l = np.log(d["conc_norm"].clip(lower=1e-6))
    X = np.column_stack([l, l **2, l ** 3, np.log(d["length_bp"]),np.log(d["length_bp"]) * l])
    y_age = d["Hours_base"].values
    groups = d["Carboy"].astype(int).astype(str).values
    pred_age = loo_predict_age(X, y_age, groups)
    d_trim = trim_at_last_detection(d, "series", "is_nd", "Hours_base")
    markers_order = ["Cytb", "16S", "Dloop", "Bridge"]
    marker_len = {"Cytb": 79, "16S": 146, "Dloop": 390, "Bridge": 27446}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for carboy_i, cb in enumerate(sorted(d_trim["Carboy"].unique())):
        ls = ["-", "--", ":"][carboy_i % 3]
        for i, mk in enumerate(markers_order):
            sub = d_trim[(d_trim["Carboy"] == cb) & (d_trim["Marker"] == mk)].sort_values("Hours_base")
            axes[0].plot(sub["Hours_base"], sub["log_conc"], marker="o", markersize=4, color=COLORS[i], linestyle=ls, alpha=0.8, linewidth=1.3, label=f"{mk} ({marker_len[mk]}bp)"
                         if carboy_i == 0 else Non)
    age_panel(axes[1], y_age, pred_age, groups, "Dolphin")
    axes[1].legend(fontsize=8, title="Carboy", title_fontsize=8.5, loc="lower right")

    fig.suptitle("Dolphin", fontsize=13.5, color=NAVY, y=1.03)

def load_jo(xlsx_path):
    raw = pd.read_excel(xlsx_path, sheet_name="Table S4", header=None)
    block_starts = [i for i, v in enumerate(raw.iloc[4, :]) if v=="Fish size"]
    blocks = []
    for start in block_starts:
        b = raw.iloc[5:, start:start + 8].copy()
        b.columns = raw.iloc[4, start:start + 8].tolist()
        blocks.append(b.dropna(how="all"))
    df = pd.concat(blocks, ignore_index=True)
    df["hours"] = pd.to_numeric(df["hours"], errors="coerce")
    df["biomass"] = df["fish_size"].map(biomass_map)
    df["conc"] = pd.to_numeric(df["Mean"], errors="coerce")
    LOD_HALF = 1.0 * (100.0 / 2.0) / 1000.0 / 2.0
    df["conc_floor"] =df["conc"].clip(lower=LOD_HALF)
    df["series"]= df["fish_size"] + "_" + df["tank"].astype(str) + "_" + df["temperature_C"].astype(str)
    df["conc_norm"] = df.groupby("series")["conc_floor"].transform(lambda s: s / s.max())
    df["log_conc"] = np.log10(df["conc_floor"])
    df["group"] = df["fish_size"] + "_" + df["tank"].astype(str)

def jo_figure(df, out_path):
    l = np.log(df["conc_norm"].clip(lower=1e-6))
    X = np.column_stack([l, l ** 2,l ** 3, df["temperature_C"], df["temperature_C"] * l, np.log(df["biomass"])])
    y_age =df["hours"].values
    groups=df["group"].values
    pred_age = loo_predict_age(X, y_age, groups)

    df_trim = trim_at_last_detection(df, "series", "is_nd", "hours")
    temps = sorted(df["temperature_C"].unique())
    size_colors = {"Small": MINT, "Medium": CORAL, "Large": DEEP}

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [2, 1]})
    ax_obs = axes[0]
    for tp_i, tp in enumerate(temps):
        ls = ["-", "--", ":", "-."][tp_i % 4]
        for sz in ["Small","Medium", "Large"]:
            sub = df_trim[(df_trim["fish_size"] == sz) & (df_trim["temperature_C"] == tp)]
            agg = sub.groupby("hours")["log_conc"].mean().reset_index()
            ax_obs.plot(agg["hours"], agg["log_conc"], marker="o", markersize=3, color=size_colors[sz], linestyle=ls, alpha=0.8, linewidth=1.2, label=sz if tp_i == 0 else None)

    age_panel(axes[1], y_age, pred_age, groups, "Jo Tanks")
    fig.suptitle("Jo Tanks", fontsize=13.5, color=NAVY, y=1.03)



def load_streams(csv_path):
# update
    return df


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    d = load_dolphin(f"{DATA_DIR}/dolphin/41598_2025_12916_MOESM2_ESM.csv")
    dolphin_figure(d, f"{FIG_DIR}/dolphin_two_panel.png")
    jo = load_jo(f"{DATA_DIR}/jo_tanks/ece34802-sup-0005-tables4.xlsx")
    jo_figure(jo, f"{FIG_DIR}/jo_tanks_two_panel.png")
    streams = load_streams(f"{DATA_DIR}/streams/Raw_data_supplement_partsizevsmollength.csv")
    streams_figure(streams, f"{FIG_DIR}/streams_two_panel.png")
