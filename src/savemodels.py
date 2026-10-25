import os
import sys
import json
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.ensemble import RandomForestRegressor

RNG = 42
DATA_DIR = os.environ.get("EDNA_DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))
MODEL_DIR = os.environ.get("EDNA_MODEL_DIR", os.path.join(os.path.dirname(__file__), "..", "output", "models"))

def load_dolphin(csv_path):
    MARKER_BP = {"Cytb": 79, "16S": 146, "Dloop": 390, "Bridge": 2746}
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df["Component"], df["Marker"] = df["Component"].astype(str).str.strip(), df["Marker"].astype(str).str.strip()
    df["copies_mL"] = pd.to_numeric(df["copies_mL"], errors="coerce")
    df["Hours_base"] = pd.to_numeric(df["Hours_base"], errors="coerce")
    df["Carboy"] = pd.to_numeric(df["Carboy"], errors="coerce")
    d = df[(df["Control"] == False) & (df["Component"] == "DNA") & df["Marker"].isin(MARKER_BP)&df["copies_mL"].notna() & df["Hours_base"].notna() & df["Carboy"].notna()].copy()
    d["copies_floor"] = d["copies_mL"].clip(lower=1.6)
    d["series"] = d["Carboy"].astype(int).astype(str)+"_"+d["Marker"]
    d = d.sort_values(["series", "Hours_base"])
    d["conc_norm"] = d.groupby("series")["copies_floor"].transform(lambda s: s/s.max())
    d["length_bp"] = d["Marker"].map(MARKER_BP).astype(float)
    return d


def dolphin_features(conc_norm, length_bp):
    l = np.log(np.clip(np.atleast_1d(np.asarray(conc_norm, dtype=float)), 1e-6, None))
    ll = np.log(np.atleast_1d(np.asarray(length_bp, dtype=float)))
    return np.column_stack([l, l ** 2, l ** 3, ll, ll * l])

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
    df["conc_floor"] = df["conc"].clip(lower=LOD_HALF)
    df["series"] = df["fish_size"] + "_" + df["tank"].astype(str) + "_" + df["temperature_C"].astype(str)
    df = df.sort_values(["series", "hours"])
    df["conc_norm"] = df.groupby("series")["conc_floor"].transform(lambda s: s / s.max())
    return df

def jo_features(conc_norm, temperature_C, biomass):
    l = np.log(np.clip(np.atleast_1d(np.asarray(conc_norm, dtype=float)), 1e-6, None))
    t = np.atleast_1d(np.asarray(temperature_C, dtype=float))
    b = np.atleast_1d(np.asarray(biomass, dtype=float))
    return np.column_stack([l, l ** 2, l ** 3, t, t * l, np.log(b)])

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
    df["copies_floor"] = df[["copies_mL", "lod_half"]].max(axis=1)
    df["series"] = df["mesocosm"].astype(str) + "_" + df["treatment"] + "_" + df["particle_um"].astype(str) + "_" + df["length_bp"].astype(str)
    df = df.sort_values(["series", "hours"])
    df["conc_norm"] = df.groupby("series")["copies_floor"].transform(lambda s: s / s.max())
    return df

def streams_features(conc_norm, particle_um, length_bp):
    l = np.log(np.clip(np.atleast_1d(np.asarray(conc_norm, dtype=float)), 1e-6, None))
    p = np.atleast_1d(np.asarray(particle_um, dtype=float))
    ln = np.atleast_1d(np.asarray(length_bp, dtype=float))
    return np.column_stack([l, l ** 2, l ** 3, np.log(p), np.log(ln), np.log(p) * l])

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

def carp_features(c02_norm, c10_norm, temp):
    l02 = np.log(np.clip(np.atleast_1d(np.asarray(c02_norm, dtype=float)), 1e-6, None))
    l10 = np.log(np.clip(np.atleast_1d(np.asarray(c10_norm, dtype=float)), 1e-6, None))
    t = np.atleast_1d(np.asarray(temp, dtype=float))
    return np.column_stack([l02, l02 ** 2, l02 ** 3, l02 * l10, t * l02])

def save_support(model_dir, name, X, groups):
    X = np.asarray(X, dtype=float)
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
    Z = (X - mu) / sd
    groups = np.asarray(groups)
    nn = np.empty(len(Z))
    for i in range(len(Z)):
        other = groups != groups[i]
        nn[i] = np.sqrt(((Z[other] - Z[i]) ** 2).sum(axis=1)).min()
    thr = float(np.percentile(nn, 95))
    np.savez(f"{model_dir}/{name}_support.npz", Z=Z, mu=mu, sd=sd, threshold=thr)
    return thr

def fit_and_save(name, X, y, groups, n_estimators, min_leaf=None):
    kw = dict(n_estimators=n_estimators, max_depth=6, random_state=RNG, n_jobs=-1)
    if min_leaf is not None:
        kw["min_samples_leaf"] = min_leaf
    model = RandomForestRegressor(**kw)
    model.fit(X, y)
    joblib.dump(model, f"{MODEL_DIR}/{name}_model.pkl")
    thr = save_support(MODEL_DIR, name, X, groups)
    print(f"Saved {name}_model.pkl (+ support file) trained on {len(y)} rows; coverage threshold = {thr:.2f}")

if __name__ == "__main__":
    os.makedirs(MODEL_DIR, exist_ok=True)
    manifest = {}

    d = load_dolphin(f"{DATA_DIR}/dolphin/41598_2025_12916_MOESM2_ESM.csv")
    fit_and_save("dolphin", dolphin_features(d["conc_norm"].values, d["length_bp"].values), d["Hours_base"].values, d["Carboy"].values, 500, 4)
    manifest["dolphin"] = {"inputs": ["conc_norm", "length_bp"], "n_train": len(d)}

    jo = load_jo(f"{DATA_DIR}/jo_tanks/ece34802-sup-0005-tables4.xlsx")
    fit_and_save("jo_tanks", jo_features(jo["conc_norm"].values, jo["temperature_C"].values, jo["biomass"].values), jo["hours"].values, (jo["fish_size"] + "_" + jo["tank"].astype(str)).values, 500, 4)
    manifest["jo_tanks"] = {"inputs": ["conc_norm", "temperature_c", "biomass"], "n_train": len(jo)}

    st = load_streams(f"{DATA_DIR}/streams/Raw_data_supplement_partsizevsmollength.csv")
    fit_and_save("streams", streams_features(st["conc_norm"].values, st["particle_um"].values, st["length_bp"].values), st["hours"].values, st["mesocosm"].astype(str).values, 500, 4)
    manifest["streams"] = {"inputs": ["conc_norm", "particle_um", "length_bp"], "n_train": len(st)}

    piv = load_carp(f"{DATA_DIR}/carp_warming/Data_and_metadata_for_ddPCR_eDNA_concentrations_for_Warming_increases_environmental_DNA_(eDNA)_removal_rates_in_flowing_waters.xlsx")
    for species, name in [("CARP", "carp"), ("STLHD", "steelhead")]:
        sub = piv[piv["Target"] == species]
        fit_and_save(name, carp_features(sub["c02_norm"].values, sub["c10_norm"].values, sub["Temp"].astype(float).values), sub["Hours"].values, sub["Rep"].values, 800)
        manifest[name] = {"inputs": ["c02_norm", "c10_norm", "temp"], "n_train": len(sub)}

    manifest["_built_with"] = {"scikit-learn": sklearn.__version__, "numpy": np.__version__, "python": sys.version.split()[0]}
    with open(f"{MODEL_DIR}/manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\ncheck {MODEL_DIR}/")
