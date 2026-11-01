import numpy as np
import pandas as pd

MARKER_BP = {"Cytb": 79, "16S": 146, "Dloop": 390, "Bridge": 2746}
MARKER_ORDER = ["Cytb", "16S", "Dloop", "Bridge"]

def load_dolphin_raw(csv_path):
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    for c in ["copies_mL", "Hours_base", "Carboy", "Positive_droplets", "Dilution"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Component"] = df["Component"].astype(str).str.strip()
    df["Marker"] = df["Marker"].astype(str).str.strip()
    return df

def one_droplet_lod(df):
    ok = df[(df["Component"] == "DNA") & (df["Control"] == False) & (df["Dilution"] == 1.0)&(df["Positive_droplets"] > 0) & (df["copies_mL"] > 0)]
    return float((ok["copies_mL"] / ok["Positive_droplets"]).median())

def load_dolphin_samples(csv_path, min_pos_droplets=1):
    df = load_dolphin_raw(csv_path)
    lod1 = one_droplet_lod(df)
    k = df[(df["Control"] == False) & (df["Component"] == "DNA") & df["Marker"].isin(MARKER_BP) & df["copies_mL"].notna() & df["Hours_base"].notna() & df["Carboy"].notna() & df["Timepoint_name"].notna()].copy()
    g = k.groupby(["Carboy", "Marker", "Timepoint_name"], as_index=False).agg(Hours_base=("Hours_base", "mean"), copies_mL=("copies_mL", "mean"), pos_total=("Positive_droplets", "sum"), n_tech=("copies_mL", "size"))
    g["Carboy"] = g["Carboy"].astype(int)
    g["is_nd"] = (g["pos_total"] < min_pos_droplets).astype(int)
    g["copies_floor"] = np.where(g["is_nd"] == 1, lod1 / 2, np.maximum(g["copies_mL"], lod1 / 2))
    g["series"] = g["Carboy"].astype(str) + "_" + g["Marker"]
    g = g.sort_values(["series", "Hours_base"]).reset_index(drop=True)
    g["conc_norm"] = g.groupby("series")["copies_floor"].transform(lambda s: s / s.max())
    g["length_bp"] = g["Marker"].map(MARKER_BP).astype(float)
    g["log_conc"] = np.log10(g["copies_floor"])
    g.attrs["lod1"] = lod1
    return g
