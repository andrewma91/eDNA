# load and harmonize data, then run this
import os
import numpy as np
import pandas as pd
DATA_DIR = os.environ.get("EDNA_DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))
OUT_DIR = os.environ.get("EDNA_OUT_DIR", os.path.join(os.path.dirname(__file__), "..", "output"))

def load_dolphin(csv_path, lod_half=1.6):
    # Brandão-Dias et al., Scientific Reports
    MARKER_BP = {"Cytb": 79, "16S": 146, "Dloop": 390, "Bridge": 2746}
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df["Component"] = df["Component"].astype(str).str.strip()
    df["Marker"] = df["Marker"].astype(str).str.strip()
    df["copies_mL"] = pd.to_numeric(df["copies_mL"], errors="coerce")
    df["Hours_base"] = pd.to_numeric(df["Hours_base"], errors="coerce")
    df["Carboy"] = pd.to_numeric(df["Carboy"], errors="coerce")
    d1 = df[(df["Control"] == False) & (df["Component"] == "DNA") & df["Marker"].isin(MARKER_BP) & df["copies_mL"].notna() & df["Hours_base"].notna() & df["Carboy"].notna()].copy()
    d1["is_nd"] = (d1["copies_mL"] == 0).astype(int)
    d1["copies_adj"] = d1["copies_mL"].replace(0, lod_half)
    d1["length_bp"] = d1["Marker"].map(MARKER_BP).astype(float)

    out = pd.DataFrame({"experiment": "dolphin", "group": "dolphin_carboy" + d1["Carboy"].astype(int).astype(str), "hours": d1["Hours_base"], "length_bp": d1["length_bp"], "particle_um": np.nan, "temperature_C": 15.0, "biomass_or_conc": np.nan, "water_vol_L": np.nan, "copies_mL": d1["copies_mL"], "is_nd": d1["is_nd"], "y_log10": np.log10(d1["copies_adj"]), "marker": d1["Marker"],})
    return out.reset_index(drop=True)

def load_carp_warming(ddpcr_xlsx_path, lod_half=0.25):
    # Snyder et al., Warming increases eDNA removal rates in flowing waters
    df = pd.read_excel(ddpcr_xlsx_path, sheet_name="ddPCR eDNA concentrations")
    df["GC.mL"] = pd.to_numeric(df["GC.mL"], errors="coerce")
    df = df[df["GC.mL"].notna()].copy()
    size_map = {"0.2": 0.2, "1.0": 1.0, 1.0: 1.0, 0.2: 0.2}
    df["particle_um"] = df["Size"].map(size_map).fillna(pd.to_numeric(df["Size"], errors="coerce"))
    df["is_nd"] = (df["GC.mL"] <= 0).astype(int)
    df["copies_adj"] = df["GC.mL"].clip(lower=lod_half)
    out = pd.DataFrame({"experiment": "carp_warming", "group": "carp_" + df["Temp"].astype(str) + "_" + df["Rep"].astype(str) + "_" + df["Target"].astype(str), "hours": df["Hours"].astype(float), "length_bp": np.nan, "particle_um": df["particle_um"], "temperature_C": pd.to_numeric(df["Temp"], errors="coerce"), "biomass_or_conc": np.nan, "water_vol_L": df["H2OvolL"], "copies_mL": df["GC.mL"], "is_nd": df["is_nd"], "y_log10": np.log10(df["copies_adj"]), "target_species": df["Target"],})
    return out.reset_index(drop=True)

def _parse_jo_block(df_raw, start_col, ncols):
    header = df_raw.iloc[4, start_col:start_col + ncols].tolist()
    body = df_raw.iloc[5:, start_col:start_col + ncols].copy()
    body.columns = header
    return body.dropna(how="all")

def load_jo_decay(xlsx_s4_path, lod_half=1.0 * (100.0 / 2.0) / 1000.0 / 2.0):
    # Jo et al. 2019, Ecology and Evolution
    raw = pd.read_excel(xlsx_s4_path, sheet_name="Table S4", header=None)
    block_starts = [i for i, v in enumerate(raw.iloc[4, :]) if v == "Fish size"]
    blocks = [_parse_jo_block(raw, start, 8) for start in block_starts]
    df = pd.concat(blocks, ignore_index=True)
    df = df.rename(columns={"Fish size": "fish_size", "Time": "hours", "Temperature": "temp_raw", "Tank": "tank"})
    df["hours"] = pd.to_numeric(df["hours"], errors="coerce")
    df["temperature_C"] = pd.to_numeric(df["temp_raw"].astype(str).str.replace("\u2103", "", regex=False), errors="coerce")
    biomass_map = {"Small": 6.2, "Medium": 13.4, "Large": 106.5}
    df["biomass_or_conc"] = df["fish_size"].map(biomass_map)

    df["conc_per2uL"] = pd.to_numeric(df["Mean"], errors="coerce")
    df = df[df["conc_per2uL"].notna()].copy()
    df["conc"] = df["conc_per2uL"] * (100.0 / 2.0) / 1000.0

    df["is_nd"] = (df["conc"] <= 0).astype(int)
    df["copies_adj"] = df["conc"].clip(lower=lod_half)

    out = pd.DataFrame({"experiment": "jo_tanks", "group": "jo_" + df["fish_size"] + "_" + df["tank"].astype(str) + "_" + df["temperature_C"].astype(str), "hours": df["hours"], "length_bp": 127.0, "particle_um": np.nan, "temperature_C": df["temperature_C"], "biomass_or_conc": df["biomass_or_conc"], "water_vol_L": np.nan, "copies_mL": df["conc"], "is_nd": df["is_nd"], "y_log10": np.log10(df["copies_adj"]), "fish_size": df["fish_size"],})
    return out.reset_index(drop=True)

def load_streams(raw_csv_path):
    # Brandão-Dias et al., Environmental DNA
    df = pd.read_csv(raw_csv_path)
    df = df[~df["Background"]].copy()
    df = df[df["treatment"] != "Bucket"].copy()
    df = df[df["filter"] != "Total"].copy()

    filt_map = {"0.2": 0.2, "1": 1.0, "10": 10.0}
    df["particle_um"] = df["filter"].map(filt_map)
    len_map = {"Short": 86.0, "Long": 387.0}
    df["length_bp"] = df["Target"].map(len_map)
    lod_map_mL = {"Short": 1.7 / 48.0, "Long": 1.8 / 48.0}
    df["lod_half"] = df["Target"].map(lod_map_mL) / 2.0

    df["copies_mL"] = pd.to_numeric(df["copies_mL"], errors="coerce")
    df = df[df["copies_mL"].notna()].copy()

    df["is_nd"] = (df["copies_mL"] <= df["lod_half"] * 2).astype(int)
    df["copies_adj"] = df[["copies_mL", "lod_half"]].max(axis=1)

    out = pd.DataFrame({"experiment": "streams", "group": "streams_meso" + df["mesocosm"].astype(str) + "_" + df["treatment"], "hours": df["hours"].astype(float), "length_bp": df["length_bp"], "particle_um": df["particle_um"], "temperature_C": np.nan, "biomass_or_conc": np.nan, "water_vol_L": df["Post_Evaporation"] / 1000.0 if df["Post_Evaporation"].max() > 100 else df["Post_Evaporation"], "copies_mL": df["copies_mL"], "is_nd": df["is_nd"], "y_log10": np.log10(df["copies_adj"]), "light": df["Dark_light"], "substrate": df["Substrate"],})
    return out.reset_index(drop=True)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    dolphin = load_dolphin(f"{DATA_DIR}/dolphin/41598_2025_12916_MOESM2_ESM.csv")
    print(f"Dolphin: {dolphin.shape}, {dolphin['group'].nunique()} groups")

    carp = load_carp_warming(f"{DATA_DIR}/carp_warming/Data_and_metadata_for_ddPCR_eDNA_concentrations_for_Warming_increases_environmental_DNA_(eDNA)_removal_rates_in_flowing_waters.xlsx")
    print(f"Carp/Warming: {carp.shape}, {carp['group'].nunique()} groups")

    jo = load_jo_decay(f"{DATA_DIR}/jo_tanks/ece34802-sup-0005-tables4.xlsx")
    print(f"Jo Tanks: {jo.shape}, {jo['group'].nunique()} groups")

    streams = load_streams(f"{DATA_DIR}/streams/Raw_data_supplement_partsizevsmollength.csv")
    print(f"Streams: {streams.shape}, {streams['group'].nunique()} groups")
  
    common_cols = ["experiment", "group", "hours", "length_bp", "particle_um", "temperature_C", "biomass_or_conc", "water_vol_L", "copies_mL", "is_nd", "y_log10"]
    pooled = pd.concat([dolphin[common_cols], carp[common_cols], jo[common_cols], streams[common_cols]], ignore_index=True)

    print("\n=== POOLED SUMMARY ===")
    print(pooled.groupby("experiment").agg(n_rows=("y_log10", "size"), n_groups=("group", "nunique"), pct_nd=("is_nd", "mean")))
  
    pooled.to_csv(f"{OUT_DIR}/pooled_4of4.csv", index=False)
    print(f"\nSaved {OUT_DIR}/pooled_4of4.csv: {pooled.shape}")
