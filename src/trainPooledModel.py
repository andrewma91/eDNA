# prereq: harmonize_data.py
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
RNG = 42
OUT_DIR = os.environ.get("EDNA_OUT_DIR", os.path.join(os.path.dirname(__file__), "..", "output"))

def add_normalized_target(df):
    df = df.copy()
    df["particle_key"] = df["particle_um"].fillna(-1).astype(str)
    df["length_key"] = df["length_bp"].fillna(-1).astype(str)
    df["series_id"] = df["group"].astype(str) + "|" + df["particle_key"] + "|" + df["length_key"]

    df = df.sort_values(["series_id", "hours"])
    first_conc = df.groupby("series_id").apply(lambda g: g.iloc[0]["copies_mL"] if g.iloc[0]["copies_mL"] > 0 else g[g["copies_mL"] > 0]["copies_mL"].min())
    valid_series = first_conc[first_conc.notna() & (first_conc > 0)].index
    df = df[df["series_id"].isin(valid_series)].copy()
    df["C_first"] = df["series_id"].map(first_conc)

    lod_by_exp = {"dolphin": 1.6, "streams": 1.8 / 48 / 2, "carp_warming": 0.25, "jo_tanks": 1.0 * (100 / 2) / 1000 / 2}
    df["lod_half_exp"] = df["experiment"].map(lod_by_exp)
    df["copies_floor"] = df[["copies_mL", "lod_half_exp"]].max(axis=1)
    df["y_ratio"] = np.log(df["copies_floor"] / df["C_first"])
    return df


def build_features(df):
    X = pd.DataFrame(index=df.index)
    h = df["hours"].astype(float)
    X["hours"] = h
    X["sqrt_hours"] = np.sqrt(h.clip(lower=0))
    X["log1p_hours"] = np.log1p(h.clip(lower=0))

    X["has_length"] = df["length_bp"].notna().astype(int)
    len_fill = df["length_bp"].fillna(df["length_bp"].median())
    X["log_length"] = np.log(len_fill)
    X["length_x_hours"] = X["log_length"] * X["log1p_hours"] * X["has_length"]

    X["has_particle"] = df["particle_um"].notna().astype(int)
    part_fill = df["particle_um"].fillna(df["particle_um"].median())
    X["log_particle"] = np.log(part_fill)
    X["particle_x_hours"] = X["log_particle"] * X["log1p_hours"] * X["has_particle"]

    X["has_temp"] = df["temperature_C"].notna().astype(int)
    temp_fill = df["temperature_C"].fillna(df["temperature_C"].median())
    X["temp"] = temp_fill
    X["temp_x_hours"] = X["temp"] * X["log1p_hours"] * X["has_temp"]
    return X

FEATURE_COLS = ["hours", "sqrt_hours", "log1p_hours", "has_length", "log_length", "length_x_hours", "has_particle", "log_particle", "particle_x_hours", "has_temp", "temp", "temp_x_hours"]

def run_loeo(df):
    X_all = build_features(df)
    y_all = df["y_ratio"].values
    results = []
    for exp in sorted(df["experiment"].unique()):
        train_mask = (df["experiment"] != exp).values
        test_mask = ~train_mask
        model = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=RNG, n_jobs=-1)
        model.fit(X_all[train_mask], y_all[train_mask])
        pred = model.predict(X_all[test_mask])
        truth = y_all[test_mask]
        dummy_pred = np.full_like(truth, y_all[train_mask].mean())
        results.append({"held_out_experiment": exp, "n_train": int(train_mask.sum()), "n_test": int(test_mask.sum()), "R2": r2_score(truth, pred), "MAE": mean_absolute_error(truth, pred), "dummy_R2": r2_score(truth, dummy_pred),})
    return pd.DataFrame(results)


def run_pooled_logo(df, n_bootstrap=200):
    X_all = build_features(df)
    y_all = df["y_ratio"].values
    groups = df["group"].values
    unique_groups = np.unique(groups)

    all_pred = np.full(len(df), np.nan)
    for g in unique_groups:
        test_mask = groups == g
        train_mask = ~test_mask
        model = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=RNG, n_jobs=-1)
        model.fit(X_all[train_mask], y_all[train_mask])
        all_pred[test_mask] = model.predict(X_all[test_mask])

    overall_r2 = r2_score(y_all, all_pred)
    rng = np.random.default_rng(RNG)
    boot_r2 = []
    for _ in range(n_bootstrap):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in sampled_groups])
        boot_r2.append(r2_score(y_all[idx], all_pred[idx]))
    ci_lo, ci_hi = np.percentile(boot_r2, [2.5, 97.5])

    per_exp = []
    for exp in sorted(df["experiment"].unique()):
        mask = (df["experiment"] == exp).values
        per_exp.append({"experiment": exp, "n": int(mask.sum()), "R2_within_pooled_model": r2_score(y_all[mask], all_pred[mask]), "MAE": mean_absolute_error(y_all[mask], all_pred[mask])})

    return {"overall_R2": overall_r2, "overall_R2_CI95": (ci_lo, ci_hi), "per_experiment": pd.DataFrame(per_exp), "oof_predictions": all_pred}


def train_final_model(df):
    medians = {"length_bp": df["length_bp"].median(), "particle_um": df["particle_um"].median(), "temperature_C": df["temperature_C"].median()}
    X = build_features(df)[FEATURE_COLS]
    y = df["y_ratio"].values
    model = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=RNG, n_jobs=-1)
    model.fit(X, y)
    return model, medians


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(f"{OUT_DIR}/pooled_4of4.csv")
    n_before = len(df)
    df = df.dropna(subset=["group", "hours", "copies_mL"]).copy()
    df = add_normalized_target(df)
    print(f"{len(df)} rows ({n_before - len(df)} dropped), {df['series_id'].nunique()} decay curves, "
          f"{df['group'].nunique()} LOGO groups, {df['experiment'].nunique()} experiments\n")

    print("=" * 70)
    print("A) LEAVE-ONE-EXPERIMENT-OUT (zero-shot generalization)")
    print("=" * 70)
    loeo = run_loeo(df)
    print(loeo.to_string(index=False))
    loeo.to_csv(f"{OUT_DIR}/results_loeo.csv", index=False)

    print("\n" + "=" * 70)
    print("B) POOLED LEAVE-ONE-GROUP-OUT (single unified model, mixed folds)")
    print("=" * 70)
    pooled = run_pooled_logo(df)
    print(f"Overall R2 = {pooled['overall_R2']:.3f} " f"(95% CI [{pooled['overall_R2_CI95'][0]:.3f}, {pooled['overall_R2_CI95'][1]:.3f}])")
    print(pooled["per_experiment"].to_string(index=False))
    pooled["per_experiment"].to_csv(f"{OUT_DIR}/results_pooled_logo.csv", index=False)

    df.to_csv(f"{OUT_DIR}/pooled_4of4_normalized.csv", index=False)

    print("\train final on 100% of data")
    model, medians = train_final_model(df)
    joblib.dump((model, medians, FEATURE_COLS), f"{OUT_DIR}/edna_pooled_model.pkl")
    print(f"{OUT_DIR}/edna_pooled_model.pkl")
