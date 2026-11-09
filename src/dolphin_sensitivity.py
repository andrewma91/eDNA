import os
import importlib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error

m1 = importlib.import_module("01_harmonize_data")
m2 = importlib.import_module("02_train_pooled_model")
m3 = importlib.import_module("03_standalone_models")
DATA_DIR, OUT_DIR = m3.DATA_DIR, m3.OUT_DIR
CSV = f"{DATA_DIR}/dolphin/41598_2025_12916_MOESM2_ESM.csv"
lg = lambda x: np.log(np.clip(x, 1e-6, None))

base = pd.read_csv(f"{OUT_DIR}/pooled_4of4.csv")
base = base[base["experiment"]!="dolphin"]
rows = []
for rule in (1, 3):
    d = m3.load_dolphin(CSV, rule)
    ll = np.log(d["length_bp"].values)
    mk = lambda l: np.column_stack([l, l**2, l**3, ll, ll*l])
    n, r = lg(d["conc_norm"].values), np.log(d["copies_floor"].values)
    y, g = d["Hours_base"].values, d["Carboy"].astype(int).astype(str).values
    for label, X in {"raw": mk(r), "normalized": mk(n), "both": np.column_stack([mk(r), mk(n)])}.items():
        p = m3.loo_predict_age(X, y, g)
        rows.append({"rule_min_pos_droplets": rule, "analysis": f"standalone_{label}", "n": len(y), "pct_nondetect": 100*d["is_nd"].mean(), "R2": r2_score(y, p), "MAE_hours": mean_absolute_error(y, p)})
    dp = m1.load_dolphin(CSV, rule)
    pooled = pd.concat([base, dp[base.columns.intersection(dp.columns)]], ignore_index=True)
    pooled = pooled.dropna(subset=["group", "hours", "copies_mL"]).copy()
    pooled = m2.add_normalized_target(pooled)
    res = m2.run_pooled_logo(pooled, n_bootstrap=50)
    pe = res["per_experiment"].set_index("experiment")
    rows.append({"rule_min_pos_droplets": rule, "analysis": "pooled_dolphin_within_pooled_model", "n": int(pe.loc["dolphin", "n"]), "pct_nondetect": 100*dp["is_nd"].mean(), "R2": pe.loc["dolphin", "R2_within_pooled_model"], "MAE_hours": np.nan})
    rows.append({"rule_min_pos_droplets": rule, "analysis": "pooled_overall", "n": len(pooled), "pct_nondetect": np.nan, "R2": res["overall_R2"], "MAE_hours": np.nan})

out = pd.DataFrame(rows)
out.to_csv(f"{OUT_DIR}/dolphin_sensitivity.csv", index=False)
print(out.round(3).to_string(index=False))
