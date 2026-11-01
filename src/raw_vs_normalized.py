import os
import importlib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

m3 = importlib.import_module("standalone_models")
m4 = importlib.import_module("carp_warming")
DATA_DIR, OUT_DIR = m3.DATA_DIR, m3.OUT_DIR


def poly(l):
    return [l, l ** 2, l ** 3]


def evaluate(name, variants, y, groups, predictor=None):
    predictor = predictor or m3.loo_predict_age
    rows = []
    for label, X in variants.items():
        if label == "baseline":
            pred = np.full(len(y), np.nan)
            for g in np.unique(groups):
                t = groups == g
                pred[t] = y[~t].mean()
        else:
            pred = predictor(X, y, groups)
        rows.append({"dataset": name, "inputs": label, "n": len(y), "R2": r2_score(y, pred), "MAE_hours": mean_absolute_error(y, pred), "RMSE_hours": mean_squared_error(y, pred) ** 0.5})
    return rows


def lg(x):
    return np.log(np.clip(x, 1e-6, None))


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []

    d = m3.load_dolphin(f"{DATA_DIR}/dolphin/41598_2025_12916_MOESM2_ESM.csv")
    ll = np.log(d["length_bp"].values)
    n, r = lg(d["conc_norm"].values), np.log(d["copies_floor"].values)
    mk = lambda l: np.column_stack(poly(l) + [ll, ll * l])
    rows += evaluate("dolphin", {"raw": mk(r), "normalized": mk(n),"both": np.column_stack([mk(r), mk(n)]), "baseline": None}, d["Hours_base"].values, d["Carboy"].astype(int).astype(str).values)

    jo = m3.load_jo(f"{DATA_DIR}/jo_tanks/ece34802-sup-0005-tables4.xlsx")
    T, B = jo["temperature_C"].values, np.log(jo["biomass"].values)
    n, r = lg(jo["conc_norm"].values), np.log(jo["conc_floor"].values)
    mk = lambda l: np.column_stack(poly(l) + [T, T * l, B])
    rows += evaluate("jo_tanks", {"raw": mk(r), "normalized": mk(n), "both": np.column_stack([mk(r), mk(n)]), "baseline": None}, jo["hours"].values, jo["group"].values)
