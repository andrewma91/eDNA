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
        rows.append({"dataset": name, "inputs": label, "n": len(y),
                     "R2": r2_score(y, pred), "MAE_hours": mean_absolute_error(y, pred),
                     "RMSE_hours": mean_squared_error(y, pred) ** 0.5})
    return rows
