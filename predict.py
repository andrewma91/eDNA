import argparse
import os
import numpy as np
import joblib

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "output", "models")
NAMES = ["dolphin", "jo_tanks", "streams", "carp", "steelhead"]


def _L(c):
    return np.log(np.clip(np.atleast_1d(np.asarray(c, dtype=float)), 1e-6, None))

def _A(v):
    return np.atleast_1d(np.asarray(v, dtype=float))

def _features(name, **kw):
    if name == "dolphin":
        l, ll = _L(kw["conc_norm"]), np.log(_A(kw["length_bp"]))
        return np.column_stack([l, l ** 2, l ** 3, ll, ll * l])
    if name == "jo_tanks":
        l, t, b = _L(kw["conc_norm"]), _A(kw["temperature_c"]), _A(kw["biomass"])
        return np.column_stack([l, l ** 2, l ** 3, t, t * l, np.log(b)])
    if name == "streams":
        l, p, ln = _L(kw["conc_norm"]), _A(kw["particle_um"]), _A(kw["length_bp"])
        return np.column_stack([l, l ** 2, l ** 3, np.log(p), np.log(ln), np.log(p) * l])
    if name in ("carp", "steelhead"):
        l02, l10, t = _L(kw["c02_norm"]), _L(kw["c10_norm"]), _A(kw["temp"])
        return np.column_stack([l02, l02 ** 2, l02 ** 3, l02 * l10, t * l02])
    raise ValueError(f"unknwosn dataset '{name}'. Choose from: {', '.join(NAMES)}")


def predict_age(name, **kw):
    model = joblib.load(os.path.join(MODEL_DIR, f"{name}_model.pkl"))
    sup = np.load(os.path.join(MODEL_DIR, f"{name}_support.npz"))
    X = _features(name, **kw)
    pred = np.clip(model.predict(X), 0, None)
    per_tree = np.clip(np.array([t.predict(X) for t in model.estimators_]), 0, None)
    lo, hi = np.percentile(per_tree, [10, 90], axis=0)
    Zq = (X - sup["mu"]) / sup["sd"]
    dist = np.array([np.sqrt(((sup["Z"] - z) ** 2).sum(axis=1)).min() for z in Zq])
    thr = float(sup["threshold"])
    return {"hours": pred, "spread_low": lo, "spread_high": hi, "out_of_coverage": dist > thr, "coverage_distance": dist, "coverage_threshold": thr}

def main():
    p = argparse.ArgumentParser(description="elapsed time since eDNA release from saved model")
    p.add_argument("dataset", choices=NAMES)
    p.add_argument("--conc-norm", type=float, help="series normalized concentration (dolphin/jo_tanks/streams)")
    p.add_argument("--length-bp", type=float, help="marker/molecule length, bp (dolphin/streams)")
    p.add_argument("--temperature-c", type=float, help="water temperature, C (jo_tanks)")
    p.add_argument("--biomass", type=float, help="fish wet weight, g (jo_tanks)")
    p.add_argument("--particle-um", type=float, help="particle size, um (streams)")
    p.add_argument("--c02-norm", type=float, help="normalized 0.2um concentration (carp/steelhead)")
    p.add_argument("--c10-norm", type=float, help="normalized 1.0um concentration (carp/steelhead)")
    p.add_argument("--temp", type=float, help="water temperature, C (carp/steelhead)")
    a = p.parse_args()

    need = {"dolphin": ["conc_norm", "length_bp"], "jo_tanks": ["conc_norm", "temperature_c", "biomass"], "streams": ["conc_norm", "particle_um", "length_bp"], "carp": ["c02_norm", "c10_norm", "temp"], "steelhead": ["c02_norm", "c10_norm", "temp"]}[a.dataset]
    kw = {}
    for k in need:
        v = getattr(a, k)
        if v is None:
            p.error(f"'{a.dataset}' needs --{k.replace('_', '-')}")
        kw[k] = v

    r = predict_age(a.dataset, **kw)
    print(f"{r['hours'][0]:.1f} hrs")
    print(f"{r['spread_low'][0]:.1f} - {r['spread_high'][0]:.1f} hrs")

if __name__ == "__main__":
    main()
