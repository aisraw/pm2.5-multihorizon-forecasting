import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

from src.data import load_clean, split, fit_scalers, scale_frame
from src.models import (make_windows, fit_xgb, build_lstm_attn, fit_net)

FEATS = ["pm25", "temp", "RH", "rain", "wind", "pressure", "wd_sin", "wd_cos"]
LOOKBACK = 24
SEED = 42
HORIZONS = [1, 3, 6]
N_BOOT = 1000
RNG = np.random.default_rng(0)
OUT = "results/bootstrap_ci.csv"


def scaled_frame(d, xs, ys):
    s = scale_frame(d, FEATS, xs)
    s["y_s"] = ys.transform(d[["pm25"]].values).ravel()
    return s


def predictions(h, raw, scaled, ys):
    raw_tr, raw_va, raw_te = raw
    tr, va, te = scaled

    Xtr, ytr = make_windows(raw_tr, FEATS, lookback=LOOKBACK, horizon=h, flat=True)
    Xva, yva = make_windows(raw_va, FEATS, lookback=LOOKBACK, horizon=h, flat=True)
    Xte, yte = make_windows(raw_te, FEATS, lookback=LOOKBACK, horizon=h, flat=True)
    p_xgb = fit_xgb(Xtr, ytr, Xva, yva, seed=SEED).predict(Xte)

    Ltr, lytr = make_windows(tr, FEATS, target="y_s", lookback=LOOKBACK, horizon=h, flat=False)
    Lva, lyva = make_windows(va, FEATS, target="y_s", lookback=LOOKBACK, horizon=h, flat=False)
    Lte, _ = make_windows(te, FEATS, target="y_s", lookback=LOOKBACK, horizon=h, flat=False)
    tf.keras.backend.clear_session()
    net = fit_net(build_lstm_attn(LOOKBACK, len(FEATS)), Ltr, lytr, Lva, lyva, seed=SEED)
    p_lstm = np.clip(ys.inverse_transform(net.predict(Lte, verbose=0).reshape(-1, 1)).ravel(), 0, None)

    oof = pd.read_csv(f"results/oof_{h}h.csv")
    ws = np.linspace(0, 1, 101)
    maes = [mean_absolute_error(oof["y"], w * oof["p_xgb"] + (1 - w) * oof["p_lstm"]) for w in ws]
    w_best = float(ws[int(np.argmin(maes))])
    p_blend = w_best * p_xgb + (1 - w_best) * p_lstm

    meta = Ridge(alpha=1.0).fit(oof[["p_xgb", "p_lstm"]].values, oof["y"].values)
    p_ridge = meta.predict(np.column_stack([p_xgb, p_lstm]))

    return yte, p_xgb, p_blend, p_ridge, w_best


def bootstrap_diff(y, p_a, p_b, n=N_BOOT):
    """MAE(a) - MAE(b) per resample of test windows. Negative = a better."""
    n_obs = len(y)
    diffs = np.empty(n)
    for i in range(n):
        idx = RNG.integers(0, n_obs, n_obs)
        diffs[i] = (np.abs(y[idx] - p_a[idx]).mean()
                    - np.abs(y[idx] - p_b[idx]).mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return diffs.mean(), lo, hi, (diffs < 0).mean()


def main(path="data/archive__1_.zip"):
    df = load_clean(path)
    raw = split(df)
    xs, ys = fit_scalers(raw[0], FEATS)
    scaled = tuple(scaled_frame(d, xs, ys) for d in raw)

    rows = []
    for h in HORIZONS:
        print(f"--- horizon {h}h ---", flush=True)
        y, p_xgb, p_blend, p_ridge, w = predictions(h, raw, scaled, ys)

        for name, p in [("Blend", p_blend), ("Ridge", p_ridge)]:
            mean_d, lo, hi, p_better = bootstrap_diff(y, p, p_xgb)
            sig = "YES" if hi < 0 else ("NO (CI crosses 0)" if lo < 0 else "XGB better")
            rows.append({"h": h, "comparison": f"{name} - XGBoost",
                         "mean_diff": round(mean_d, 4),
                         "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                         "P(diff<0)": round(p_better, 3),
                         "improvement_significant": sig,
                         "w_blend": round(w, 2) if name == "Blend" else None})
            print(f"h={h} {name}-XGB: mean={mean_d:.4f} CI=[{lo:.4f}, {hi:.4f}] -> {sig}",
                  flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print("\n", out.to_string(index=False))


if __name__ == "__main__":
    main()