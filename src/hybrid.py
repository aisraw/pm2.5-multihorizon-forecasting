import sys

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data import load_clean, split, fit_scalers, scale_frame
from src.models import (make_windows, fit_xgb, build_lstm_attn, fit_net,
                        persistence_predict)

FEATS = ["pm25", "temp", "RH", "rain", "wind", "pressure", "wd_sin", "wd_cos"]
LOOKBACK = 24
SEED = 42
HORIZONS = [1, 3, 6]
OUT = "results/hybrid_results.csv"


def score(y, p):
    return (mean_absolute_error(y, p),
            mean_squared_error(y, p) ** 0.5,
            r2_score(y, p))


def scaled_frame(d, xs, ys):
    """Scaled features plus scaled target. Target is taken from RAW d, before scaling."""
    s = scale_frame(d, FEATS, xs)
    s["y_s"] = ys.transform(d[["pm25"]].values).ravel()
    return s


def run_horizon(h, raw, scaled, ys):
    tr, va, te = raw
    tr_s, va_s, te_s = scaled

    # XGBoost: raw features, raw target (same as oof.py)
    Xtr, ytr = make_windows(tr, FEATS, lookback=LOOKBACK, horizon=h, flat=True)
    Xva, yva = make_windows(va, FEATS, lookback=LOOKBACK, horizon=h, flat=True)
    Xte, yte = make_windows(te, FEATS, lookback=LOOKBACK, horizon=h, flat=True)
    p_xgb = fit_xgb(Xtr, ytr, Xva, yva, seed=SEED).predict(Xte)

    # LSTM+Attn: scaled features, scaled target, inverse-transform to ug/m3 (same as oof.py)
    Ltr, lytr = make_windows(tr_s, FEATS, target="y_s", lookback=LOOKBACK,
                             horizon=h, flat=False)
    Lva, lyva = make_windows(va_s, FEATS, target="y_s", lookback=LOOKBACK,
                             horizon=h, flat=False)
    Lte, _ = make_windows(te_s, FEATS, target="y_s", lookback=LOOKBACK,
                          horizon=h, flat=False)
    tf.keras.backend.clear_session()
    net = fit_net(build_lstm_attn(LOOKBACK, len(FEATS)),
                  Ltr, lytr, Lva, lyva, seed=SEED)
    p_lstm = ys.inverse_transform(net.predict(Lte, verbose=0).reshape(-1, 1)).ravel()
    p_lstm = np.clip(p_lstm, 0, None)

    # persistence on RAW test data, so truth and metrics are in ug/m3
    pp, pt = persistence_predict(te, LOOKBACK, h)
    assert np.allclose(yte, pt), "raw test truth mismatch between XGB windows and persistence"
    assert len(p_xgb) == len(p_lstm) == len(pp), "window count mismatch"

    # blend and ridge stack, fit on OOF (train period only)
    oof = pd.read_csv(f"results/oof_{h}h.csv")
    y_oof = oof["y"].values
    ws = np.linspace(0, 1, 101)
    maes = [mean_absolute_error(y_oof, w * oof["p_xgb"] + (1 - w) * oof["p_lstm"])
            for w in ws]
    w_best = float(ws[int(np.argmin(maes))])
    p_blend = w_best * p_xgb + (1 - w_best) * p_lstm

    meta = Ridge(alpha=1.0).fit(oof[["p_xgb", "p_lstm"]].values, y_oof)
    p_stack = meta.predict(np.column_stack([p_xgb, p_lstm]))

    rows = []
    for name, p, y in [("XGBoost", p_xgb, yte),
                       ("LSTM+Attn", p_lstm, yte),
                       (f"Blend (w_xgb={w_best:.2f})", p_blend, yte),
                       ("Ridge stack", p_stack, yte),
                       ("Persistence", pp, pt)]:
        mae, rmse, r2 = score(y, p)
        rows.append({"h": h, "model": name, "MAE": mae, "RMSE": rmse, "R2": r2,
                     "ridge_coef_xgb": meta.coef_[0] if name == "Ridge stack" else None,
                     "ridge_coef_lstm": meta.coef_[1] if name == "Ridge stack" else None})
    return rows


def check(raw, scaled, ys):
    """Quick sanity checks. Run with: python -m src.hybrid check"""
    tr = raw[0]
    s_tr = scaled[0]
    feat_vals = s_tr[FEATS].values
    assert feat_vals.min() >= -1e-9 and feat_vals.max() <= 1 + 1e-9, \
        "train features not in [0,1]"
    assert abs(s_tr["y_s"].min()) < 1e-9 and abs(s_tr["y_s"].max() - 1) < 1e-9, \
        "train y_s not in [0,1]"
    back = ys.inverse_transform(s_tr[["y_s"]].values).ravel()
    assert np.allclose(back, tr["pm25"].values, atol=1e-6), "inverse transform failed"
    print("sanity checks passed")


def main(path="data/archive__1_.zip"):
    df = load_clean(path)
    raw = split(df)
    xs, ys = fit_scalers(raw[0], FEATS)
    scaled = tuple(scaled_frame(d, xs, ys) for d in raw)

    if len(sys.argv) > 1 and sys.argv[1] == "check":
        check(raw, scaled, ys)
        return

    all_rows = []
    for h in HORIZONS:
        print(f"--- horizon {h}h ---", flush=True)
        all_rows += run_horizon(h, raw, scaled, ys)

    out = pd.DataFrame(all_rows)
    out.to_csv(OUT, index=False)
    print(out[["h", "model", "MAE", "RMSE", "R2"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()