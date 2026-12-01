import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

from src.data import fit_scalers, scale_frame
from src.models import make_windows, fit_xgb, build_lstm_attn, fit_net, persistence_predict

FEATS = ["pm25", "temp", "RH", "rain", "wind", "pressure", "wd_sin", "wd_cos"]
LOOKBACK = 24
SEEDS = [42, 43, 44]


def scaled_frame(d, xs, ys):
    s = scale_frame(d, FEATS, xs)
    s["y_s"] = ys.transform(d[["pm25"]].values).ravel()
    return s


def predictions(h, raw, scaled, ys):
    """Same protocol as src/hybrid.py: XGB seed 42, LSTM+Attn mean of 3 seeds,
    blend and ridge fitted on OOF. Returns test truth and all model predictions."""
    raw_tr, raw_va, raw_te = raw
    tr, va, te = scaled

    Xtr, ytr = make_windows(raw_tr, FEATS, lookback=LOOKBACK, horizon=h, flat=True)
    Xva, yva = make_windows(raw_va, FEATS, lookback=LOOKBACK, horizon=h, flat=True)
    Xte, yte = make_windows(raw_te, FEATS, lookback=LOOKBACK, horizon=h, flat=True)
    p_xgb = fit_xgb(Xtr, ytr, Xva, yva, seed=42).predict(Xte)

    Ltr, lytr = make_windows(tr, FEATS, target="y_s", lookback=LOOKBACK, horizon=h, flat=False)
    Lva, lyva = make_windows(va, FEATS, target="y_s", lookback=LOOKBACK, horizon=h, flat=False)
    Lte, _ = make_windows(te, FEATS, target="y_s", lookback=LOOKBACK, horizon=h, flat=False)

    seed_preds = []
    for seed in SEEDS:
        tf.keras.backend.clear_session()
        net = fit_net(build_lstm_attn(LOOKBACK, len(FEATS)),
                      Ltr, lytr, Lva, lyva, seed=seed)
        p_raw = ys.inverse_transform(net.predict(Lte, verbose=0).reshape(-1, 1)).ravel()
        seed_preds.append(np.clip(p_raw, 0, None))
    p_lstm = np.mean(seed_preds, axis=0)

    pp, pt = persistence_predict(raw_te, LOOKBACK, h)

    oof = pd.read_csv(f"results/oof_{h}h.csv")
    y_oof = oof["y"].values
    ws = np.linspace(0, 1, 101)
    maes = [mean_absolute_error(y_oof, w * oof["p_xgb"] + (1 - w) * oof["p_lstm"])
            for w in ws]
    w_best = float(ws[int(np.argmin(maes))])
    p_blend = w_best * p_xgb + (1 - w_best) * p_lstm

    meta = Ridge(alpha=1.0).fit(oof[["p_xgb", "p_lstm"]].values, y_oof)
    p_ridge = meta.predict(np.column_stack([p_xgb, p_lstm]))

    return {"y": yte, "pt": pt, "pp": pp, "p_xgb": p_xgb,
            "p_lstm": p_lstm, "p_blend": p_blend, "p_ridge": p_ridge,
            "w_best": w_best}