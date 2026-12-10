import os
import sys

os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

import numpy as np
import pandas as pd
import tensorflow as tf

tf.config.experimental.enable_op_determinism()
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(1)

from src.data import load_clean, fit_scalers, scale_frame
from src.models import make_windows, fit_xgb, build_lstm_attn, fit_net

FEATS = ["pm25", "temp", "RH", "rain", "wind", "pressure", "wd_sin", "wd_cos"]
LOOKBACK = 24
SEEDS = [42, 43, 44]

FOLDS = [
    ("2023-06-30 23:59", "2023-07-01", "2023-12-31 23:59"),
    ("2023-12-31 23:59", "2024-01-01", "2024-06-30 23:59"),
    ("2024-06-30 23:59", "2024-07-01", "2024-12-31 23:59"),
]


def sub(df, start=None, end=None):
    m = pd.Series(True, index=df.index)
    if start is not None:
        m &= df["timestamp"] >= pd.Timestamp(start)
    if end is not None:
        m &= df["timestamp"] <= pd.Timestamp(end)
    return df[m]


def main(horizon, path="data/archive__1_.zip"):
    df = load_clean(path)
    rows = []

    for train_end, pred_start, pred_end in FOLDS:
        tr = sub(df, end=train_end)
        pr = sub(df, start=pred_start, end=pred_end)
        cut = int(len(tr) * 0.9)
        tr_fit, tr_val = tr.iloc[:cut], tr.iloc[cut:]

        # ---- XGBoost: raw features, raw target, 3-seed average ----
        Xa, ya = make_windows(tr_fit, FEATS, lookback=LOOKBACK, horizon=horizon, flat=True)
        Xv, yv = make_windows(tr_val, FEATS, lookback=LOOKBACK, horizon=horizon, flat=True)
        Xp, yp = make_windows(pr, FEATS, lookback=LOOKBACK, horizon=horizon, flat=True)
        xgb_preds = [fit_xgb(Xa, ya, Xv, yv, seed=s).predict(Xp) for s in SEEDS]
        p_xgb = np.mean(xgb_preds, axis=0)

        # ---- LSTM+Attn: scaled features and target, 3-seed average ----
        xs, ys = fit_scalers(tr_fit, FEATS)

        def scaled(d):
            s = scale_frame(d, FEATS, xs)
            s["y_s"] = ys.transform(d[["pm25"]].values).ravel()
            return s

        tr_s, tv_s, pr_s = scaled(tr_fit), scaled(tr_val), scaled(pr)
        La, lya = make_windows(tr_s, FEATS, target="y_s", lookback=LOOKBACK,
                               horizon=horizon, flat=False)
        Lv, lyv = make_windows(tv_s, FEATS, target="y_s", lookback=LOOKBACK,
                               horizon=horizon, flat=False)
        Lp, lyp = make_windows(pr_s, FEATS, target="y_s", lookback=LOOKBACK,
                               horizon=horizon, flat=False)

        seed_preds = []
        for seed in SEEDS:
            tf.keras.backend.clear_session()
            net = fit_net(build_lstm_attn(LOOKBACK, len(FEATS)),
                          La, lya, Lv, lyv, seed=seed)
            p_s = net.predict(Lp, verbose=0).ravel()
            p_raw = ys.inverse_transform(p_s.reshape(-1, 1)).ravel()
            seed_preds.append(np.clip(p_raw, 0, None))
            print(f"h={horizon} fold {train_end} seed {seed} done", flush=True)

        p_lstm = np.mean(seed_preds, axis=0)

        assert np.allclose(yp, ys.inverse_transform(lyp.reshape(-1, 1)).ravel(), atol=1e-3), \
            "target mismatch between XGB and LSTM windows"

        for i in range(len(yp)):
            rows.append({"fold_end": train_end, "y": yp[i],
                         "p_xgb": p_xgb[i], "p_lstm": p_lstm[i]})
        print(f"h={horizon} done fold ending {train_end}: {len(yp)} rows", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(f"results/oof_{horizon}h.csv", index=False)
    print(out.describe().round(3).to_string())


if __name__ == "__main__":
    h = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    main(h)