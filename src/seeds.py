import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error

from src.data import load_clean, split, fit_scalers, scale_frame
from src.models import make_windows, build_lstm_attn, fit_net

FEATS = ["pm25", "temp", "RH", "rain", "wind", "pressure", "wd_sin", "wd_cos"]
LOOKBACK = 24
HORIZONS = [1, 3, 6]
SEEDS = [42, 43, 44]
OUT = "results/seed_variance.csv"


def scaled_frame(d, xs, ys):
    s = scale_frame(d, FEATS, xs)
    s["y_s"] = ys.transform(d[["pm25"]].values).ravel()
    return s


def main(path="data/archive__1_.zip"):
    df = load_clean(path)
    raw_tr, raw_va, raw_te = split(df)
    xs, ys = fit_scalers(raw_tr, FEATS)
    tr, va, te = (scaled_frame(d, xs, ys) for d in (raw_tr, raw_va, raw_te))

    rows = []
    for h in HORIZONS:
        Ltr, lytr = make_windows(tr, FEATS, target="y_s", lookback=LOOKBACK,
                                 horizon=h, flat=False)
        Lva, lyva = make_windows(va, FEATS, target="y_s", lookback=LOOKBACK,
                                 horizon=h, flat=False)
        Lte, lyte = make_windows(te, FEATS, target="y_s", lookback=LOOKBACK,
                                 horizon=h, flat=False)
        _, yte_raw = make_windows(raw_te, FEATS, lookback=LOOKBACK,
                                  horizon=h, flat=True)

        for seed in SEEDS:
            tf.keras.backend.clear_session()
            net = fit_net(build_lstm_attn(LOOKBACK, len(FEATS)),
                          Ltr, lytr, Lva, lyva, seed=seed)
            p = ys.inverse_transform(net.predict(Lte, verbose=0).reshape(-1, 1)).ravel()
            p = np.clip(p, 0, None)
            mae = mean_absolute_error(yte_raw, p)
            rows.append({"h": h, "seed": seed, "LSTM+Attn_MAE": mae})
            print(f"h={h} seed={seed} MAE={mae:.3f}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    summary = out.groupby("h")["LSTM+Attn_MAE"].agg(["mean", "std", "min", "max"]).round(3)
    print("\n", summary.to_string())


if __name__ == "__main__":
    main()