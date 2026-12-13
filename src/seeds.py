import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data import load_clean, split, fit_scalers, scale_frame
from src.models import (make_windows, build_lstm, build_lstm_attn,
                        build_lstm_transformer, fit_net)

FEATS = ["pm25", "temp", "RH", "rain", "wind", "pressure", "wd_sin", "wd_cos"]
LOOKBACK = 24
HORIZONS = [1, 3, 6]
SEEDS = [42, 43, 44, 45, 46]
ARCH = {"LSTM": build_lstm, "LSTM+Attn": build_lstm_attn,
        "LSTM+Transformer": build_lstm_transformer}
OUT = "results/deep_scaled_seeds.csv"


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
        Lte, _ = make_windows(te, FEATS, target="y_s", lookback=LOOKBACK,
                              horizon=h, flat=False)
        _, y_raw = make_windows(raw_te, FEATS, lookback=LOOKBACK,
                                horizon=h, flat=True)

        for name, builder in ARCH.items():
            for seed in SEEDS:
                tf.keras.backend.clear_session()
                net = fit_net(builder(LOOKBACK, len(FEATS)),
                              Ltr, lytr, Lva, lyva, seed=seed)
                p = ys.inverse_transform(
                    net.predict(Lte, verbose=0).reshape(-1, 1)).ravel()
                p = np.clip(p, 0, None)
                rows.append({"h": h, "model": name, "seed": seed,
                             "MAE": mean_absolute_error(y_raw, p),
                             "RMSE": mean_squared_error(y_raw, p) ** 0.5,
                             "R2": r2_score(y_raw, p)})
                print(f"h={h} {name} seed={seed} MAE={rows[-1]['MAE']:.3f}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    summ = out.groupby(["h", "model"]).agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
        R2_mean=("R2", "mean"), R2_std=("R2", "std")).round(3)
    print("\n", summ.to_string())


if __name__ == "__main__":
    main()