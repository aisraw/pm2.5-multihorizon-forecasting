import numpy as np
import pandas as pd

from src.data import load_clean, split, fit_scalers
from src.hybrid_core import predictions, scaled_frame

FEATS = ["pm25", "temp", "RH", "rain", "wind", "pressure", "wd_sin", "wd_cos"]
HORIZONS = [1, 3, 6]
OUT_LONG = "results/per_station_mae.csv"
OUT_WIN = "results/per_station_winners.csv"


def station_arrays(d):
    """Return station labels aligned with raw test frame windows."""
    return d["station"].values


def main(path="data/archive__1_.zip"):
    df = load_clean(path)
    raw = split(df)
    xs, ys = fit_scalers(raw[0], FEATS)
    scaled = tuple(scaled_frame(d, xs, ys) for d in raw)

    rows = []
    for h in HORIZONS:
        print(f"--- horizon {h}h ---", flush=True)
        out_d = predictions(h, raw, scaled, ys)
        y = out_d["y"]
        preds = {
            "XGBoost": out_d["p_xgb"],
            "LSTM+Attn": out_d["p_lstm"],
            "Blend": out_d["p_blend"],
            "Ridge stack": out_d["p_ridge"],
            "Persistence": out_d["pp"],
        }

        # per-window station labels, aligned to the test windows
        te_raw = raw[2]
        stations = te_raw["station"].unique()
        win_station = np.concatenate([
            np.repeat(s, len(te_raw[te_raw["station"] == s]) - h)
            for s in stations
        ])[:len(y)]

        for st in stations:
            m = (win_station == st)
            for name, p in preds.items():
                mae = np.mean(np.abs(y[m] - p[m]))
                rows.append({"station": st, "h": h, "model": name, "MAE": mae})

    long = pd.DataFrame(rows)
    long.to_csv(OUT_LONG, index=False)

    # winner per (station, h)
    winners = []
    for (st, h), g in long.groupby(["station", "h"]):
        best = g.loc[g["MAE"].idxmin()]
        winners.append({"station": st, "h": h, "best_model": best["model"],
                        "best_MAE": round(best["MAE"], 3)})
    win_df = pd.DataFrame(winners)
    win_df.to_csv(OUT_WIN, index=False)

    print("\nPer-station MAE:")
    piv = long.pivot_table(index=["station", "h"], columns="model", values="MAE").round(3)
    print(piv.to_string())
    print("\nWinners per station x horizon:")
    print(win_df.to_string(index=False))
    print("\nBlend win count:", int((win_df["best_model"] == "Blend").sum()),
          "of", len(win_df))


if __name__ == "__main__":
    main()