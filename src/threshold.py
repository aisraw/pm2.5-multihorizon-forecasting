import numpy as np
import pandas as pd

from src.data import load_clean, split, fit_scalers
from src.hybrid_core import predictions, scaled_frame

FEATS = ["pm25", "temp", "RH", "rain", "wind", "pressure", "wd_sin", "wd_cos"]
HORIZONS = [1, 3, 6]
THRESHOLD = 55.0  # unhealthy level, µg/m³
OUT = "results/threshold_metrics.csv"


def clf_metrics(y_true, y_pred):
    t = y_true >= THRESHOLD
    p = y_pred >= THRESHOLD
    tp = int(np.sum(t & p))
    fp = int(np.sum(~t & p))
    fn = int(np.sum(t & ~p))
    tn = int(np.sum(~t & ~p))
    prec = tp / (tp + fp) if (tp + fp) else np.nan
    rec = tp / (tp + fn) if (tp + fn) else np.nan
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) and not np.isnan(prec) else np.nan
    return dict(positives=int(t.sum()), precision=prec, recall=rec, F1=f1, TP=tp, FP=fp, FN=fn, TN=tn)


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
        for name, p in preds.items():
            m = clf_metrics(y, p)
            m.update({"h": h, "model": name, "threshold": THRESHOLD})
            rows.append(m)

    out = pd.DataFrame(rows)[["h", "model", "threshold", "positives", "precision", "recall", "F1", "TP", "FP", "FN", "TN"]]
    out.to_csv(OUT, index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()