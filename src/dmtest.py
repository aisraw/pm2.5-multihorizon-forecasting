import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import stats
from sklearn.linear_model import Ridge

from src.data import load_clean, split, fit_scalers, scale_frame
from src.models import make_windows, fit_xgb, build_lstm_attn, fit_net

FEATS = ["pm25", "temp", "RH", "rain", "wind", "pressure", "wd_sin", "wd_cos"]
LOOKBACK = 24
SEED = 42
HORIZONS = [1, 3, 6]
OUT = "results/dm_test.csv"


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
    maes = [np.mean(np.abs(oof["y"] - (w * oof["p_xgb"] + (1 - w) * oof["p_lstm"]))) for w in ws]
    w_best = float(ws[int(np.argmin(maes))])
    p_blend = w_best * p_xgb + (1 - w_best) * p_lstm

    meta = Ridge(alpha=1.0).fit(oof[["p_xgb", "p_lstm"]].values, oof["y"].values)
    p_ridge = meta.predict(np.column_stack([p_xgb, p_lstm]))

    return yte, p_xgb, p_blend, p_ridge, w_best


def dm_test(y, p_base, p_alt, h):
    """Diebold-Mariano with Newey-West HAC variance, absolute-error loss.
    Negative stat = alternative is better (lower loss)."""
    d = np.abs(y - p_alt) - np.abs(y - p_base)
    T = len(d)
    dbar = d.mean()

    # Newey-West long-run variance, lag = h-1 (h-step-ahead overlap)
    L = max(h - 1, 0)
    gamma0 = np.sum((d - dbar) ** 2) / T
    lrv = gamma0
    for k in range(1, L + 1):
        w = 1 - k / (L + 1)
        gk = np.sum((d[k:] - dbar) * (d[:-k] - dbar)) / T
        lrv += 2 * w * gk

    var_dbar = lrv / T
    dm_stat = dbar / np.sqrt(var_dbar)
    p_two = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
    return dm_stat, p_two, dbar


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
            stat, p_val, dbar = dm_test(y, p_xgb, p, h)
            verdict = ("alt better" if stat < 0 and p_val < 0.05
                       else "XGB better" if stat > 0 and p_val < 0.05
                       else "no sig diff")
            rows.append({"h": h, "comparison": f"{name} vs XGBoost",
                         "mean_loss_diff": round(dbar, 4),
                         "DM_stat": round(stat, 3), "p_value": round(p_val, 4),
                         "verdict": verdict})
            print(f"h={h} {name}-XGB: DM={stat:.3f} p={p_val:.4f} -> {verdict}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print("\n", out.to_string(index=False))


if __name__ == "__main__":
    main()