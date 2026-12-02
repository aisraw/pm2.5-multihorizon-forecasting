import numpy as np
import pandas as pd
from scipy import stats

from src.data import load_clean, split, fit_scalers
from src.hybrid_core import predictions, scaled_frame

FEATS = ["pm25", "temp", "RH", "rain", "wind", "pressure", "wd_sin", "wd_cos"]
HORIZONS = [1, 3, 6]
OUT = "results/dm_test.csv"


def dm_test(y, p_base, p_alt, h):
    """Diebold-Mariano with Newey-West HAC variance, absolute-error loss.
    Negative stat = alternative is better (lower loss)."""
    d = np.abs(y - p_alt) - np.abs(y - p_base)
    T = len(d)
    dbar = d.mean()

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
        out_d = predictions(h, raw, scaled, ys)
        y = out_d["y"]
        p_xgb = out_d["p_xgb"]

        for name, p in [("Blend", out_d["p_blend"]), ("Ridge", out_d["p_ridge"])]:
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