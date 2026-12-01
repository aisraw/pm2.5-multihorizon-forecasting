import numpy as np
import pandas as pd

from src.data import load_clean, split, fit_scalers
from src.hybrid_core import predictions, scaled_frame

FEATS = ["pm25", "temp", "RH", "rain", "wind", "pressure", "wd_sin", "wd_cos"]
HORIZONS = [1, 3, 6]
N_BOOT = 1000
RNG = np.random.default_rng(0)
OUT = "results/bootstrap_ci.csv"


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
        out_d = predictions(h, raw, scaled, ys)
        y = out_d["y"]
        p_xgb = out_d["p_xgb"]
        w = out_d["w_best"]

        for name, p in [("Blend", out_d["p_blend"]), ("Ridge", out_d["p_ridge"])]:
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