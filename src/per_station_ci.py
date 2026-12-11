import numpy as np
import pandas as pd

from src.data import load_clean, split, fit_scalers
from src.hybrid_core import predictions, scaled_frame

FEATS = ["pm25", "temp", "RH", "rain", "wind", "pressure", "wd_sin", "wd_cos"]
HORIZONS = [1, 3, 6]
N_BOOT = 1000
RNG = np.random.default_rng(0)
OUT = "results/per_station_ci.csv"


def boot_diff(y, p_a, p_b, n=N_BOOT):
    """MAE(a) - MAE(b) per resample. Negative = a better."""
    n_obs = len(y)
    diffs = np.empty(n)
    for i in range(n):
        idx = RNG.integers(0, n_obs, n_obs)
        diffs[i] = (np.abs(y[idx] - p_a[idx]).mean()
                    - np.abs(y[idx] - p_b[idx]).mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return diffs.mean(), lo, hi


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

        te_raw = raw[2]
        stations = te_raw["station"].unique()
        win_station = np.concatenate([
            np.repeat(s, len(te_raw[te_raw["station"] == s]) - h)
            for s in stations
        ])[:len(y)]

        for st in stations:
            m = (win_station == st)
            y_s = y[m]
            for name, p in [("Blend", out_d["p_blend"]), ("Ridge stack", out_d["p_ridge"])]:
                mean_d, lo, hi = boot_diff(y_s, p[m], p_xgb[m])
                sig = "YES" if hi < 0 else ("NO" if lo < 0 else "XGB better")
                rows.append({"station": st, "h": h,
                             "comparison": f"{name} - XGBoost",
                             "mean_diff": round(mean_d, 4),
                             "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                             "significant": sig})
                print(f"{st} h={h} {name}-XGB: {mean_d:.4f} CI=[{lo:.4f}, {hi:.4f}] -> {sig}",
                      flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print("\n", out.to_string(index=False))

    print("\nSignificant (Blend vs XGBoost):",
          int(((out["comparison"] == "Blend - XGBoost") & (out["significant"] == "YES")).sum()),
          "of", int((out["comparison"] == "Blend - XGBoost").sum()))
    print("Significant (Ridge vs XGBoost):",
          int(((out["comparison"] == "Ridge stack - XGBoost") & (out["significant"] == "YES")).sum()),
          "of", int((out["comparison"] == "Ridge stack - XGBoost").sum()))


if __name__ == "__main__":
    main()