"""Reconcile the H011-R1 public summaries. No training or network access."""
import csv
import math
from pathlib import Path
from statistics import fmean

DATA = Path(__file__).parent / "evidence"
ASSETS = ("BTC", "ETH")
HORIZONS = ("H1", "H4")
STARTS = ("2023-07-01", "2024-01-01", "2024-07-01",
          "2025-01-01", "2025-07-01", "2026-01-01")


def qlike(actual, forecast):
    """Positive variances only, for an illustrative single observation."""
    if min(actual, forecast) <= 0 or not all(map(math.isfinite, (actual, forecast))):
        raise ValueError("expected positive finite variances")
    ratio = actual / forecast
    return ratio - math.log(ratio) - 1


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def indexed(path, keys, expected):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {tuple(row[k] for k in keys): row for row in rows}
    require(len(result) == len(rows) and set(result) == expected, f"unexpected keys: {path.name}")
    for row in rows:
        for k in ("n", "train_n", "evaluation_n", "calibration_n"):
            if k in row:
                require(int(row[k]) > 0, f"invalid {k}")
        for k in ("har", "hgb", "ridge"):
            if k in row:
                v = float(row[k])
                require(math.isfinite(v) and v >= 0, f"invalid {k} loss")
    return result


def verify(folder=DATA):
    parts = indexed(folder / "folds.csv", ("asset", "test_start"),
                    {(a, s) for a in ASSETS for s in STARTS})
    folds = indexed(folder / "fold-loss.csv", ("asset", "horizon", "test_start"),
                    {(a, h, s) for a in ASSETS for h in HORIZONS for s in STARTS})
    scores = indexed(folder / "loss.csv", ("asset", "horizon"),
                     {(a, h) for a in ASSETS for h in HORIZONS})
    output = {}
    for h in HORIZONS:
        for a in ASSETS:
            rows = [folds[a, h, s] for s in STARTS]
            weights = [int(parts[a, s]["evaluation_n"]) for s in STARTS]
            require(weights == [int(r["n"]) for r in rows], "fold sample mismatch")
            require(sum(weights) == int(scores[a, h]["n"]) == 6576, "asset sample mismatch")
            # Only HAR and HGB include per-fold data. Ridge is aggregate-only.
            for key in ("har", "hgb"):
                pooled = fmean([float(row[key]) for row in rows], weights=weights)
                require(math.isclose(pooled, float(scores[a, h][key]), abs_tol=1e-12),
                        f"pooled loss mismatch: {a} {h} {key}")
        weights = [int(scores[a, h]["n"]) for a in ASSETS]
        out = {k: fmean([float(scores[a, h][k]) for a in ASSETS], weights=weights)
               for k in ("har", "hgb", "ridge")}
        require(out["har"] > 0, "zero baseline")
        out["n"] = sum(weights)
        out["reduction"] = 100 * (1 - out["ridge"] / out["har"])
        output[h] = out
    return output


if __name__ == "__main__":
    for horizon, result in verify().items():
        print(horizon, "n={n} HAR={har:.6f} HGB={hgb:.6f} Ridge={ridge:.6f} "
              "loss reduction vs HAR={reduction:.4f}%".format(**result))
