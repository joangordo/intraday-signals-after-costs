"""Load config.yaml and apply the quick and synthetic presets."""
from copy import deepcopy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def merge(base, extra):
    out = deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path=None, quick=False, synthetic=False, overrides=None):
    """quick=True: coarser settings for a fast end-to-end check.
    synthetic=True: simulated minute data instead of Alpaca (no API key needed).
    Neither kind of run is ever published to the README."""
    with open(Path(path) if path else ROOT / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if quick:
        coarse = [1, 2, 3, 5, 7, 10, 15, 20, 30, 45, 60, 90, 120]
        cfg = merge(cfg, {"models": {"refit_months": 12, "gbm_iterations": 60},
                          "stats": {"placebo_draws": 200, "bootstrap_reps": 300},
                          "flex": {"lookbacks": coarse, "holdings": coarse, "spa_reps": 200,
                                   "learn_horizons": [1, 5, 15, 60], "refit_months": 12,
                                   "gbm_iterations": 40, "max_train_rows": 40000},
                          "cross": {"synthetic_stocks": 20, "start": "2019-01-01", "forecast_start": "2020-01-01",
                                    "pooled_sizes": [5, 10, 20], "max_train_rows": 300000, "gbm_iterations": 40,
                                    "portfolio_k": 2}})
    cfg["quick"], cfg["synthetic"] = bool(quick), bool(synthetic)
    suffix = ("_synthetic" if synthetic else "") + ("_quick" if quick else "")
    cfg["output_dir"] = cfg["output_dir"] + suffix
    return merge(cfg, overrides or {})
