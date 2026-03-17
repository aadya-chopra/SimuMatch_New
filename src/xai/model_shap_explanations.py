from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb  # type: ignore
except Exception:  # pragma: no cover
    lgb = None

try:
    import shap  # type: ignore
except Exception:  # pragma: no cover
    shap = None


DEFAULT_MODEL_PATH = Path("models/real_event_ranker.txt")


@lru_cache(maxsize=1)
def _load_booster(model_path: str) -> Optional["lgb.Booster"]:
    if lgb is None:
        return None
    path = Path(model_path)
    if not path.exists():
        return None
    try:
        return lgb.Booster(model_file=str(path))
    except Exception:
        return None


def shap_explanations(
    events_df: pd.DataFrame,
    feature_cols: List[str],
    *,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    top_n: int = 3,
) -> pd.Series:
    """
    Returns a human-readable explanation per row based on SHAP feature attributions.
    If LightGBM/SHAP/model are unavailable, returns empty strings.
    """
    if events_df is None or events_df.empty:
        return pd.Series([], dtype="object")

    booster = _load_booster(str(model_path))
    if booster is None or shap is None:
        return pd.Series([""] * len(events_df), index=events_df.index, dtype="object")

    X = events_df.copy()
    for c in feature_cols:
        if c not in X.columns:
            X[c] = np.nan
    X = X[feature_cols].astype(float)

    # Fill NaNs with per-column median (safe for inference)
    for c in feature_cols:
        if X[c].isna().all():
            X[c] = 0.5
        else:
            med = float(X[c].median(skipna=True))
            X[c] = X[c].fillna(med)

    try:
        explainer = shap.TreeExplainer(booster)
        shap_vals = explainer.shap_values(X)
        # shap_vals: (n_rows, n_features)
        shap_arr = np.asarray(shap_vals, dtype=float)
    except Exception:
        return pd.Series([""] * len(events_df), index=events_df.index, dtype="object")

    out = []
    for i in range(shap_arr.shape[0]):
        contribs = shap_arr[i]
        # pick strongest absolute contributions
        idx = np.argsort(np.abs(contribs))[::-1][:top_n]
        parts = []
        for j in idx:
            feat = feature_cols[int(j)]
            val = float(contribs[int(j)])
            direction = "↑" if val >= 0 else "↓"
            parts.append(f"{feat} {direction} ({val:+.3f})")
        out.append(" | ".join(parts))

    return pd.Series(out, index=events_df.index, dtype="object")

