import numpy as np

def compute_accuracy(df):
    return (df["true_fit"] == df["predicted_fit"]).mean()


def compute_precision(df):
    tp = ((df["predicted_fit"] == 1) & (df["true_fit"] == 1)).sum()
    fp = ((df["predicted_fit"] == 1) & (df["true_fit"] == 0)).sum()
    return tp / (tp + fp + 1e-9)


def compute_agent_confidence(similarity, sport_match, training_feasibility, location_score):
    score = (
        0.4 * float(similarity) +
        0.3 * float(training_feasibility) +
        0.2 * float(sport_match) +
        0.1 * float(location_score)
    )

    # clamp safety
    score = max(0.0, min(1.0, score))

    return round(score, 3)   # ✅ returns 0–1 only


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Brier score for probabilistic predictions (lower is better).
    y_true: 0/1
    y_prob: probability in [0,1]
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    y_prob = np.clip(y_prob, 0.0, 1.0)
    if y_true.size == 0:
        return 0.0
    return float(np.mean((y_prob - y_true) ** 2))


def calibration_table(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10):
    """
    Returns a list of bins with:
    - bin_low, bin_high, count, avg_pred, frac_pos
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    y_prob = np.clip(y_prob, 0.0, 1.0)
    if y_true.size == 0:
        return []

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            rows.append(
                {
                    "bin_low": float(lo),
                    "bin_high": float(hi),
                    "count": 0,
                    "avg_pred": np.nan,
                    "frac_pos": np.nan,
                }
            )
            continue
        avg_pred = float(np.mean(y_prob[mask]))
        frac_pos = float(np.mean(y_true[mask]))
        rows.append(
            {
                "bin_low": float(lo),
                "bin_high": float(hi),
                "count": cnt,
                "avg_pred": avg_pred,
                "frac_pos": frac_pos,
            }
        )
    return rows




