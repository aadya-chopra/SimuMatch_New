from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RankingReport:
    n_rows: int
    n_queries: int
    label_counts: Dict[int, int]
    ndcg_at_5: float
    ndcg_at_10: float
    precision_at_5: float
    precision_at_10: float


def _dcg(rels: np.ndarray) -> float:
    if rels.size == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, rels.size + 2))
    return float(np.sum(rels * discounts))


def ndcg_at_k(labels: np.ndarray, scores: np.ndarray, k: int) -> float:
    """
    labels: relevance labels (0/1/2)
    scores: predicted ranking scores (higher = better)
    """
    if labels.size == 0:
        return 0.0
    order = np.argsort(scores)[::-1][:k]
    ranked_rels = labels[order].astype(float)
    dcg = _dcg(ranked_rels)

    ideal = np.sort(labels.astype(float))[::-1][:k]
    idcg = _dcg(ideal)
    return float(dcg / idcg) if idcg > 0 else 0.0


def precision_at_k(labels: np.ndarray, scores: np.ndarray, k: int, *, positive_threshold: int = 1) -> float:
    """
    positive_threshold=1 means OK/Great are positive (>=1).
    """
    if labels.size == 0:
        return 0.0
    order = np.argsort(scores)[::-1][:k]
    top = labels[order]
    return float(np.mean(top >= positive_threshold))


def evaluate_ranker(
    df: pd.DataFrame,
    *,
    query_col: str,
    label_col: str,
    score_col: str,
) -> RankingReport:
    if df is None or df.empty:
        return RankingReport(
            n_rows=0,
            n_queries=0,
            label_counts={},
            ndcg_at_5=0.0,
            ndcg_at_10=0.0,
            precision_at_5=0.0,
            precision_at_10=0.0,
        )

    work = df[[query_col, label_col, score_col]].dropna().copy()
    if work.empty:
        return RankingReport(
            n_rows=0,
            n_queries=0,
            label_counts={},
            ndcg_at_5=0.0,
            ndcg_at_10=0.0,
            precision_at_5=0.0,
            precision_at_10=0.0,
        )

    work[label_col] = work[label_col].astype(int)
    work[score_col] = work[score_col].astype(float)

    label_counts = work[label_col].value_counts().to_dict()

    ndcg5s: List[float] = []
    ndcg10s: List[float] = []
    p5s: List[float] = []
    p10s: List[float] = []

    for _, g in work.groupby(query_col, sort=False):
        labels = g[label_col].to_numpy()
        scores = g[score_col].to_numpy()
        ndcg5s.append(ndcg_at_k(labels, scores, 5))
        ndcg10s.append(ndcg_at_k(labels, scores, 10))
        p5s.append(precision_at_k(labels, scores, 5))
        p10s.append(precision_at_k(labels, scores, 10))

    return RankingReport(
        n_rows=int(len(work)),
        n_queries=int(work[query_col].nunique()),
        label_counts={int(k): int(v) for k, v in label_counts.items()},
        ndcg_at_5=float(np.mean(ndcg5s)) if ndcg5s else 0.0,
        ndcg_at_10=float(np.mean(ndcg10s)) if ndcg10s else 0.0,
        precision_at_5=float(np.mean(p5s)) if p5s else 0.0,
        precision_at_10=float(np.mean(p10s)) if p10s else 0.0,
    )

