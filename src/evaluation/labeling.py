from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

# Resolve absolute path relative to this file: src/evaluation/labeling.py
# → go up 3 levels to project root → data/labels
LABEL_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "labels"
LABEL_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class LabelRecord:
    labeled_at_utc: str
    profile_name: str
    profile_location: str
    time_horizon: str
    event_name: str
    event_date: str
    event_location: str
    sport: str
    league: str
    label: int  # 2=great, 1=ok, 0=bad
    notes: str
    features_json: str


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def label_to_int(label_text: str) -> Optional[int]:
    mapping = {"Great": 2, "OK": 1, "Bad": 0}
    return mapping.get(label_text)


def get_labels_path() -> Path:
    """Return the absolute path to the labels CSV file."""
    return LABEL_DIR / "real_event_labels.csv"


def ensure_label_store(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        df = pd.DataFrame(
            columns=[
                "labeled_at_utc",
                "profile_name",
                "profile_location",
                "time_horizon",
                "event_name",
                "event_date",
                "event_location",
                "sport",
                "league",
                "label",
                "notes",
                "features_json",
            ]
        )
        df.to_csv(path, index=False)


def append_labels(
    *,
    labels_csv_path: str | os.PathLike = None,
    profile: Dict,
    time_horizon: str,
    events_df: pd.DataFrame,
    label_map: Dict[str, int],
    notes_map: Optional[Dict[str, str]] = None,
) -> int:
    """
    Append labeled rows to a CSV.

    label_map key: event_key (constructed in Streamlit) -> int label
    notes_map key: event_key -> free text
    """
    if labels_csv_path is None:
        labels_csv_path = get_labels_path()

    labels_path = Path(labels_csv_path)
    ensure_label_store(labels_path)

    if events_df is None or events_df.empty:
        return 0

    notes_map = notes_map or {}
    records = []

    for _, row in events_df.iterrows():
        event_key = _event_key(row)
        if event_key not in label_map:
            continue

        label_int = label_map[event_key]
        if label_int is None:
            continue

        features = _extract_features(row)
        rec = LabelRecord(
            labeled_at_utc=_utc_now_iso(),
            profile_name=str(profile.get("name", "")),
            profile_location=str(profile.get("location", "")),
            time_horizon=str(time_horizon),
            event_name=str(row.get("event_name", "")),
            event_date=str(row.get("date", "")),
            event_location=str(row.get("location", "")),
            sport=str(row.get("sport", "")),
            league=str(row.get("league", "")),
            label=int(label_int),
            notes=str(notes_map.get(event_key, "")),
            features_json=json.dumps(features, ensure_ascii=False),
        )
        records.append(asdict(rec))

    if not records:
        return 0

    pd.DataFrame.from_records(records).to_csv(
        labels_path, mode="a", header=False, index=False
    )
    return len(records)


def _event_key(row: pd.Series) -> str:
    name = str(row.get("event_name", "")).strip()
    date_s = str(row.get("date", "")).strip()
    loc = str(row.get("location", "")).strip()
    return f"{name}|{date_s}|{loc}"


def _extract_features(row: pd.Series) -> Dict:
    keep = [
        "similarity",
        "training_feasibility",
        "agent_confidence",
        "compatibility_score",
        "volume_score",
        "sport_match_score",
        "location_score",
        "difficulty_match_score",
        "reliability_score",
        "distance_fit_score",
        "goal_match_score",  # NEW
        "experience_diff_match",  # NEW
    ]
    out = {}
    for k in keep:
        v = row.get(k, None)
        if isinstance(v, (float, int)):
            out[k] = float(v)
        elif v is None:
            out[k] = None
        else:
            try:
                out[k] = float(v)
            except Exception:
                out[k] = str(v)
    return out
