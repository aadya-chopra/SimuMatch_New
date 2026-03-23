# ─────────────────────────────────────────────────────────────────────────────
#  Training_Dashboard.py  |  SimuMatch – Training Analytics
#  A rich training analytics dashboard built from Strava activity data.
# ─────────────────────────────────────────────────────────────────────────────

import sys
from pathlib import Path

# ── Path setup ────────────────────────────────────────────────────────────────
# Resolves imports regardless of where Streamlit is launched from.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

STREAMLIT_ROOT = Path(__file__).resolve().parents[1]
if str(STREAMLIT_ROOT) not in sys.path:
    sys.path.insert(0, str(STREAMLIT_ROOT))

# ── Third-party imports ───────────────────────────────────────────────────────
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from utils.load_data import load_or_synthesise_strava, load_profile

# ─────────────────────────────────────────────────────────────────────────────
#  1. PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Training Dashboard",
    page_icon="📊",
    layout="wide",
)

# ─────────────────────────────────────────────────────────────────────────────
#  2. TITLE & DATA GUARD
# ─────────────────────────────────────────────────────────────────────────────
st.title("📊 Training Dashboard")

# Load profile first (needed for synthetic generation)
profile = load_profile()
if profile is not None:
    athlete_name = profile.get("name", "Athlete")
    st.markdown(f"**👤 Athlete:** {athlete_name}")

# Load Strava — real file if available, otherwise synthesise from profile
df_raw, is_synthetic = load_or_synthesise_strava(profile)

if df_raw is None or df_raw.empty:
    st.warning(
        "⚠️ No training data available. "
        "Please complete your **Athlete Profile** first so SimuMatch can estimate your activities."
    )
    st.stop()

if is_synthetic:
    st.info(
        "📊 **Estimated training data** — No Strava file was found, so this dashboard is built "
        "from your profile inputs (sport, experience, weekly hours, etc.). "
        "For accurate analytics, upload your real Strava CSV on the **Athlete Profile** page.",
        icon="ℹ️",
    )

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
#  3. DATA PROCESSING
# ─────────────────────────────────────────────────────────────────────────────
df = df_raw.copy()

# Parse start_date → UTC-aware then strip timezone to get a naive datetime
df["start_date"] = pd.to_datetime(
    df["start_date"], utc=True, errors="coerce"
).dt.tz_convert(None)

# ── Unit conversions ──────────────────────────────────────────────────────────
df["dist_km"] = pd.to_numeric(df["distance"], errors="coerce") / 1_000.0
df["duration_h"] = pd.to_numeric(df["moving_time"], errors="coerce") / 3_600.0
df["avg_speed_kmh"] = pd.to_numeric(df["average_speed"], errors="coerce") * 3.6

# Month label for time-series grouping  (e.g. "2025-07")
df["month_label"] = df["start_date"].dt.strftime("%Y-%m")

# Endurance subset — used for most distance/time KPIs
ENDURANCE_TYPES = ["Run", "Ride", "Swim"]
df_end = df[df["type"].isin(ENDURANCE_TYPES)].copy()

# Consistent sport colour palette used across all charts
SPORT_COLORS = {
    "Ride": "#4f8ef7",
    "Run": "#22c55e",
    "Swim": "#a855f7",
    "WeightTraining": "#f59e0b",
}
DEFAULT_COLOR = "#6b7280"

# ─────────────────────────────────────────────────────────────────────────────
#  4. KPI METRICS ROW
# ─────────────────────────────────────────────────────────────────────────────
total_activities = len(df)
total_dist_km = df_end["dist_km"].sum()
total_time_h = df_end["duration_h"].sum()
longest_km = df_end["dist_km"].max()

# Heart rate — may not be present for all athletes / activity types
hr_series = pd.to_numeric(df["average_heartrate"], errors="coerce").dropna()
avg_hr = hr_series.mean() if not hr_series.empty else None

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

kpi1.metric("🏅 Total Activities", f"{total_activities}")
kpi2.metric("📏 Total Distance", f"{total_dist_km:,.1f} km")
kpi3.metric("⏱️ Total Time", f"{total_time_h:,.1f} h")
kpi4.metric(
    "🚀 Longest Session",
    f"{longest_km:.1f} km" if pd.notna(longest_km) else "N/A",
)
kpi5.metric(
    "❤️ Avg Heart Rate",
    f"{avg_hr:.0f} bpm" if avg_hr is not None else "N/A",
)

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
#  5 & 6. CHARTS ROW — DONUT (left) + MONTHLY VOLUME (right)
# ─────────────────────────────────────────────────────────────────────────────
col_donut, col_bar = st.columns(2)

# ── 5. Sport Distribution — Donut Chart ───────────────────────────────────────
with col_donut:
    try:
        type_counts = df["type"].value_counts()
        labels = type_counts.index.tolist()
        sizes = type_counts.values.tolist()
        colors = [SPORT_COLORS.get(lbl, DEFAULT_COLOR) for lbl in labels]

        fig_donut, ax_donut = plt.subplots(figsize=(6, 5))

        wedges, texts, autotexts = ax_donut.pie(
            sizes,
            labels=labels,
            colors=colors,
            autopct="%1.0f%%",
            startangle=140,
            pctdistance=0.78,
            wedgeprops=dict(width=0.55, edgecolor="white", linewidth=2),
        )

        # Style the percentage labels inside the wedges
        for at in autotexts:
            at.set_fontsize(9)
            at.set_fontweight("bold")
            at.set_color("white")

        # White circle in the centre creates the "donut hole" effect
        centre_circle = plt.Circle((0, 0), 0.45, fc="white")
        ax_donut.add_patch(centre_circle)

        ax_donut.set_title(
            "Activity Distribution",
            fontsize=14,
            fontweight="bold",
            pad=16,
        )
        fig_donut.tight_layout()
        st.pyplot(fig_donut)
        plt.close(fig_donut)

    except Exception:
        st.info("Chart unavailable – Activity Distribution")

# ── 6. Monthly Training Volume — Stacked Bar Chart ───────────────────────────
with col_bar:
    try:
        # Pivot: rows = month_label, cols = sport type, values = total km
        pivot = (
            df_end.groupby(["month_label", "type"])["dist_km"]
            .sum()
            .unstack(fill_value=0.0)
            .sort_index()
        )

        # Ensure all three endurance sport columns are present
        for sport in ENDURANCE_TYPES:
            if sport not in pivot.columns:
                pivot[sport] = 0.0
        pivot = pivot[ENDURANCE_TYPES]  # enforce consistent column order

        fig_bar, ax_bar = plt.subplots(figsize=(8, 5))
        bottom = np.zeros(len(pivot))

        for sport in ENDURANCE_TYPES:
            ax_bar.bar(
                pivot.index,
                pivot[sport].values,
                bottom=bottom,
                color=SPORT_COLORS[sport],
                label=sport,
                edgecolor="white",
                linewidth=0.6,
            )
            bottom += pivot[sport].values

        ax_bar.set_title(
            "Monthly Training Volume (km)",
            fontsize=14,
            fontweight="bold",
        )
        ax_bar.set_ylabel("km", fontsize=11)
        ax_bar.set_xlabel("")
        ax_bar.tick_params(axis="x", rotation=45)
        ax_bar.legend(loc="upper left", framealpha=0.75)
        ax_bar.set_facecolor("#f9fafb")
        fig_bar.tight_layout()
        st.pyplot(fig_bar)
        plt.close(fig_bar)

    except Exception:
        st.info("Chart unavailable – Monthly Volume")

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
#  7. PERFORMANCE METRICS BY SPORT
# ─────────────────────────────────────────────────────────────────────────────
st.subheader("🏆 Performance Metrics by Sport")


def _fmt_pace_run(avg_speed_ms: float) -> str:
    """Convert raw average_speed (m/s) → 'MM:SS /km' pace string."""
    try:
        if pd.isna(avg_speed_ms) or avg_speed_ms <= 0:
            return "N/A"
        pace_sec = 1_000.0 / avg_speed_ms  # seconds per km
        mins = int(pace_sec // 60)
        secs = int(pace_sec % 60)
        return f"{mins}:{secs:02d} /km"
    except Exception:
        return "N/A"


def _fmt_speed_ride(avg_speed_ms: float) -> str:
    """Convert raw average_speed (m/s) → 'X.X km/h' string."""
    try:
        if pd.isna(avg_speed_ms) or avg_speed_ms <= 0:
            return "N/A"
        return f"{avg_speed_ms * 3.6:.1f} km/h"
    except Exception:
        return "N/A"


def _fmt_pace_swim(avg_speed_ms: float) -> str:
    """Convert raw average_speed (m/s) → 'MM:SS /100m' pace string."""
    try:
        if pd.isna(avg_speed_ms) or avg_speed_ms <= 0:
            return "N/A"
        pace_sec = 100.0 / avg_speed_ms  # seconds per 100 m
        mins = int(pace_sec // 60)
        secs = int(pace_sec % 60)
        return f"{mins}:{secs:02d} /100m"
    except Exception:
        return "N/A"


sport_cfg = [
    ("Run", "🏃 Run"),
    ("Ride", "🚴 Ride"),
    ("Swim", "🏊 Swim"),
]

col_run, col_ride, col_swim = st.columns(3)
sport_cols = {"Run": col_run, "Ride": col_ride, "Swim": col_swim}

for sport, label in sport_cfg:
    col = sport_cols[sport]
    sport_df = df_end[df_end["type"] == sport]

    with col:
        st.subheader(label)

        if sport_df.empty:
            st.info("No data available.")
            continue

        try:
            n_activities = len(sport_df)
            total_km = sport_df["dist_km"].sum()
            best_dist = sport_df["dist_km"].max()

            # Use raw m/s column for pace helpers — avoids double-conversion
            avg_speed_ms = pd.to_numeric(
                sport_df["average_speed"], errors="coerce"
            ).mean()

            if sport == "Run":
                avg_label = "Avg Pace"
                avg_value = _fmt_pace_run(avg_speed_ms)
            elif sport == "Ride":
                avg_label = "Avg Speed"
                avg_value = _fmt_speed_ride(avg_speed_ms)
            else:  # Swim
                avg_label = "Avg Pace"
                avg_value = _fmt_pace_swim(avg_speed_ms)

            st.metric("Activities", f"{n_activities}")
            st.metric("Total km", f"{total_km:.1f} km")
            st.metric(avg_label, avg_value)
            st.metric(
                "Best Distance",
                f"{best_dist:.1f} km" if pd.notna(best_dist) else "N/A",
            )

        except Exception:
            st.info(f"Stats unavailable – {sport}")

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
#  8. HEART RATE ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
df["average_heartrate"] = pd.to_numeric(df["average_heartrate"], errors="coerce")
hr_data = df["average_heartrate"].dropna()

if not hr_data.empty:
    st.subheader("❤️ Heart Rate Analysis")
    col_hr_hist, col_hr_stats = st.columns(2)

    # ── HR Distribution Histogram ─────────────────────────────────────────────
    with col_hr_hist:
        try:
            fig_hr, ax_hr = plt.subplots(figsize=(6, 4))
            ax_hr.hist(
                hr_data,
                bins=20,
                color="#ef4444",
                alpha=0.7,
                edgecolor="white",
                linewidth=0.8,
            )
            ax_hr.set_title(
                "Heart Rate Distribution",
                fontsize=13,
                fontweight="bold",
            )
            ax_hr.set_xlabel("Average Heart Rate (bpm)", fontsize=10)
            ax_hr.set_ylabel("Frequency", fontsize=10)
            ax_hr.set_facecolor("#fef2f2")
            fig_hr.tight_layout()
            st.pyplot(fig_hr)
            plt.close(fig_hr)

        except Exception:
            st.info("Chart unavailable – Heart Rate Distribution")

    # ── HR Summary Stats & Per-Sport Table ───────────────────────────────────
    with col_hr_stats:
        try:
            overall_avg_hr = hr_data.mean()
            overall_max_hr = pd.to_numeric(df["max_heartrate"], errors="coerce").max()

            st.metric("Average HR", f"{overall_avg_hr:.0f} bpm")
            st.metric(
                "Max HR Recorded",
                f"{overall_max_hr:.0f} bpm" if pd.notna(overall_max_hr) else "N/A",
            )

            st.markdown("**Avg HR by Sport**")
            hr_by_sport = (
                df.groupby("type")["average_heartrate"]
                .mean()
                .dropna()
                .round(1)
                .reset_index()
                .rename(
                    columns={
                        "type": "Sport",
                        "average_heartrate": "Avg HR (bpm)",
                    }
                )
                .sort_values("Avg HR (bpm)", ascending=False)
            )
            st.dataframe(hr_by_sport, use_container_width=True, hide_index=True)

        except Exception:
            st.info("Stats unavailable – Heart Rate")

    st.divider()

# ─────────────────────────────────────────────────────────────────────────────
#  9. RECENT ACTIVITIES TABLE
# ─────────────────────────────────────────────────────────────────────────────
st.subheader("📋 Recent Activities")

try:
    recent = df.sort_values("start_date", ascending=False).head(15).copy()

    # Format date column for display
    recent["date"] = recent["start_date"].dt.strftime("%Y-%m-%d")

    # Ordered display columns → friendly header names
    display_cols = {
        "date": "Date",
        "name": "Name",
        "type": "Type",
        "dist_km": "Distance (km)",
        "duration_h": "Duration (h)",
        "avg_speed_kmh": "Avg Speed (km/h)",
        "suffer_score": "Suffer Score",
    }

    # Keep only columns that actually exist in the DataFrame
    available = {k: v for k, v in display_cols.items() if k in recent.columns}
    table_df = recent[list(available.keys())].rename(columns=available)

    # Round numeric columns to 2 decimal places
    for col_name in ("Distance (km)", "Duration (h)", "Avg Speed (km/h)"):
        if col_name in table_df.columns:
            table_df[col_name] = table_df[col_name].round(2)

    st.dataframe(table_df, use_container_width=True, hide_index=True)

except Exception:
    st.info("Table unavailable – Recent Activities")
