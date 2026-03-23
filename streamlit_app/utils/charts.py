import os
import sys

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path setup — makes sure src/ is importable when charts.py is used directly
# ---------------------------------------------------------------------------
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
SRC_PATH = os.path.join(ROOT, "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)


# ---------------------------------------------------------------------------
# 1. Horizontal bar chart — sport compatibility ranking
# ---------------------------------------------------------------------------
def plot_bar_chart(df) -> plt.Figure:
    """
    Horizontal bar chart of sport compatibility scores, sorted by
    normalized_fit (lowest → highest so the best sport appears on top).

    Expects df to have columns: sport, normalized_fit
    """
    df_sorted = df.sort_values("normalized_fit", ascending=True).copy()

    colors = ["#4f8ef7" if v >= 0.5 else "#94a3b8" for v in df_sorted["normalized_fit"]]

    fig, ax = plt.subplots(figsize=(8, max(3, len(df_sorted) * 0.6 + 1)))
    bars = ax.barh(
        df_sorted["sport"],
        df_sorted["normalized_fit"],
        color=colors,
        edgecolor="white",
        height=0.55,
    )

    # Value labels at the end of each bar
    for bar, val in zip(bars, df_sorted["normalized_fit"]):
        ax.text(
            bar.get_width() + 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.0%}",
            va="center",
            ha="left",
            fontsize=9,
            color="#1e293b",
        )

    ax.set_xlabel("Normalized Fit Score", fontsize=10)
    ax.set_title("Sport Compatibility Ranking", fontsize=12, fontweight="bold")
    ax.set_xlim(0, 1.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=10)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. Radar / spider chart — multi-sport compatibility
# ---------------------------------------------------------------------------
def plot_radar_chart(
    categories: list,
    values: list,
    title: str = "Sport Compatibility Radar",
) -> plt.Figure:
    """
    Radar / spider chart for multi-sport compatibility.

    Parameters
    ----------
    categories : list of str   — spoke labels (sport names)
    values     : list of float — scores per category (0–1)
    title      : str           — figure title
    """
    N = len(categories)
    if N == 0:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        return fig

    # Evenly‑spaced angles; close the polygon by repeating the first element
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles_closed = angles + angles[:1]
    values_closed = list(values) + [values[0]]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))

    # Filled area
    ax.fill(angles_closed, values_closed, color="#4f8ef7", alpha=0.25)
    # Outline
    ax.plot(angles_closed, values_closed, color="#4f8ef7", linewidth=2)
    # Dot markers at each spoke tip
    ax.scatter(angles, values, color="#4f8ef7", s=60, zorder=5)

    # Spoke labels
    ax.set_xticks(angles)
    ax.set_xticklabels(categories, fontsize=11, color="#1e293b")

    # Radial range
    ax.set_ylim(0, 1)
    # Hide numeric radial tick labels
    ax.set_yticklabels([])
    # Light grid lines
    ax.grid(color="#cbd5e1", linestyle="--", linewidth=0.6, alpha=0.7)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Donut chart — activity / sport distribution
# ---------------------------------------------------------------------------
def plot_donut_chart(
    labels: list,
    values: list,
    colors: list = None,
    title: str = "",
) -> plt.Figure:
    """
    Donut chart for activity / sport distribution.

    Parameters
    ----------
    labels : list of str
    values : list of numeric
    colors : optional list of hex colour strings
    title  : figure title
    """
    _default_colors = [
        "#4f8ef7",
        "#22c55e",
        "#a855f7",
        "#f59e0b",
        "#ef4444",
        "#64748b",
        "#06b6d4",
        "#ec4899",
    ]
    if colors is None:
        colors = _default_colors[: len(labels)]

    fig, ax = plt.subplots(figsize=(6, 5))

    wedges, texts, autotexts = ax.pie(
        values,
        labels=labels,
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops=dict(width=0.5, edgecolor="white", linewidth=1.5),
        pctdistance=0.75,
    )

    for autotext in autotexts:
        autotext.set_fontsize(9)
        autotext.set_color("white")
        autotext.set_fontweight("bold")

    # Centre circle — converts pie → donut
    centre_circle = plt.Circle((0, 0), 0.5, fc="white")
    ax.add_artist(centre_circle)
    ax.axis("equal")

    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Stacked bar — monthly training volume per sport
# ---------------------------------------------------------------------------
def plot_monthly_volume(
    df,
    sport_col: str = "type",
    month_col: str = "month_label",
    km_col: str = "dist_km",
) -> plt.Figure:
    """
    Stacked bar chart of monthly training volume per sport (Run / Ride / Swim).

    The function gracefully derives missing columns:
      • If *month_col* is absent but ``start_date`` exists → derives YYYY-MM label.
      • If *km_col*   is absent but ``distance`` exists   → converts metres → km.
    """
    sport_colors = {"Run": "#22c55e", "Ride": "#4f8ef7", "Swim": "#a855f7"}
    df = df.copy()

    # --- Derive helper columns when raw Strava schema is passed ---------------
    if month_col not in df.columns and "start_date" in df.columns:
        df[month_col] = pd.to_datetime(df["start_date"], utc=True).dt.strftime("%Y-%m")

    if km_col not in df.columns and "distance" in df.columns:
        df[km_col] = df["distance"] / 1000.0

    # --- Filter to the three target sports ------------------------------------
    filtered = df[df[sport_col].isin(["Run", "Ride", "Swim"])].copy()

    if (
        filtered.empty
        or month_col not in filtered.columns
        or km_col not in filtered.columns
    ):
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(
            0.5,
            0.5,
            "No training volume data available",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=12,
        )
        ax.set_title("Monthly Training Volume (km)", fontsize=12, fontweight="bold")
        fig.tight_layout()
        return fig

    # --- Pivot ----------------------------------------------------------------
    pivot = filtered.groupby([month_col, sport_col])[km_col].sum().unstack(fill_value=0)

    # Ensure all three sport columns are present (some months may be missing)
    for sport in ["Run", "Ride", "Swim"]:
        if sport not in pivot.columns:
            pivot[sport] = 0.0
    pivot = pivot[["Run", "Ride", "Swim"]]

    bar_colors = [sport_colors[s] for s in pivot.columns]

    fig, ax = plt.subplots(figsize=(10, 4))
    pivot.plot(
        kind="bar",
        stacked=True,
        color=bar_colors,
        ax=ax,
        edgecolor="white",
        linewidth=0.5,
    )

    ax.set_ylabel("km", fontsize=10)
    ax.set_xlabel("", fontsize=10)
    ax.set_title("Monthly Training Volume (km)", fontsize=12, fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        title="Sport",
        bbox_to_anchor=(1.01, 1),
        loc="upper left",
        fontsize=9,
        title_fontsize=9,
    )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5. Grouped bar — average speed by sport type
# ---------------------------------------------------------------------------
def plot_sport_performance(df) -> plt.Figure:
    """
    Single bar per sport comparing average speed (km/h) across Run / Ride / Swim.

    Expects the Strava DataFrame to contain ``type`` and ``average_speed``
    columns (``average_speed`` is in m/s, as returned by the Strava API).
    """
    sport_colors = {"Run": "#22c55e", "Ride": "#4f8ef7", "Swim": "#a855f7"}
    df = df.copy()

    filtered = df[df["type"].isin(["Run", "Ride", "Swim"])].copy()

    if filtered.empty or "average_speed" not in filtered.columns:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(
            0.5,
            0.5,
            "No speed data available",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=12,
        )
        ax.set_title("Average Speed by Sport", fontsize=12, fontweight="bold")
        fig.tight_layout()
        return fig

    # Convert m/s → km/h
    filtered["speed_kmh"] = filtered["average_speed"] * 3.6
    avg_speed = filtered.groupby("type")["speed_kmh"].mean()

    # Consistent sport ordering
    sports = [s for s in ["Run", "Ride", "Swim"] if s in avg_speed.index]
    avg_speed = avg_speed.reindex(sports)
    colors = [sport_colors[s] for s in sports]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(
        sports,
        avg_speed.values,
        color=colors,
        edgecolor="white",
        linewidth=0.8,
        width=0.5,
    )

    # Value labels above each bar
    for bar, val in zip(bars, avg_speed.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.2,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#1e293b",
        )

    ax.set_ylabel("Avg Speed (km/h)", fontsize=10)
    ax.set_title("Average Speed by Sport", fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, avg_speed.max() * 1.25 if not avg_speed.empty else 1)
    ax.tick_params(axis="x", labelsize=11)
    fig.tight_layout()
    return fig
