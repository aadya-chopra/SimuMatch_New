import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import dotenv_values, load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="SimuMatch", page_icon="🏅", layout="wide")

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
/* ── Feature cards ── */
.feature-card {
    background: linear-gradient(135deg, #1e2132 0%, #252840 100%);
    border: 1px solid #3d4166;
    border-radius: 12px;
    padding: 24px;
    text-align: center;
    height: 100%;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.feature-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 24px rgba(61, 65, 102, 0.55);
}
.feature-card .card-emoji {
    font-size: 2.4rem;
    line-height: 1;
    margin-bottom: 10px;
}
.feature-card h4 {
    color: #c9d1ff;
    font-size: 1.05rem;
    font-weight: 700;
    margin: 10px 0 8px 0;
    letter-spacing: 0.02em;
}
.feature-card p {
    color: #9098b8;
    font-size: 0.875rem;
    line-height: 1.55;
    margin: 0;
}

/* ── Hero section ── */
.hero-section {
    text-align: center;
    padding: 48px 0 32px 0;
}
.hero-section h1 {
    font-size: 2.6rem;
    font-weight: 800;
    background: linear-gradient(90deg, #7b8fff 0%, #c48fff 50%, #ff8fb1 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 10px;
    letter-spacing: -0.01em;
}
.hero-section p.subtitle {
    color: #9098b8;
    font-size: 1.05rem;
    margin-top: 0;
}

/* ── Metric cards ── */
div[data-testid="metric-container"] {
    background: linear-gradient(135deg, #1e2132 0%, #252840 100%);
    border: 1px solid #3d4166;
    border-radius: 10px;
    padding: 16px 20px;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.35);
}
div[data-testid="metric-container"] label {
    color: #7b8fff !important;
    font-size: 0.78rem !important;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
    color: #e8eaff !important;
    font-size: 1.05rem !important;
    font-weight: 600;
}

/* ── Section divider ── */
.section-divider {
    border: none;
    border-top: 1px solid #2e3150;
    margin: 28px 0;
}

/* ── Status label ── */
.status-label {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #7b8fff;
    margin-bottom: 4px;
}
</style>
""",
    unsafe_allow_html=True,
)


# ── Path helpers ───────────────────────────────────────────────────────────────
PROFILES_CSV = PROJECT_ROOT / "data" / "user_input" / "profiles_rows.csv"
STRAVA_CSV = PROJECT_ROOT / "data" / "user_input" / "strava_activities_rows.csv"
RANKER_TXT = PROJECT_ROOT / "models" / "real_event_ranker.txt"


# ── Status row ─────────────────────────────────────────────────────────────────
s1, s2, s3, s4 = st.columns(4, gap="small")

# 1 · Athlete Profile
with s1:
    try:
        profile_ok = os.path.exists(PROFILES_CSV) and os.path.getsize(PROFILES_CSV) > 0
        if profile_ok:
            st.success("✅ **Athlete Profile** · Ready")
        else:
            st.warning("⚠️ **Athlete Profile** · Not set up")
    except Exception:
        st.error("❌ **Athlete Profile** · Error")

# 2 · Training Data
with s2:
    try:
        strava_ok = os.path.exists(STRAVA_CSV) and os.path.getsize(STRAVA_CSV) > 0
        if strava_ok:
            # Check ownership — only count as "loaded" if it belongs to the current user
            _strava_owner_path = (
                PROJECT_ROOT / "data" / "user_input" / "strava_owner.json"
            )
            _strava_owner = None
            if _strava_owner_path.exists():
                import json as _json

                try:
                    with open(_strava_owner_path, encoding="utf-8") as _f:
                        _strava_owner = _json.load(_f).get("profile_name")
                except Exception:
                    pass

            _profile_name = ""
            if os.path.exists(PROFILES_CSV) and os.path.getsize(PROFILES_CSV) > 0:
                import csv as _csv

                try:
                    with open(PROFILES_CSV, newline="", encoding="utf-8") as _f:
                        _rows = list(_csv.DictReader(_f))
                    if _rows:
                        _profile_name = str(_rows[-1].get("name", "")).strip().lower()
                except Exception:
                    pass

            if _strava_owner is None:
                st.warning("⚠️ **Training Data** · Sample data (not yours)")
            elif _strava_owner.strip().lower() != _profile_name:
                st.warning(f"⚠️ **Training Data** · Belongs to {_strava_owner}")
            else:
                st.success("✅ **Training Data** · Loaded")
        else:
            st.warning("⚠️ **Training Data** · No data found")
    except Exception:
        st.error("❌ **Training Data** · Error")

# 3 · ML Ranker
with s3:
    try:
        ranker_ok = os.path.exists(RANKER_TXT) and os.path.getsize(RANKER_TXT) > 0
        if ranker_ok:
            st.success("✅ **ML Ranker** · Model ready")
        else:
            st.error("❌ **ML Ranker** · Model missing")
    except Exception:
        st.error("❌ **ML Ranker** · Error")

# 4 · Groq LLM
with s4:
    try:
        groq_key = os.environ.get("GROQ_API_KEY", "").strip()
        if groq_key:
            masked = groq_key[:6] + "••••••" + groq_key[-3:]
            st.success(f"✅ **Groq LLM** · Key found `{masked}`")
        else:
            st.info("ℹ️ **Groq LLM** · No API key set")
    except Exception:
        st.error("❌ **Groq LLM** · Error")


# ── Hero section ───────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="hero-section">
    <h1>🏅 SimuMatch — AI Athlete Event Matcher</h1>
    <p class="subtitle">
        Upload your training data · Discover your best-fit sports · Find real-world events made for you
    </p>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown('<hr class="section-divider">', unsafe_allow_html=True)


# ── Feature cards ──────────────────────────────────────────────────────────────
st.markdown("##### 🧭 Navigate SimuMatch")
st.write("")

c1, c2, c3, c4 = st.columns(4, gap="medium")

with c1:
    st.markdown(
        """
    <div class="feature-card">
        <div class="card-emoji">👤</div>
        <h4>Athlete Profile</h4>
        <p>Set up your sport, experience, goals, and location preferences.</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

with c2:
    st.markdown(
        """
    <div class="feature-card">
        <div class="card-emoji">📊</div>
        <h4>Training Dashboard</h4>
        <p>Visualise your Strava training: volume, sport distribution, performance trends.</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

with c3:
    st.markdown(
        """
    <div class="feature-card">
        <div class="card-emoji">⚖️</div>
        <h4>Sport Compatibility</h4>
        <p>Discover which sports match your training profile best.</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

with c4:
    st.markdown(
        """
    <div class="feature-card">
        <div class="card-emoji">🌍</div>
        <h4>Event Recommendations</h4>
        <p>AI-powered real-world event suggestions matched to your profile.</p>
    </div>
    """,
        unsafe_allow_html=True,
    )


# ── Welcome-back section ───────────────────────────────────────────────────────
profile_data = None
try:
    if os.path.exists(PROFILES_CSV) and os.path.getsize(PROFILES_CSV) > 0:
        import csv

        with open(PROFILES_CSV, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        if rows:
            profile_data = rows[-1]  # most recent profile row
except Exception:
    profile_data = None

if profile_data:
    name = profile_data.get("name", "Athlete").strip() or "Athlete"

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    st.markdown(f"### 👋 Welcome back, **{name}**!")
    st.caption("Here's a snapshot of your current profile.")
    st.write("")

    m1, m2, m3, m4, m5 = st.columns(5, gap="small")

    with m1:
        st.metric(
            label="🏊 Primary Sport",
            value=profile_data.get("primary_sport", "—") or "—",
        )
    with m2:
        st.metric(
            label="🎯 Experience Level",
            value=profile_data.get("experience_level", "—") or "—",
        )
    with m3:
        st.metric(
            label="🏆 Goal Event", value=profile_data.get("goal_event", "—") or "—"
        )
    with m4:
        st.metric(label="📍 Location", value=profile_data.get("location", "—") or "—")
    with m5:
        st.metric(label="⏳ Timeline", value=profile_data.get("timeline", "—") or "—")


# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
st.caption("SimuMatch v2.0 · Powered by Groq LLaMA-3.3-70B · Built with Streamlit")
