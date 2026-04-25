# SimuMatch

SimuMatch is an AI-powered system designed to match athletes to sports events based on their skill profile, performance attributes, and historical data patterns. The goal is to create a recommendation engine that can identify the most suitable events for athletes — useful for sports analytics, training guidance, scouting, and talent mapping.

> **v2.0** — Enhanced UI with a Training Dashboard, visual sport compatibility charts, revamped landing page, and improved athlete profile management.

---

---

## 🗺️ App Pages

| Page | Description |
|---|---|
| **🏠 Home** | Status overview, feature cards, and profile summary |
| **👤 Athlete Profile** | Onboarding form — sport, goals, experience, location |
| **📊 Training Dashboard** | Strava analytics — volume trends, sport distribution, HR, performance |
| **⚖️ Sport Compatibility** | Cross-sport fit score with radar & bar charts + XAI explanations |
| **🌍 Real Event Recommendations** | AI-powered upcoming event discovery with labelling & model diagnostics |

---

## 🚀 Vision

Enable intelligent athlete-event matchmaking using machine learning + graph intelligence:

* Provide event recommendations based on athlete attributes
* Analyse athlete similarities & career paths
* Build a knowledge graph for explainability
* Visualise training data and performance trends
* Create tools useful for coaches, analysts, and sports science research

---

## 📦 Data Used


We currently use **Olympic athlete & event datasets** (Kaggle / open-source) containing:

* Athlete ID, Name, Age
* Country / Team
* Sport & Event
* Physical data: Height, Weight

link: [https://www.kaggle.com/datasets/heesoo37/120-years-of-olympic-history-athletes-and-results?resource=download](https://www.kaggle.com/datasets/heesoo37/120-years-of-olympic-history-athletes-and-results)

We clean and process this data to generate **feature text** and embeddings.

### Matching Logic

We generate embeddings from text features like:

```
name + age + sex + country + sport + event
```

Then we compute **cosine similarity** between athletes & event vectors.

**Pipeline:**

1. Preprocess data
2. Create feature text for athletes & events
3. Generate embeddings (OpenAI model)
4. Save embeddings to disk
5. Build graph in Neo4j (athletes, sports, events relationships)
6. Recommend events by similarity search

---

## ✨ What's New in v2.0

### 🏠 Revamped Landing Page (`streamlit_app/app.py`)
- Live status cards: Athlete Profile, Training Data, ML Ranker, Groq LLM
- Feature navigation cards with hover effects
- Welcome-back section showing current profile snapshot
- Custom CSS theming (gradient cards, metric containers)

### 📊 Training Dashboard (new page)
- **KPI row**: Total activities, distance (km), training hours, longest session, avg HR
- **Activity donut chart**: sport-type distribution across all activities
- **Monthly volume chart**: stacked bar of Run / Ride / Swim km per month
- **Per-sport metrics**: count, total km, avg pace/speed, best distance for Run, Ride, Swim
- **Heart rate analysis**: distribution histogram + per-sport HR table
- **Recent activities table**: last 15 activities with key columns

### ⚖️ Enhanced Sport Compatibility
- Real athlete name (from profile) replaces hardcoded placeholder
- **KPI metrics row**: one metric card per sport showing % fit + raw similarity
- **Horizontal bar chart**: colour-coded fit score ranking
- **Radar / spider chart**: multi-sport compatibility overlay
- **Expandable sport cards**: progress bar, best event, XAI explanation, similarity score
- Guarded data loading with actionable warning messages

### 👤 Improved Athlete Profile
- Cleaner 2-column form layout with logical sections
- Name validation before saving
- **Profile card**: gradient card showing name, location, sport pills
- **Discipline experience bars**: swim / cycling / run sliders with visual progress bars
- **Strava quick-stats**: total activities, distance, time, activity breakdown table
- `st.balloons()` celebration on successful save

### 📈 Expanded Chart Library (`streamlit_app/utils/charts.py`)
- `plot_bar_chart` — enhanced horizontal bar (colour-coded at 50% threshold)
- `plot_radar_chart` — polar spider chart for multi-sport comparison
- `plot_donut_chart` — ring chart for activity distribution
- `plot_monthly_volume` — stacked monthly km bar chart (auto-derives columns from raw Strava schema)
- `plot_sport_performance` — average speed comparison bar chart

---

## ⚙️ Local Setup Guide

Follow these steps to run SimuMatch on your machine.

### ✅ Requirements

* Python 3.9+
* Neo4j Desktop / Aura DB
* Virtual environment
* Git

---

### 🛠️ Setup

#### 1. Clone the repo

```bash
git clone https://github.com/shauryayay/SimuMatch.git
cd SimuMatch_New
```

#### 2. Create & activate virtual env

```bash
python3 -m venv venv
source venv/bin/activate   # mac/linux
venv\Scripts\activate      # windows
```

#### 3. Install dependencies
Important: install PyTorch separately first

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

```

#### 4. Add your `.env` file

Create `.env`:

```
OPENAI_API_KEY=your_key
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
GROQ_API_KEY=your_key

```
#### 5. Neo4j Desktop
Download: https://neo4j.com/download/ 

Steps:
1. Create a new DB
2. Start it
3. Note URI + user + password
4. Put them in .env
---


### How to Run SimuMatch
#### Ensure data folders exist
```bash
mkdir -p data/raw
mkdir -p data/processed
```
#### Note:
data/processed/ is intentionally not stored in Git.
Everyone generates their own embedded data locally
Upload the Olympic dataset CSV inside:

```bash
data/raw/
```
#### Run Preprocess Pipeline
```bash
python src/data_pipeline/preprocess.py
```
This will generate:
```bash
data/processed/clean_athletes.csv
```

#### Generate embeddings

```bash
python src/matching/vector_search.py
```
```bash
python src/matching/event_embeddings.py
```
Generated files:

```bash
data/processed/athletes_with_embeddings.csv
data/processed/events_with_embeddings.csv
data/athlete_vectors.npy
data/event_vectors.npy
```
#### Generate Real Event Embeddings
```bash
python src/matching/real_event_embeddings.py
```
Expected output:

Encoding real events...

✅ Saved processed events to data/real_events/real_events_with_embeddings.csv
✅ Saved embeddings to data/real_events/real_event_vectors.npy

Real event embedding pipeline complete!

#### Add API Key

Create .env file:
```bash
GROQ_API_KEY=enter_api_key_created_in_groq
```
#### Run Streamlit App
```bash
streamlit run streamlit_app/app.py
```

The sidebar will show all five pages:
1. **Home** — status + navigation
2. **Athlete Profile Upload** — onboarding form
3. **Real Event Recommendations** — AI event search
4. **Sport Compatibility** — cross-sport analysis
5. **Training Dashboard** — Strava analytics
#### Build graph

```bash
python -m src.graph.build_graph
```

or

```bash
python src/graph/build_graph.py
```

#### Run event recommender

```python
from src.matching.match_engine import recommend_events
print(recommend_events("Usain Bolt"))
```

---

## 🎯 Output

Example Response:

```
Top recommended events for Usain Bolt:
- 100m Sprint
- 200m Sprint
- 4×100m Relay
```



