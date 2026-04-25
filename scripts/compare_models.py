import pandas as pd
import json
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    confusion_matrix,
    classification_report
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

# -----------------------------
# Load labeled data
# -----------------------------
df = pd.read_csv("data/labels/real_event_labels.csv")

# -----------------------------
# Parse features_json
# -----------------------------
FEATURES = [
    "similarity",
    "training_feasibility",
    "volume_score",
    "sport_match_score",
    "location_score",
    "difficulty_match_score",
    "reliability_score",
    "distance_fit_score",
]

feats = df["features_json"].apply(
    lambda s: json.loads(s) if isinstance(s, str) and s.strip() else {}
)

for f in FEATURES:
    df[f] = feats.apply(lambda d: d.get(f, np.nan))

# -----------------------------
# Fill missing values
# -----------------------------
for f in FEATURES:
    if df[f].isna().all():
        df[f] = 0.5
    else:
        df[f] = df[f].fillna(df[f].median())

# -----------------------------
# Prepare data
# -----------------------------
X = df[FEATURES]
y = df["label"].astype(int)

# Binary conversion (Good vs Bad)
y_binary = (y >= 1).astype(int)

print("\n📊 Class Distribution:")
print(y_binary.value_counts())

# -----------------------------
# Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_binary, test_size=0.3, random_state=42, stratify=y_binary
)

# -----------------------------
# Models (WITH class balancing)
# -----------------------------
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        class_weight="balanced",
        random_state=42
    ),

    "SVM": SVC(
        kernel="rbf",
        probability=True,
        class_weight="balanced"
    ),

    "KNN": KNeighborsClassifier(n_neighbors=5)
}

# -----------------------------
# Train + Evaluate
# -----------------------------
all_predictions = {}

for name, model in models.items():
    print("\n" + "="*40)
    print(f"🔹 {name}")
    print("="*40)

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    all_predictions[name] = preds

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)

    print("Accuracy:", round(acc, 3))
    print("Precision:", round(prec, 3))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, preds))

    print("\nClassification Report:")
    print(classification_report(y_test, preds, zero_division=0))

# -----------------------------
# Compare predictions
# -----------------------------
print("\n🔍 Checking if predictions are identical:")

model_names = list(all_predictions.keys())

for i in range(len(model_names)):
    for j in range(i+1, len(model_names)):
        same = np.array_equal(
            all_predictions[model_names[i]],
            all_predictions[model_names[j]]
        )
        print(f"{model_names[i]} vs {model_names[j]} → {same}")