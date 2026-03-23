import matplotlib.pyplot as plt
import numpy as np
from src.evaluation.synthetic_eval_generator import generate_synthetic_evaluation_data
from src.evaluation.confidence_metrics import compute_accuracy, compute_precision

df = generate_synthetic_evaluation_data()

# -------------------------------
# 1. Compatibility Score
# -------------------------------
plt.figure()
plt.hist(df["similarity"], bins=20)
plt.title("Compatibility Score Distribution")
plt.xlabel("Score")
plt.ylabel("Frequency")
plt.savefig("compatibility.png")

# -------------------------------
# 2. Training Feasibility
# -------------------------------
plt.figure()
plt.hist(df["volume"], bins=20)
plt.title("Training Feasibility Distribution")
plt.savefig("training.png")

# -------------------------------
# 3. Confidence Distribution
# -------------------------------
confidence = (
    0.4 * df["similarity"] +
    0.3 * df["volume"]
)

plt.figure()
plt.hist(confidence, bins=20)
plt.title("Agent Confidence Distribution")
plt.savefig("confidence.png")

# -------------------------------
# 4. Accuracy / Precision
# -------------------------------
accuracy = compute_accuracy(df)
precision = compute_precision(df)

print("Accuracy:", accuracy)
print("Precision:", precision)

# -----------------------------------
# BASELINE vs LEARNED COMPARISON
# -----------------------------------

# Baseline (rule-based)
baseline_score = (
    0.5 * df["similarity"] +
    0.3 * df["volume"] +
    0.2 * df["sport_match"]
)

baseline_pred = (baseline_score >= 0.55).astype(int)

baseline_accuracy = (baseline_pred == df["true_fit"]).mean()

print("\n--- MODEL COMPARISON ---")
print("Baseline Accuracy:", round(baseline_accuracy, 3))
print("Learned Accuracy:", round(accuracy, 3))