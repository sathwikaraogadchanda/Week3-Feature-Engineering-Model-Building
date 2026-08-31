import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# -----------------------------
# Load Dataset
# -----------------------------

df = pd.read_csv("data/wine_dataset.csv")

print("Dataset shape:", df.shape)

# -----------------------------
# Separate Features and Target
# -----------------------------

X = df.drop("cultivar", axis=1)
y = df["cultivar"]

# -----------------------------
# Feature Engineering
# -----------------------------

# 1. Phenolic Index
X["phenolic_index"] = (
    X["total_phenols"] + X["flavanoids"]
)

# 2. Color-to-Alcohol Ratio
X["color_alcohol_ratio"] = (
    X["color_intensity"] / X["alcohol"]
)

# 3. Proline-to-Alcohol Ratio
X["proline_alcohol_ratio"] = (
    X["proline"] / X["alcohol"]
)

print("Total features after engineering:", X.shape[1])

# -----------------------------
# Train-Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# -----------------------------
# Build Decision Tree
# -----------------------------

model = DecisionTreeClassifier(
    random_state=42,
    max_depth=5
)

# Train the model
model.fit(X_train, y_train)

print("\nModel training completed successfully!")

# -----------------------------
# Make Predictions
# -----------------------------

y_pred = model.predict(X_test)

# -----------------------------
# Model Evaluation
# -----------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted"
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted"
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted"
)

print("\n========== MODEL PERFORMANCE ==========")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-Score : {f1:.4f}")

# -----------------------------
# Classification Report
# -----------------------------

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        y_pred
    )
)

# -----------------------------
# Confusion Matrix
# -----------------------------

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=model.classes_
)

print("\n========== CONFUSION MATRIX ==========")
print(cm)

# -----------------------------
# Confusion Matrix Visualization
# -----------------------------

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

disp.plot()

plt.title("Decision Tree Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "output/confusion_matrix.png",
    dpi=300
)

plt.show()

print("\nConfusion matrix saved successfully!")

# -----------------------------
# Feature Importance
# -----------------------------

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

# Sort features by importance
feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")
print(feature_importance)

# -----------------------------
# Feature Importance Visualization
# -----------------------------

plt.figure(figsize=(10, 7))

plt.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Decision Tree Feature Importance")

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    "output/feature_importance.png",
    dpi=300
)

plt.show()

print("\nFeature importance chart saved successfully!")