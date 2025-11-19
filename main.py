import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from imblearn.over_sampling import SMOTE

data = pd.read_csv("heart_disease_clean.csv")
data = data.dropna().drop_duplicates()

X = data.drop("target", axis=1)
y = data["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(class_weight="balanced", random_state=42),
    "SVM": SVC(class_weight="balanced", probability=True, random_state=42),
    "KNN": KNeighborsClassifier()
}

print("\n=== Model Performance ===\n")
for name, model in models.items():
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", model)
    ])
    pipeline.fit(X_train_res, y_train_res)
    y_pred = pipeline.predict(X_test)
    acc = pipeline.score(X_test, y_test)
    print(f"{name} Accuracy: {acc:.3f}")
    print(classification_report(y_test, y_pred))
    print("-" * 60)

best_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(
        n_estimators=200, max_depth=8, class_weight="balanced", random_state=42
    ))
])

best_model.fit(X_train_res, y_train_res)
joblib.dump(best_model, "heart_disease_pipeline.pkl")
print("\n✅ Model saved as 'heart_disease_pipeline.pkl'")

loaded_model = joblib.load("heart_disease_pipeline.pkl")
y_pred_loaded = loaded_model.predict(X_test)

print("\n=== Loaded Model Evaluation ===")
print(classification_report(y_test, y_pred_loaded))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_loaded))

y_proba = loaded_model.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_proba)
auc = roc_auc_score(y_test, y_proba)

plt.figure(figsize=(6, 4))
plt.plot(fpr, tpr, label=f"AUC = {auc:.2f}")
plt.plot([0, 1], [0, 1], "r--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Random Forest")
plt.legend()
plt.show()

rf = loaded_model.named_steps["model"]
feature_importance = rf.feature_importances_
plt.figure(figsize=(10, 6))
sns.barplot(x=feature_importance, y=X.columns)
plt.title("Feature Importance (Random Forest)")
plt.show()

cm = confusion_matrix(y_test, y_pred_loaded)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=np.unique(y), yticklabels=np.unique(y))
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Random Forest")
plt.show()

scores = cross_val_score(best_model, X, y, cv=5, scoring="f1_macro")
print("\nCross-Validation F1 scores:", scores)
print("Average F1 score:", scores.mean())

plt.figure(figsize=(10, 8))
sns.heatmap(data.corr(), cmap="coolwarm", annot=False)
plt.title("Feature Correlation Heatmap")
plt.show()

def predict_patient(patient_data):
    """
    Predicts heart disease for a single patient.
    patient_data: list of features in correct order.
    Returns: 'Heart Disease' or 'No Heart Disease'
    """
    patient_data = np.array(patient_data).reshape(1, -1)
    prediction = loaded_model.predict(patient_data)[0]
    return "Heart Disease" if prediction == 1 else "No Heart Disease"

sample_patient = [63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1]
print("\n🧠 Prediction for sample patient:", predict_patient(sample_patient))
