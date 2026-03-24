# =========================
#  1. SETUP
# =========================
import sys
import os

print("Running train_model.py")
sys.stdout.flush()
print("Current working directory:", os.getcwd())
sys.stdout.flush()

# =========================
#  2. IMPORT LIBRARIES
# =========================
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Prevents GUI popups
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, RocCurveDisplay
from xgboost import XGBClassifier

# =========================
#  3. LOAD DATA
# =========================
print("Loading dataset...")
sys.stdout.flush()

df = pd.read_csv("data/insurance_claims.csv")

print("Dataset loaded:", df.shape)
print(df.head(3))
sys.stdout.flush()

# =========================
#  4. CLEAN AND PREPARE DATA
# =========================
print("Cleaning and preparing data...")
sys.stdout.flush()

df["fraud_reported"] = df["fraud_reported"].map({"Y": 1, "N": 0})

x = df.drop("fraud_reported", axis=1)
y = df["fraud_reported"]

numeric_features = x.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = x.select_dtypes(include=["object"]).columns.tolist()

print("Numeric columns:", numeric_features)
print("Categorical columns:", categorical_features)
sys.stdout.flush()

# =========================
#  5. PREPROCESSING PIPELINE
# =========================
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# =========================
#  6. TRAIN / TEST SPLIT
# =========================
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

print("Train/test split complete.")
print(f"Train shape: {x_train.shape}, Test shape: {x_test.shape}")
sys.stdout.flush()

# =========================
#  7. LOGISTIC REGRESSION
# =========================
print("Training Logistic Regression model...")
sys.stdout.flush()

clf = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

clf.fit(x_train, y_train)
print("Logistic Regression training complete.")
sys.stdout.flush()

y_pred = clf.predict(x_test)
y_proba = clf.predict_proba(x_test)[:, 1]

print("Logistic Regression - Classification Report:")
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_proba))
sys.stdout.flush()

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(4,3))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("models/logreg_confusion_matrix.png", dpi=300, bbox_inches='tight')
plt.close()

# ROC Curve
RocCurveDisplay.from_predictions(y_test, y_proba)
plt.title("ROC Curve - Logistic Regression")
plt.savefig("models/logreg_roc_curve.png", dpi=300, bbox_inches='tight')
plt.close()

joblib.dump(clf, "models/logreg_model.pkl")
print("Logistic Regression model saved.")
sys.stdout.flush()

# =========================
#  8. RANDOM FOREST
# =========================
print("Training Random Forest Classifier...")
sys.stdout.flush()

rf_clf = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        max_depth=None,
        n_jobs=-1
    ))
])

rf_clf.fit(x_train, y_train)
print("Random Forest training complete.")
sys.stdout.flush()

rf_pred = rf_clf.predict(x_test)
rf_proba = rf_clf.predict_proba(x_test)[:, 1]

print("Random Forest - Classification Report:")
print(classification_report(y_test, rf_pred))
print("ROC-AUC:", roc_auc_score(y_test, rf_proba))
sys.stdout.flush()

# Confusion Matrix
rf_cm = confusion_matrix(y_test, rf_pred)
plt.figure(figsize=(4,3))
sns.heatmap(rf_cm, annot=True, fmt="d", cmap="Greens")
plt.title("Confusion Matrix - Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("models/randomforest_confusion_matrix.png", dpi=300, bbox_inches='tight')
plt.close()

# ROC Curve
RocCurveDisplay.from_predictions(y_test, rf_proba)
plt.title("ROC Curve - Random Forest")
plt.savefig("models/randomforest_roc_curve.png", dpi=300, bbox_inches='tight')
plt.close()

joblib.dump(rf_clf, "models/randomforest_model.pkl")
print("Random Forest model saved.")
sys.stdout.flush()

# =========================
#  9. XGBOOST
# =========================
print("Training XGBoost Classifier...")
sys.stdout.flush()

xgb_clf = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        use_label_encoder=False,
        eval_metric="logloss"
    ))
])

xgb_clf.fit(x_train, y_train)
print("XGBoost training complete.")
sys.stdout.flush()

xgb_pred = xgb_clf.predict(x_test)
xgb_proba = xgb_clf.predict_proba(x_test)[:, 1]

print("XGBoost - Classification Report:")
print(classification_report(y_test, xgb_pred))
print("ROC-AUC:", roc_auc_score(y_test, xgb_proba))
sys.stdout.flush()

# Confusion Matrix
xgb_cm = confusion_matrix(y_test, xgb_pred)
plt.figure(figsize=(4,3))
sns.heatmap(xgb_cm, annot=True, fmt="d", cmap="Oranges")
plt.title("Confusion Matrix - XGBoost")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("models/xgboost_confusion_matrix.png", dpi=300, bbox_inches='tight')
plt.close()

# ROC Curve
RocCurveDisplay.from_predictions(y_test, xgb_proba)
plt.title("ROC Curve - XGBoost")
plt.savefig("models/xgboost_roc_curve.png", dpi=300, bbox_inches='tight')
plt.close()

joblib.dump(xgb_clf, "models/xgboost_model.pkl")
print("XGBoost model saved successfully.")
sys.stdout.flush()

# =========================
# 10. Model Performance Comparison
# =========================
print("Building model performance comparison figure...")
sys.stdout.flush()

# Collect model names and their AUC scores from earlier
model_names = ["Logistic Regression", "Random Forest", "XGBoost"]
auc_scores = [
    roc_auc_score(y_test, y_proba),
    roc_auc_score(y_test, rf_proba),
    roc_auc_score(y_test, xgb_proba)
]

plt.figure(figsize=(6,4))
bars = plt.bar(model_names, auc_scores)
plt.ylim(0,1)
plt.title("Model ROC-AUC Comparison")
plt.ylabel("ROC-AUC")

# Add value labels on bars
for bar, auc in zip(bars, auc_scores):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        auc + 0.02,
        f"{auc:.3f}",
        ha="center"
    )

plt.tight_layout()
plt.savefig("models/model_auc_comparison.png", dpi=300, bbox_inches = "tight")
plt.close()

print("Model performance comparison saved to models/model_auc_comparison.png")
sys.stdout.flush()

# =========================
# 11. Model Interpretability with SHAP
# =========================
import shap

print("Generating SHAP values for XGBoost model...")

# 1. Extract model and preprocessor
model = xgb_clf.named_steps["model"]
preprocessor = xgb_clf.named_steps["preprocess"]

# 2. Transform test data with the same preprocessor
x_test_processed = preprocessor.transform(x_test)

# 3. Compute SHAP values for the encoded test data
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(x_test_processed)

# 4. Convert sparse matrix to dense if needed
if hasattr(x_test_processed, "toarray"):
    x_test_dense = x_test_processed.toarray()
else:
    x_test_dense = x_test_processed

# 5. Use SHAP values for the positive (fraudulent) class
if isinstance(shap_values, list):
    shap_values = shap_values[1]

# 6. Retrieve readable feature names
feature_names = preprocessor.get_feature_names_out()

# 7. Plot SHAP summary
shap.summary_plot(
    shap_values,
    pd.DataFrame(x_test_dense, columns=feature_names),
    show=False
)
plt.title("Top Feature Influences on Fraud Detection (XGBoost)")
plt.tight_layout()
plt.savefig("models/xgboost_shap_summary.png")
plt.close()

print("SHAP summary plot saved to models/xgboost_shap_summary.png")
sys.stdout.flush()

