import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from xgboost import XGBClassifier

# --- Load data ---
ml_counts_t = pd.read_csv("C:/Users/dipak/Desktop/Riku/NyberMan/Colon_Cancer_ML_Top300.csv", index_col=0)
X = ml_counts_t.drop(columns=["Condition"], axis=1)
y = ml_counts_t["Condition"].map({"Control": 0, "Disease": 1}).values

# Shuffle dataset
X, y = shuffle(X, y, random_state=42)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# --- Pipeline: scaling + XGBoost ---
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        use_label_encoder=False,
        eval_metric="logloss"
    ))
])

pipe.fit(X_train, y_train)

# --- Evaluation ---
y_pred = pipe.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# --- Feature importance from XGBoost ---
clf = pipe.named_steps["clf"]
importances = clf.feature_importances_
feature_names = X.columns
feature_importance = pd.Series(importances, index=feature_names).sort_values(ascending=False)

top_n = 30
top_features = feature_importance.head(top_n)

# Save to CSV
top_features.to_csv("C:/Users/dipak/Desktop/Riku/NyberMan/top_30_features_XGBoost.csv", header=["Importance"])

# Plot feature importance
plt.figure(figsize=(8, 6))
top_features.plot(kind='barh', color="skyblue")
plt.xlabel("Importance Score")
plt.title(f"Top {top_n} Important Features (XGBoost)")
plt.gca().invert_yaxis()
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.show()

# --- SHAP Analysis ---
explainer = shap.TreeExplainer(clf)
shap_values = explainer.shap_values(X_test)

# Summary plot (beeswarm)
shap.summary_plot(shap_values, X_test, feature_names=X.columns)

# Bar plot of top features
shap.summary_plot(shap_values, X_test, feature_names=X.columns, plot_type="bar")
