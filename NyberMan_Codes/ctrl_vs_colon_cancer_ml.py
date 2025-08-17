import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import shap
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# Load and preprocess data
# -------------------------------
data = pd.read_csv("C:/Users/dipak/Desktop/Riku/NyberMan/Colon_Cancer_ML_Top300.csv", index_col=0)

X = data.drop("Condition", axis=1).values
y = data["Condition"].map({"Control": 0, "Disease": 1}).values  # encode labels

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # scale for logistic regression


# -------------------------------
# Helper function to evaluate model
# -------------------------------
def evaluate_model(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    specificity = tn / (tn + fp)

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Sensitivity (Recall)": recall_score(y_test, y_pred),
        "Specificity": specificity,
        "F1": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
        "PR-AUC": average_precision_score(y_test, y_proba)
    }
    return metrics, model


# -------------------------------
# Logistic Regression Function
# -------------------------------
def run_log_reg(X, y):
    print("\n--- Logistic Regression ---")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    log_reg = LogisticRegression(max_iter=500, penalty="l2", solver="liblinear")

    # Evaluation
    metrics, trained_model = evaluate_model(log_reg, X_train, X_test, y_train, y_test)
    print(metrics)

    # Stratified K-Fold CV
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = cross_validate(log_reg, X, y, cv=skf, scoring=["accuracy", "roc_auc", "average_precision"])
    print("Cross-Validation Results:", {k: np.mean(v) for k, v in cv_results.items()})

    # Feature importance (coefficients)
    feature_importance = pd.Series(
        trained_model.coef_[0],
        index=data.drop("Condition", axis=1).columns
    ).sort_values(ascending=False)

    print("\nTop 10 Important Features (LogReg):")
    print(feature_importance.head(10))

    sns.barplot(x=feature_importance.head(10), y=feature_importance.head(10).index)
    plt.title("Top 10 Logistic Regression Coefficients")
    plt.show()


# -------------------------------
# Random Forest Function
# -------------------------------
def run_random_forest(X, y):
    print("\n--- Random Forest ---")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    rf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")

    # Evaluation
    metrics, trained_model = evaluate_model(rf, X_train, X_test, y_train, y_test)
    print(metrics)

    # Stratified K-Fold CV
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = cross_validate(rf, X, y, cv=skf, scoring=["accuracy", "roc_auc", "average_precision"])
    print("Cross-Validation Results:", {k: np.mean(v) for k, v in cv_results.items()})

    # Feature importance
    feature_importance = pd.Series(
        trained_model.feature_importances_,
        index=data.drop("Condition", axis=1).columns
    ).sort_values(ascending=False)

    print("\nTop 10 Important Features (RF):")
    print(feature_importance.head(10))

    sns.barplot(x=feature_importance.head(10), y=feature_importance.head(10).index)
    plt.title("Top 10 Random Forest Features")
    plt.show()

    # SHAP values
    explainer = shap.TreeExplainer(trained_model)
    shap_values = explainer.shap_values(X_test)

    shap.summary_plot(shap_values[1], X_test, feature_names=data.drop("Condition", axis=1).columns)


def main():
    run_log_reg(X_scaled, y)
    run_random_forest(X, y)


if __name__ == "__main__":
    main()
