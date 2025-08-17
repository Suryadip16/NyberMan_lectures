import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.utils import shuffle
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

ml_counts_t = pd.read_csv("C:/Users/dipak/Desktop/Riku/NyberMan/Colon_Cancer_ML_Top300.csv", index_col=0)
X = ml_counts_t.drop(columns=["Condition"], axis=1)
y = ml_counts_t["Condition"].map({"Control": 0, "Disease": 1}).values  # encode labels

# Shuffle dataset
X, y = shuffle(X, y, random_state=42)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Pipeline: scaling + logistic regression
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=500))
])

pipe.fit(X_train, y_train)

# --- Evaluation ---
y_pred = pipe.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# --- Feature importance ---
coefs = pipe.named_steps['clf'].coef_.flatten()
feature_names = X.columns
feature_importance = pd.Series(coefs, index=feature_names).sort_values(key=np.abs, ascending=False)

top_n = 30
top_features = feature_importance.head(top_n)

# Save to CSV
top_features.to_csv(f"C:/Users/dipak/Desktop/Riku/NyberMan/top_{top_n}_features_LogisticRegression.csv", header=["Coefficient"])

# Colors by sign of coefficient
colors = top_features.apply(lambda x: 'red' if x > 0 else 'green')

# Plot
plt.figure(figsize=(8, 6))
top_features.plot(kind='barh', color=colors)
plt.xlabel("Coefficient Value")
plt.title(f"Top {top_n} Important Features (Logistic Regression)")
plt.gca().invert_yaxis()
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.show()
