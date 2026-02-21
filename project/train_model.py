import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import joblib

# Load dataset
df = pd.read_csv("data/processed/test_FD001.csv").dropna()

# Features and target
sensor_cols = [c for c in df.columns if "sensor" in c]
X = df[sensor_cols]
y = df["fault_detected"]  # Multiclass target (not just 0/1)

# Scale sensor values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train Logistic Regression (supports multiclass using one-vs-rest)
model = LogisticRegression(max_iter=1000, multi_class='auto')
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# ✅ Use 'weighted' or 'macro' to fix error
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')
cm = confusion_matrix(y_test, y_pred)

# Save trained model & scaler
joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")

# Print results
print("✅ Model Training Complete!")
print(f"Accuracy:  {accuracy:.3f}")
print(f"Precision: {precision:.3f}")
print(f"Recall:    {recall:.3f}")
print(f"F1 Score:  {f1:.3f}")
print("\nConfusion Matrix:")
print(cm)
