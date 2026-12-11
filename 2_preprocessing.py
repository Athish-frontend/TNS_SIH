
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("dataset/creditcard.csv")

# Separate features and labels
X = df.drop("Class", axis=1)
y = df["Class"]

# Split into training and temporary data
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Split temporary data into validation and testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# Keep only normal transactions for training and validation
X_train = X_train[y_train == 0]
X_val = X_val[y_val == 0]

# Scale features using normal training data only
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# Create models directory
import os
os.makedirs("models", exist_ok=True)

# Save scaler and feature names
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(list(X.columns), "models/features.pkl")

# Save processed datasets
np.savez_compressed(
    "models/processed_data.npz",
    X_train=X_train_scaled,
    X_val=X_val_scaled,
    X_test=X_test_scaled,
    y_test=y_test.to_numpy()
)

print("Preprocessing completed!")

print("Normal training transactions:", len(X_train))
print("Normal validation transactions:", len(X_val))
print("Testing transactions:", len(X_test))
print("Fraud transactions in test:", int(y_test.sum()))
