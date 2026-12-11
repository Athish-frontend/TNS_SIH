
import numpy as np
import torch
import pandas as pd
import joblib

from model import Autoencoder

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load processed data
data = np.load("models/processed_data.npz")

X_val = torch.tensor(data["X_val"], dtype=torch.float32)
X_test = torch.tensor(data["X_test"], dtype=torch.float32)

y_test = data["y_test"]

# Load model
model = Autoencoder(input_dim=X_test.shape[1])

model.load_state_dict(
    torch.load("models/autoencoder.pth", map_location="cpu")
)

model.to(device)
model.eval()

# Calculate reconstruction errors
def calculate_errors(data):

    data = data.to(device)

    with torch.no_grad():

        reconstructed = model(data)

        errors = torch.mean(
            (data - reconstructed) ** 2,
            dim=1
        )

    return errors.cpu().numpy()


# Validation errors: normal transactions only
val_errors = calculate_errors(X_val)

# Select threshold
threshold = np.percentile(val_errors, 99.9)

joblib.dump(threshold, "models/threshold.pkl")

print("Selected Threshold:", threshold)

# Test errors
test_errors = calculate_errors(X_test)

# Predict anomalies
predictions = (test_errors > threshold).astype(int)

# Evaluation
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Normal", "Fraud"],
    zero_division=0
))

print("Precision:", precision_score(
    y_test, predictions, zero_division=0
))

print("Recall:", recall_score(
    y_test, predictions, zero_division=0
))

print("F1 Score:", f1_score(
    y_test, predictions, zero_division=0
))

print("Fraud Cases Detected:", int(
    ((y_test == 1) & (predictions == 1)).sum()
))

# Save evaluation results
results = pd.DataFrame({
    "Reconstruction_Error": test_errors,
    "Predicted_Anomaly": predictions,
    "Actual_Class": y_test
})

results.to_csv(
    "models/test_results.csv",
    index=False
)

print("\nEvaluation completed!")
