
import streamlit as st
import pandas as pd
import numpy as np
import torch
import joblib

from model import Autoencoder

# Page configuration
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Fraud Detection Using Autoencoders")

st.write(
    "An unsupervised machine learning system "
    "for detecting unusual transactions."
)

# Load saved files
@st.cache_resource
def load_model():

    features = joblib.load("models/features.pkl")
    scaler = joblib.load("models/scaler.pkl")
    threshold = joblib.load("models/threshold.pkl")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = Autoencoder(input_dim=len(features))

    model.load_state_dict(
        torch.load(
            "models/autoencoder.pth",
            map_location=device
        )
    )

    model.to(device)
    model.eval()

    return model, scaler, threshold, features, device


try:
    model, scaler, threshold, features, device = load_model()

    st.success("Model loaded successfully!")

    st.metric("Anomaly Threshold", f"{threshold:.6f}")

except Exception as e:

    st.error(f"Could not load model files: {e}")
    st.stop()


# Upload dataset
uploaded_file = st.file_uploader(
    "Upload transaction CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    # Remove labels if present
    if "Class" in df.columns:
        df = df.drop(columns=["Class"])

    # Check required columns
    missing = [col for col in features if col not in df.columns]

    if missing:

        st.error(f"Missing columns: {missing}")

    else:

        # Select required features in correct order
        X = df[features].copy()

        if X.isnull().values.any():
            st.error("Dataset contains missing values.")

        elif not np.isfinite(X.to_numpy(dtype=float)).all():
            st.error("Dataset contains infinite or invalid values.")

        else:

            # Scale input
            X_scaled = scaler.transform(X)

            X_tensor = torch.tensor(
                X_scaled,
                dtype=torch.float32
            ).to(device)

            # Prediction
            with torch.no_grad():

                reconstructed = model(X_tensor)

                feature_errors = (
                    X_tensor - reconstructed
                ) ** 2

                errors = feature_errors.mean(dim=1).cpu().numpy()

                feature_errors = feature_errors.cpu().numpy()

            predictions = (errors > threshold).astype(int)

            # Results
            results = df.copy()

            results["Reconstruction_Error"] = errors

            results["Status"] = np.where(
                predictions == 1,
                "Anomaly",
                "Normal"
            )

            # Top contributing features
            top_features = []

            for row in feature_errors:

                indices = np.argsort(row)[-3:][::-1]

                explanation = ", ".join(
                    f"{features[i]} ({row[i]:.4f})"
                    for i in indices
                )

                top_features.append(explanation)

            results["Top_Feature_Contributions"] = top_features

            # Dashboard metrics
            total = len(results)
            flagged = int(predictions.sum())
            normal = total - flagged

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Transactions", total)
            col2.metric("Normal Transactions", normal)
            col3.metric("Flagged Transactions", flagged)

            # Display results
            st.subheader("Transaction Results")

            st.dataframe(
                results,
                use_container_width=True
            )

            # Display flagged transactions
            st.subheader("Flagged Transactions")

            flagged_data = results[
                results["Status"] == "Anomaly"
            ]

            st.dataframe(
                flagged_data,
                use_container_width=True
            )

            # Download flagged transactions
            csv = flagged_data.to_csv(index=False)

            st.download_button(
                "Download Flagged Transactions",
                csv,
                file_name="flagged_transactions.csv",
                mime="text/csv"
            )

            # Reconstruction error chart
            st.subheader("Reconstruction Error Distribution")

            st.bar_chart(
                results["Reconstruction_Error"]
            )

else:

    st.info("Upload a transaction CSV file to start detection.")
