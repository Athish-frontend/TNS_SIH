## What We Have Implemented

In this project, we developed a credit card fraud detection system using a PyTorch-based Autoencoder. The main objective was to identify potentially fraudulent transactions by learning patterns from normal transactions and detecting unusual behaviour through reconstruction errors.

The project was implemented through the following stages.

### 1. Dataset Collection and Exploration

- Selected the Credit Card Fraud Detection dataset from Kaggle.
- Loaded the dataset using Pandas.
- Examined the dataset dimensions, columns, data types, and missing values.
- Analyzed the distribution of normal and fraudulent transactions.
- Visualized transaction amounts and feature correlations.
- Identified the severe class imbalance between normal and fraudulent transactions.

### 2. Data Preprocessing

- Separated the input features from the `Class` target column.
- Divided the dataset into 70% training, 15% validation, and 15% testing data.
- Used stratified splitting to preserve the class distribution.
- Selected only normal transactions for training and validation.
- Kept both normal and fraudulent transactions in the held-out test dataset.
- Applied StandardScaler to standardize the input features.
- Fitted the scaler only on normal training transactions.
- Saved the processed data, scaler, and feature names for later use.

### 3. Autoencoder Model Development

- Developed a fully connected Autoencoder using PyTorch.
- Implemented an encoder to compress 30 input features into an 8-dimensional latent representation.
- Implemented a decoder to reconstruct the original 30 input features.
- Used ReLU activation functions in the hidden layers.
- Used Mean Squared Error (MSE) as the reconstruction loss function.
- Used the Adam optimizer with a learning rate of 0.001.

The architecture implemented was:

`30 → 16 → 8 → 16 → 30`

### 4. Model Training

- Trained the Autoencoder using normal transactions only.
- Used a batch size of 256.
- Trained the model for 30 epochs.
- Monitored the reconstruction loss during training.
- Observed the training loss decrease from 0.757392 in the first epoch to 0.510117 in the final epoch.
- Saved the trained model weights for evaluation and future predictions.

### 5. Reconstruction Error and Threshold Selection

- Passed normal validation transactions through the trained Autoencoder.
- Calculated reconstruction errors using Mean Squared Error.
- Selected the 99.9th percentile of normal validation reconstruction errors as the anomaly detection threshold.
- Obtained a threshold value of 18.277988.
- Saved the threshold for reuse during evaluation and dashboard predictions.

Transactions with reconstruction errors above the selected threshold are classified as potential anomalies.

### 6. Model Evaluation

- Evaluated the trained model on 42,722 held-out test transactions.
- Used the actual test labels only for performance evaluation.
- Calculated the confusion matrix, precision, recall, and F1-score.
- Compared two threshold settings: the 99.5th and 99.9th percentiles.
- Selected the 99.9th percentile as the current operating threshold because it reduced false-positive alerts and improved the F1-score.

**Final Evaluation Results:**

| Metric | Result |
|---|---:|
| Test transactions | 42,722 |
| Actual fraud cases | 74 |
| Fraud cases detected | 24 |
| Fraud cases missed | 50 |
| False-positive alerts | 36 |
| Precision | 40.00% |
| Recall | 32.43% |
| F1-score | 35.82% |

### 7. Anomaly Explanation

- Calculated individual feature reconstruction errors.
- Used squared differences between original and reconstructed feature values.
- Identified the top three features contributing most to each flagged transaction's reconstruction error.
- Used these feature contributions to provide a basic explanation of why a transaction received a high anomaly score.

Since the dataset uses anonymized PCA features, these contributions indicate numerical reconstruction differences rather than specific real-world fraud behaviours.

### 8. Interactive Dashboard Development

The project includes a Streamlit dashboard implementation designed to:

- Accept transaction data through CSV uploads.
- Validate the required input features.
- Apply the saved StandardScaler.
- Generate Autoencoder reconstruction errors.
- Classify transactions as normal or potential anomalies.
- Display transaction-level prediction results.
- Show flagged transactions and their top contributing features.
- Allow users to download the prediction results.

The dashboard is intended for anomaly review and does not independently confirm fraud.

### Implementation Summary
