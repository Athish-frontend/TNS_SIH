
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dataset/creditcard.csv")

# Basic information
print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum().sum())

# Class distribution
print("\nTransaction Distribution:")
print(df["Class"].value_counts())

# Visualize normal and fraud transactions
sns.countplot(data=df, x="Class")
plt.title("Normal vs Fraud Transactions")
plt.xticks([0, 1], ["Normal", "Fraud"])
plt.show()

# Transaction amount distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Amount"], bins=50)
plt.title("Transaction Amount Distribution")
plt.show()

# Correlation heatmap
plt.figure(figsize=(14, 10))
sns.heatmap(df.corr(), cmap="coolwarm", center=0)
plt.title("Feature Correlation")
plt.show()
