
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from model import Autoencoder

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Training Device:", device)

# Load processed data
data = np.load("models/processed_data.npz")

X_train = torch.tensor(
    data["X_train"],
    dtype=torch.float32
)

X_val = torch.tensor(
    data["X_val"],
    dtype=torch.float32
)

# Create DataLoader
dataset = TensorDataset(X_train)

loader = DataLoader(
    dataset,
    batch_size=256,
    shuffle=True
)

# Create model
model = Autoencoder(input_dim=X_train.shape[1]).to(device)

# Loss and optimizer
criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# Training
epochs = 30

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for (batch,) in loader:

        batch = batch.to(device)

        reconstructed = model(batch)

        loss = criterion(reconstructed, batch)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(loader)

    print(
        f"Epoch [{epoch+1}/{epochs}] "
        f"Loss: {average_loss:.6f}"
    )

# Save model
torch.save(
    model.cpu().state_dict(),
    "models/autoencoder.pth"
)

print("\nModel training completed!")
print("Model saved successfully!")
