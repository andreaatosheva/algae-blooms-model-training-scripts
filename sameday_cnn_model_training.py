import numpy as np
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from utils import ChlDataset, SimpleChlCNN
from datetime import datetime
import os
from huggingface_hub import hf_hub_download


timestamp = datetime.now().strftime("%Y%m%d_%H%M")

possible_paths = [
    'features_normalised.npy',
    'data/features_normalised.npy'
]

local_path = next((path for path in possible_paths if os.path.exists(path)), None)

if local_path:
    print(f"Loading features from local path: {local_path}")
    features_norm = np.load(local_path)
else:
    print("Downloading features from Hugging Face Hub...")
    features_path = hf_hub_download(
        repo_id = "andreaatosheva/model",
        filename = "model/features_normalised.npy",
        repo_type = "dataset"
    )
    features_norm = np.load(features_path)
n_samples = features_norm.shape[0]
indices = np.arange(n_samples)
train_idx, temp_idx = train_test_split(indices, test_size=0.30, random_state=42)
val_idx, test_idx = train_test_split(temp_idx, test_size=0.50, random_state=42)


X_train = features_norm[train_idx, 1:, :, :]
y_train = features_norm[train_idx, 0, :, :]

X_val = features_norm[val_idx, 1:, :, :]
y_val = features_norm[val_idx, 0, :, :]

X_test = features_norm[test_idx, 1:, :, :]
y_test = features_norm[test_idx, 0, :, :]



train_ds = ChlDataset(X_train, y_train)
val_ds = ChlDataset(X_val, y_val)
test_ds = ChlDataset(X_test, y_test)

train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Using device:", device)


model = SimpleChlCNN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, 
    mode='min', 
    factor=0.5, 
    patience=3
)

n_epochs   = 100
best_val_loss = float('inf')
train_losses  = []
val_losses    = []
lr_history    = []


for epoch in range(n_epochs):
    
    model.train()
    batch_losses = []
    
    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        
        optimizer.zero_grad()
        predictions = model(X_batch)
        loss = criterion(predictions, y_batch)
        loss.backward()
        optimizer.step()
        
        batch_losses.append(loss.item())
    
    train_loss = np.mean(batch_losses)
    
    # Validation
    model.eval()
    val_batch_losses = []
    
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            val_batch_losses.append(loss.item())
    
    val_loss = np.mean(val_batch_losses)
    
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    
    scheduler.step(val_loss)
    current_lr = optimizer.param_groups[0]['lr']
    lr_history.append(current_lr)
    
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), f'./cnn_{timestamp}.pth')
        saved = "✓ saved"
    else:
        saved = ""
    
    print(f"Epoch {epoch+1:3d}/{n_epochs} — train loss: {train_loss:.5f}, val loss: {val_loss:.5f} {saved}")

print(f"\nBest validation loss: {best_val_loss:.5f}")




fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))

ax1.plot(train_losses, label='Train loss')
ax1.plot(val_losses, label='Val loss')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('MSE Loss')
ax1.set_title('Training curves')
ax1.legend()

ax2.plot(lr_history, color='green')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Learning Rate')
ax2.set_title('Learning Rate Schedule')

plt.tight_layout()
plt.savefig(f'training_curves_{timestamp}.png')
plt.close()
