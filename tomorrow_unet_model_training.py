import numpy as np
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from utils import ChlDataset, UNetChl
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

X = features_norm[:-1, :, :, :] 
y = features_norm[1:, 0, :, :] 

n_samples = len(X)
indices = np.arange(n_samples)

train_idx, temp_idx = train_test_split(indices, test_size=0.30, random_state=42)
val_idx, test_idx = train_test_split(temp_idx, test_size=0.50, random_state=42)

X_train = X[train_idx]
y_train = y[train_idx]
X_val   = X[val_idx]
y_val   = y[val_idx]

train_dataset = ChlDataset(X_train, y_train)
val_dataset   = ChlDataset(X_val,   y_val)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=16, shuffle=False)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model_unet_forecast = UNetChl(in_channels=9).to(device)

optimizer_unet = torch.optim.Adam(model_unet_forecast.parameters(), lr=1e-3)
criterion = nn.MSELoss()

scheduler_unet = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer_unet,
    mode='min',
    factor=0.5,
    patience=3
)


n_epochs = 60
best_val_loss = float('inf')
train_losses  = []
val_losses    = []
lr_history    = []

for epoch in range(n_epochs):
    
    model_unet_forecast.train()
    batch_losses = []
    
    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        
        optimizer_unet.zero_grad()
        outputs = model_unet_forecast(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer_unet.step()
        
        batch_losses.append(loss.item())
    
    avg_train_loss = np.mean(batch_losses)
    
    model_unet_forecast.eval()
    val_batch_losses = []
    
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            outputs = model_unet_forecast(X_batch)
            loss = criterion(outputs, y_batch)
            val_batch_losses.append(loss.item())
    
    avg_val_loss = np.mean(val_batch_losses)
    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)
    
    scheduler_unet.step(avg_val_loss)
    current_lr = optimizer_unet.param_groups[0]['lr']
    lr_history.append(current_lr)
    
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model_unet_forecast.state_dict(), f'./unet_forecast_{timestamp}.pth')
        saved = "✓ saved"
    else:
        saved = ""
    
    print(f"Epoch {epoch+1:3d}/{n_epochs} — train: {avg_train_loss:.5f}, val: {avg_val_loss:.5f}, lr: {current_lr:.6f} {saved}")

print(f"\nTraining complete. Best validation loss: {best_val_loss:.5f}")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))

ax1.plot(train_losses, label='Train loss')
ax1.plot(val_losses, label='Val loss')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('MSE Loss')
ax1.set_title('U-Net Training Curves')
ax1.legend()

ax2.plot(lr_history, color='green')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Learning Rate')
ax2.set_title('Learning Rate Schedule')

plt.tight_layout()
plt.savefig(f'training_curves_{timestamp}.png')
plt.close()

