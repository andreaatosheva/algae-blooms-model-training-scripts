import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from utils import ChlMultiOutDataset, ConvLSTMUNet, sharpness_loss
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

n_days = len(features_norm)
X_list = []
y_list = []

for i in range(3, n_days - 3):
    window = np.concatenate([
        features_norm[i-3, :, :, :].astype(np.float32),
        features_norm[i-2, :, :, :].astype(np.float32),
        features_norm[i-1, :, :, :].astype(np.float32),
    ], axis=0)
    
    target = np.stack([
        features_norm[i+1, 0, :, :].astype(np.float32),
        features_norm[i+2, 0, :, :].astype(np.float32),
        features_norm[i+3, 0, :, :].astype(np.float32),
    ], axis=0)

    X_list.append(window)
    y_list.append(target)

n_samples = len(X_list)

X = np.stack(X_list, axis=0) 
y = np.stack(y_list, axis=0) 


indices = np.arange(n_samples)
train_idx, temp_idx = train_test_split(indices, test_size=0.30, random_state=42)
val_idx, test_idx   = train_test_split(temp_idx, test_size=0.50, random_state=42)


X_train = X[train_idx]
y_train = y[train_idx]
X_val   = X[val_idx]
y_val   = y[val_idx]
X_test  = X[test_idx]
y_test  = y[test_idx]


train_dataset = ChlMultiOutDataset(X_train, y_train, augment=True)
val_dataset   = ChlMultiOutDataset(X_val, y_val, augment=False)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=32, shuffle=False)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model_multiout = ConvLSTMUNet(vars_per_step=9, n_steps=3, out_channels=3,
                            lstm_hidden=64, features=[64, 128, 256]).to(device)

optimizer = torch.optim.Adam(model_multiout.parameters(), lr=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.8, patience=5
)

n_epochs      = 120
best_val_loss = float('inf')
train_losses  = []
val_losses    = []
lr_history    = []

for epoch in range(n_epochs):

    model_multiout.train()
    batch_losses = []

    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        outputs = model_multiout(X_batch)
        loss = sharpness_loss(outputs, y_batch)
        if torch.isnan(loss):
            print(f"NaN loss detected!")
            print(f"outputs min: {outputs.min():.3f}, max: {outputs.max():.3f}")
            print(f"y_batch min: {y_batch.min():.3f}, max: {y_batch.max():.3f}")
            continue
        
        
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_multiout.parameters(), max_norm=1.0)
        optimizer.step()

        batch_losses.append(loss.item())
    if not batch_losses:
        break

    avg_train_loss = np.mean(batch_losses)

    model_multiout.eval()
    val_batch_losses = []

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            outputs = model_multiout(X_batch)
            loss = sharpness_loss(outputs, y_batch)
            val_batch_losses.append(loss.item())

    avg_val_loss = np.mean(val_batch_losses)
    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)

    scheduler.step(avg_val_loss)
    current_lr = optimizer.param_groups[0]['lr']
    lr_history.append(current_lr)

    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model_multiout.state_dict(), f'./convlstm_unet_{timestamp}.pth')
        saved = "✓ saved"
    else:
        saved = ""

    print(f"Epoch {epoch+1:3d}/{n_epochs} — train: {avg_train_loss:.5f}, val: {avg_val_loss:.5f}, lr: {current_lr:.6f} {saved}")

print(f"\nTraining complete. Best validation loss: {best_val_loss:.5f}")
