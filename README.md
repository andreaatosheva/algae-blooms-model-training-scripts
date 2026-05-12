# Baltic Sea Chlorophyll-a Prediction - Training Scripts

CNN-based models for predicting chlorophyll-a (CHL) concentrations in a subregion of the Baltic Sea, trained on daily satellite and reanalysis data from 2014 to 2024.

---

## Repository Structure

```
├── utils.py                              # All model architectures, datasets, and loss functions
├── sameday_cnn_model_training.py         # Simple CNN — same-day CHL prediction
├── sameday_unet_model_training.py        # UNet — same-day CHL prediction
├── tomorrow_unet_model_training.py       # UNet — next-day CHL prediction (t+1)
├── model_training_ConvLSTMUNet.py        # ConvLSTM-UNet — 3-day forecast (t+1, t+2, t+3)
├── model_training_TA_UNet.py             # TA-UNet with sharpness loss — 3-day forecast
├── model_training_TAUnet_gradient.py     # TA-UNet with weighted forecast loss — 3-day forecast
└── requirements.txt
```

---

## Setup

**Requirements:** Python >= 3.13

```bash
pip install -r requirements.txt
```

---

## Data

The input data is a normalised numpy array of shape `(n_days, 9, 155, 130)` containing 9 daily variables over a 155×130 spatial grid covering a subregion of the Baltic Sea.

**Variables (in order):**
| Index | Variable |
|-------|----------|
| 0 | Chlorophyll-a (CHL) |
| 1 | Nitrate (NO₃) |
| 2 | Phosphate (PO₄) |
| 3 | Ammonia (NH₄) |
| 4 | Dissolved oxygen (O₂) |
| 5 | Sea surface temperature (SST) |
| 6 | Solar radiation |
| 7 | Wind speed |
| 8 | Rainfall |

**Normalisation:** Min-max normalisation applied after log1p transformation on CHL. All variables are normalised to [0, 1].

The training scripts automatically download `features_normalised.npy` from HuggingFace if not found locally. To use a local copy, place it in the same directory as the script or in `data/features_normalised.npy`.

---

## Models

### Same-day Prediction

Both models take the 8 environmental variables (no CHL) as input and predict CHL for the same day.

**Simple CNN** (`sameday_cnn_model_training.py`)
- 3 convolutional layers with BatchNorm and ReLU
- Input: `(8, 155, 130)` — Output: `(155, 130)`
- Loss: MSE

**UNet** (`sameday_unet_model_training.py`)
- 4-level encoder-decoder with skip connections
- Input: `(8, 155, 130)` — Output: `(155, 130)`
- Loss: MSE

---

### Next-day Forecast (t+1)

**UNet** (`tomorrow_unet_model_training.py`)
- Same architecture as above but uses all 9 variables (including CHL) to predict CHL the following day
- Input: `(9, 155, 130)` — Output: `(155, 130)`
- Loss: MSE

---

### 3-day Forecast (t+1, t+2, t+3)

All three models use a sliding window of 3 past days as input (27 channels = 9 variables × 3 days) and predict CHL for the next 3 days simultaneously.

**ConvLSTM-UNet** (`model_training_ConvLSTMUNet.py`)
- ConvLSTM encoder processes 3 past days sequentially, preserving spatial structure
- 3-level UNet decoder
- Input: `(27, 155, 130)` — Output: `(3, 155, 130)`
- Loss: Sharpness loss (MSE + gradient + SSIM + spectral)

**TA-UNet with sharpness loss** (`model_training_TA_UNet.py`)
- Temporal attention encoder learns which past day is most informative per spatial location
- 4-level UNet decoder with residual connections and SE channel attention in bottleneck
- Input: `(27, 155, 130)` — Output: `(3, 155, 130)`
- Loss: Sharpness loss (MSE + gradient + SSIM + spectral)

**TA-UNet with weighted forecast loss** (`model_training_TAUnet_gradient.py`)
- Same architecture as above
- Input: `(27, 155, 130)` — Output: `(3, 155, 130)`
- Loss: Weighted MSE + gradient loss (t+1 weighted most heavily)
- **Best performing model** — MAE: 0.131, RMSE: 0.360, Corr: 0.974 at t+1

---

## Loss Functions

| Loss | Used in | Description |
|------|---------|-------------|
| `MSELoss` | CNN, UNet same-day, UNet t+1 | Standard mean squared error |
| `combined_loss` | — | MSE + gradient loss |
| `sharpness_loss` | ConvLSTM-UNet, TA-UNet | MSE + gradient + SSIM + spectral, weighted by forecast horizon |
| `weighted_forecast_loss` | TA-UNet gradient | Weighted MSE + gradient (w1=0.5, w2=0.3, w3=0.2 for t+1/t+2/t+3) |

---

## Training

All scripts use the same train/val/test split for reproducibility:

```python
train_test_split(indices, test_size=0.30, random_state=42)  # 70% train+val
train_test_split(temp_idx, test_size=0.50, random_state=42) # 15% val, 15% test
```

Run any script directly:

```bash
python sameday_unet_model_training.py
python model_training_TAUnet_gradient.py
```

Saved model checkpoints are named with a timestamp, e.g. `taunet_gradient_20260506_1533.pth`.

---

## Results

Evaluated on the test set in denormalised mg/m³ units (ocean pixels only):

| Model | t+1 MAE | t+1 RMSE | t+1 Corr | t+3 MAE | t+3 Corr |
|-------|---------|---------|---------|---------|---------|
| Simple CNN | — | — | — | — | — |
| UNet same-day | — | — | — | — | — |
| UNet t+1 | 0.131 | 0.367 | 0.974 | — | — |
| ConvLSTM-UNet | 0.162 | 0.486 | 0.953 | 0.220 | 0.919 |
| TA-UNet (sharpness) | 0.148 | 0.443 | 0.961 | 0.179 | 0.939 |
| **TA-UNet (weighted)** | **0.131** | **0.360** | **0.974** | **0.156** | **0.963** |

