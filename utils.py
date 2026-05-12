import xarray as xr
import numpy as np
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import torch.nn.functional as F


class ChlDataset(Dataset):
    def __init__(self, X, y):
        X = np.nan_to_num(X, nan=0.0)
        y = np.nan_to_num(y, nan=0.0)
        
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
    


class SimpleChlCNN(nn.Module):
    def __init__(self):
        super(SimpleChlCNN, self).__init__()
        
        # Encoder - extract features
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=8, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )
        
        # Output layer - back to 1 channel (CHL)
        self.output = nn.Conv2d(in_channels=128, out_channels=1, kernel_size=1)
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.output(x)
        return x.squeeze(1)  
    
    
class DoubleConvOpt(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)

def pad_to_match(x, target):
    dh = target.shape[2] - x.shape[2]
    dw = target.shape[3] - x.shape[3]
    return F.pad(x, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2])


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.block(x)
    
    
class UNetChl(nn.Module):
    def __init__(self, in_channels=8, features=[32, 64, 128, 256]):
        super().__init__()
        
        # Encoder
        self.enc1 = DoubleConv(in_channels, features[0])
        self.enc2 = DoubleConv(features[0], features[1])
        self.enc3 = DoubleConv(features[1], features[2])
        self.enc4 = DoubleConv(features[2], features[3])
        
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Bottleneck
        self.bottleneck = DoubleConv(features[3], features[3] * 2)
        
        # Decoder
        self.up4 = nn.ConvTranspose2d(features[3] * 2, features[3], kernel_size=2, stride=2)
        self.dec4 = DoubleConv(features[3] * 2, features[3])
        
        self.up3 = nn.ConvTranspose2d(features[3], features[2], kernel_size=2, stride=2)
        self.dec3 = DoubleConv(features[2] * 2, features[2])
        
        self.up2 = nn.ConvTranspose2d(features[2], features[1], kernel_size=2, stride=2)
        self.dec2 = DoubleConv(features[1] * 2, features[1])
        
        self.up1 = nn.ConvTranspose2d(features[1], features[0], kernel_size=2, stride=2)
        self.dec1 = DoubleConv(features[0] * 2, features[0])
        
        # Output
        self.output = nn.Conv2d(features[0], 1, kernel_size=1)
    
    def pad_to_match(self, x, target):
        """Pad x to match target spatial dimensions"""
        diff_h = target.shape[2] - x.shape[2]
        diff_w = target.shape[3] - x.shape[3]
        x = F.pad(x, [diff_w // 2, diff_w - diff_w // 2,
                       diff_h // 2, diff_h - diff_h // 2])
        return x
    
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        
        # Bottleneck
        b = self.bottleneck(self.pool(e4))
        
        # Decoder with skip connections and padding
        d4 = self.up4(b)
        d4 = self.pad_to_match(d4, e4)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))
        
        d3 = self.up3(d4)
        d3 = self.pad_to_match(d3, e3)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        
        d2 = self.up2(d3)
        d2 = self.pad_to_match(d2, e2)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        
        d1 = self.up1(d2)
        d1 = self.pad_to_match(d1, e1)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        
        return self.output(d1).squeeze(1)


def gradient_loss(pred, target):
    if pred.dim() == 3:
        pred   = pred.unsqueeze(1)
        target = target.unsqueeze(1)
    pred_dx   = pred[:, :, :, 1:]  - pred[:, :, :, :-1]
    pred_dy   = pred[:, :, 1:, :]  - pred[:, :, :-1, :]
    tgt_dx    = target[:, :, :, 1:]  - target[:, :, :, :-1]
    tgt_dy    = target[:, :, 1:, :]  - target[:, :, :-1, :]
    return (F.l1_loss(pred_dx, tgt_dx) + F.l1_loss(pred_dy, tgt_dy))

def combined_loss(pred, target, mse_weight=1.0, grad_weight=0.1):
    mse  = nn.MSELoss()(pred, target)
    grad = gradient_loss(pred, target)
    return mse_weight * mse + grad_weight * grad

class ConvLSTMCell(nn.Module):
    """
    A single ConvLSTM cell operating on spatial feature maps.
    Gates are computed with convolutions so spatial structure is preserved.
    """
    def __init__(self, in_channels, hidden_channels, kernel_size=3):
        super().__init__()
        pad = kernel_size // 2
        self.hidden_channels = hidden_channels
        # All four gates in one conv for efficiency
        self.gates = nn.Conv2d(
            in_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size, padding=pad
        )

    def forward(self, x, h, c):
        combined = torch.cat([x, h], dim=1)
        gates = self.gates(combined)
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

    def init_hidden(self, batch, H, W, device):
        return (
            torch.zeros(batch, self.hidden_channels, H, W, device=device),
            torch.zeros(batch, self.hidden_channels, H, W, device=device),
        )

class ConvLSTMEncoder(nn.Module):
    """
    Processes the 3 past timesteps sequentially.

    Input:  (batch, T, C_per_step, H, W)  e.g. (B, 3, 9, 155, 130)
    Output: final hidden state (batch, hidden_channels, H, W)

    This replaces naive channel-stacking and lets the model learn
    *how CHL and forcing variables evolved* over the 3 days,
    not just their snapshot values.
    """
    def __init__(self, in_channels_per_step=9, hidden_channels=64):
        super().__init__()
        # Project each timestep to a richer representation first
        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels_per_step, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
        )
        self.cell = ConvLSTMCell(hidden_channels, hidden_channels)

    def forward(self, x):
        # x: (batch, T, C, H, W)
        B, T, C, H, W = x.shape
        h, c = self.cell.init_hidden(B, H, W, x.device)
        for t in range(T):
            xt = self.input_proj(x[:, t])  # (B, hidden, H, W)
            h, c = self.cell(xt, h, c)
        return h  # final hidden state encodes temporal dynamics

class ConvLSTMUNet(nn.Module):
    """
    ConvLSTM temporal encoder → UNet spatial decoder.

    Input:  (batch, 27, H, W)  — reshaped internally to (batch, 3, 9, H, W)
    Output: (batch, 3,  H, W)  — CHL at t+1, t+2, t+3

    Why this helps with blurriness vs. plain UNet:
    - The ConvLSTM sees each day as a coherent state update, learning
        physical dynamics (upwelling, bloom growth) rather than static patterns.
    - This gives sharper predictions at bloom boundaries and coastal zones
        where CHL changes between days.
    - The UNet decoder still gets full-resolution skip connections for detail.
    """
    def __init__(self,
                 vars_per_step=9,
                 n_steps=3,
                 out_channels=3,
                 lstm_hidden=64,
                 features=[64, 128, 256]):
        super().__init__()
        self.vars_per_step = vars_per_step
        self.n_steps = n_steps

        # Temporal encoder
        self.temporal_enc = ConvLSTMEncoder(vars_per_step, lstm_hidden)

        # UNet encoder from temporal features
        f = features
        self.enc1 = DoubleConvOpt(lstm_hidden, f[0])
        self.enc2 = DoubleConvOpt(f[0], f[1])
        self.enc3 = DoubleConvOpt(f[1], f[2])
        self.pool = nn.MaxPool2d(2, 2)

        # Bottleneck
        self.bottleneck = DoubleConvOpt(f[2], f[2] * 2, dropout=0.3)

        # Decoder
        self.up3  = nn.ConvTranspose2d(f[2] * 2, f[2], 2, stride=2)
        self.dec3 = DoubleConvOpt(f[2] * 2, f[2])

        self.up2  = nn.ConvTranspose2d(f[2], f[1], 2, stride=2)
        self.dec2 = DoubleConvOpt(f[1] * 2, f[1])

        self.up1  = nn.ConvTranspose2d(f[1], f[0], 2, stride=2)
        self.dec1 = DoubleConvOpt(f[0] * 2, f[0])

        self.output = nn.Conv2d(f[0], out_channels, 1)

    def forward(self, x):
        # Reshape: (B, 27, H, W) → (B, 3, 9, H, W)
        B, C, H, W = x.shape
        x_seq = x.view(B, self.n_steps, self.vars_per_step, H, W)

        # Temporal encoding — produces (B, lstm_hidden, H, W)
        temporal_feat = self.temporal_enc(x_seq)

        # Spatial encoder
        e1 = self.enc1(temporal_feat)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b  = self.bottleneck(self.pool(e3))

        # Decoder with skip connections
        d3 = self.up3(b);  d3 = pad_to_match(d3, e3)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3); d2 = pad_to_match(d2, e2)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2); d1 = pad_to_match(d1, e1)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.output(d1)
    
    
def ssim_loss(pred, target, window_size=7):
    """
    Structural Similarity loss — penalises blurry predictions directly.
    Operates per output day and averages.
    pred, target: (B, C, H, W)
    """
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    losses = []
    for c in range(pred.shape[1]):
        p = pred[:, c:c+1]
        t = target[:, c:c+1]
        pad = window_size // 2
        mu_p  = F.avg_pool2d(p, window_size, stride=1, padding=pad)
        mu_t  = F.avg_pool2d(t, window_size, stride=1, padding=pad)
        mu_pp = F.avg_pool2d(p * p, window_size, stride=1, padding=pad)
        mu_tt = F.avg_pool2d(t * t, window_size, stride=1, padding=pad)
        mu_pt = F.avg_pool2d(p * t, window_size, stride=1, padding=pad)
        sig_p  = mu_pp - mu_p ** 2
        sig_t  = mu_tt - mu_t ** 2
        sig_pt = mu_pt - mu_p * mu_t
        ssim_map = ((2 * mu_p * mu_t + C1) * (2 * sig_pt + C2)) / \
                   ((mu_p**2 + mu_t**2 + C1) * (sig_p + sig_t + C2))
        losses.append(1 - ssim_map.mean())
    return torch.stack(losses).mean()


def spectral_loss(pred, target):
    """
    FFT-based loss in frequency domain.
    Penalises missing high-frequency content (edges, fine spatial structure).
    pred, target: (B, C, H, W)
    """
    pred_fft   = torch.fft.rfft2(pred,   norm='ortho')
    target_fft = torch.fft.rfft2(target, norm='ortho')
    pred_mag   = torch.abs(pred_fft)
    target_mag = torch.abs(target_fft)
    return F.l1_loss(pred_mag, target_mag)



def sharpness_loss(pred, target,
                mse_w=1.0,
                grad_w=0.2,
                ssim_w=0.3,
                spectral_w=0.1,
                day_weights=(0.5, 0.3, 0.2)):
    w = torch.tensor(day_weights, device=pred.device)

    mse_days = torch.stack([
        F.mse_loss(pred[:, i], target[:, i]) for i in range(3)
    ])
    mse = (w * mse_days).sum()

    grad = gradient_loss(pred, target)
    ssim = ssim_loss(pred, target)
    spec = spectral_loss(pred, target)

    # Guard each component individually
    if torch.isnan(spec): spec = torch.tensor(0.0, device=pred.device)
    if torch.isnan(ssim): ssim = torch.tensor(0.0, device=pred.device)
    if torch.isnan(grad): grad = torch.tensor(0.0, device=pred.device)
    if torch.isnan(mse):  mse  = torch.tensor(0.0, device=pred.device)

    return mse_w * mse + grad_w * grad + ssim_w * ssim + spectral_w * spec


class ChlMultiOutDataset(Dataset):
    def __init__(self, X, y, augment=False):
        self.X = torch.FloatTensor(np.nan_to_num(X, nan=0.0))
        self.y = torch.FloatTensor(np.nan_to_num(y, nan=0.0))
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x, y = self.X[idx], self.y[idx]
        if self.augment:
            if torch.rand(1) > 0.5:
                x = torch.flip(x, dims=[-1]); y = torch.flip(y, dims=[-1])
            if torch.rand(1) > 0.5:
                x = torch.flip(x, dims=[-2]); y = torch.flip(y, dims=[-2])
        return x, y
    
    
class ResDoubleConv(nn.Module):
    """DoubleConv with residual connection for better gradient flow."""
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        if dropout > 0:
            self.conv.add_module('dropout', nn.Dropout2d(dropout))
        # 1x1 conv to match channels for residual if needed
        self.residual = nn.Conv2d(in_channels, out_channels, 1) \
            if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        return self.conv(x) + self.residual(x)

class SqueezeExcitation(nn.Module):
    """
    Channel attention block (SE block).
    Learns to re-weight feature channels — helps the bottleneck focus
    on the most informative variable combinations.
    """
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.se(x).view(x.shape[0], x.shape[1], 1, 1)
        return x * w


class TemporalAttention(nn.Module):
    """
    Spatial-temporal attention across T past timesteps.

    For each spatial location (h, w), learns a weighted combination
    of the T timestep features. This is more flexible than ConvLSTM
    because it can directly attend to any past day regardless of order.

    Input:  (B, T, C, H, W)
    Output: (B, C_out, H, W)  — attended temporal summary
    """
    def __init__(self, in_channels_per_step, out_channels, n_steps=3):
        super().__init__()
        self.n_steps = n_steps

        # Project each timestep independently
        self.step_proj = nn.Sequential(
            nn.Conv2d(in_channels_per_step, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Attention scoring: for each position, score each timestep
        self.attn_score = nn.Conv2d(out_channels * n_steps, n_steps, 1)

    def forward(self, x):
        # x: (B, T, C, H, W)
        B, T, C, H, W = x.shape

        # Project each timestep
        step_features = []
        for t in range(T):
            feat = self.step_proj(x[:, t])  # (B, out_channels, H, W)
            step_features.append(feat)

        # Concatenate all timesteps for attention scoring
        stacked = torch.cat(step_features, dim=1)  # (B, T*out_channels, H, W)

        # Compute attention weights per spatial location
        attn_logits = self.attn_score(stacked)          # (B, T, H, W)
        attn_weights = F.softmax(attn_logits, dim=1)    # normalise over T

        # Weighted sum of timestep features
        out = torch.zeros_like(step_features[0])
        for t in range(T):
            out = out + attn_weights[:, t:t+1] * step_features[t]

        return out  # (B, out_channels, H, W)

def pad_to_match(x, target):
    dh = target.shape[2] - x.shape[2]
    dw = target.shape[3] - x.shape[3]
    return F.pad(x, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2])


class TAUNet(nn.Module):
    """
    Temporal Attention UNet for multi-step CHL forecasting.

    Input:  (B, 27, H, W)  — reshaped to (B, 3, 9, H, W) internally
    Output: (B, 3,  H, W)  — CHL at t+1, t+2, t+3

    Architecture:
    TemporalAttention → 4-level UNet encoder → SE bottleneck → 4-level decoder

    Why better than ConvLSTMUNet:
    - Attention can directly weight any past day, not just the last hidden state
    - 4-level encoder/decoder (vs 3) gives more spatial resolution hierarchy
    - Residual connections throughout prevent vanishing gradients
    - SE block in bottleneck focuses on relevant feature combinations
    """
    def __init__(self,
                vars_per_step=9,
                n_steps=3,
                out_channels=3,
                temporal_hidden=64,
                features=[32, 64, 128, 256]):
        super().__init__()
        self.vars_per_step = vars_per_step
        self.n_steps = n_steps

        # Temporal attention encoder
        self.temporal_attn = TemporalAttention(vars_per_step, temporal_hidden, n_steps)

        # 4-level UNet encoder
        f = features
        self.enc1 = ResDoubleConv(temporal_hidden, f[0])
        self.enc2 = ResDoubleConv(f[0], f[1])
        self.enc3 = ResDoubleConv(f[1], f[2])
        self.enc4 = ResDoubleConv(f[2], f[3])
        self.pool = nn.MaxPool2d(2, 2)

        # Bottleneck with SE channel attention
        self.bottleneck = nn.Sequential(
            ResDoubleConv(f[3], f[3] * 2, dropout=0.3),
            SqueezeExcitation(f[3] * 2),
        )

        # 4-level decoder
        self.up4  = nn.ConvTranspose2d(f[3] * 2, f[3], 2, stride=2)
        self.dec4 = ResDoubleConv(f[3] * 2, f[3])

        self.up3  = nn.ConvTranspose2d(f[3], f[2], 2, stride=2)
        self.dec3 = ResDoubleConv(f[2] * 2, f[2])

        self.up2  = nn.ConvTranspose2d(f[2], f[1], 2, stride=2)
        self.dec2 = ResDoubleConv(f[1] * 2, f[1])

        self.up1  = nn.ConvTranspose2d(f[1], f[0], 2, stride=2)
        self.dec1 = ResDoubleConv(f[0] * 2, f[0])

        self.output = nn.Conv2d(f[0], out_channels, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        x_seq = x.view(B, self.n_steps, self.vars_per_step, H, W)

        # Temporal attention — (B, temporal_hidden, H, W)
        t_feat = self.temporal_attn(x_seq)

        # Encoder
        e1 = self.enc1(t_feat)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b = self.bottleneck(self.pool(e4))

        # Decoder with skip connections
        d4 = self.up4(b);  d4 = pad_to_match(d4, e4)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = self.up3(d4); d3 = pad_to_match(d3, e3)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3); d2 = pad_to_match(d2, e2)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2); d1 = pad_to_match(d1, e1)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.output(d1)

