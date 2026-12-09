#!/usr/bin/env python3
"""
prepare_data.py — Run locally to generate:
  1. Real MNIST t-SNE embeddings (data/tsne_data.json)
  2. Trained diffusion model weights as plain JSON (data/model/weights.json)

Usage:
  conda activate dl_new
  python scripts/prepare_data.py

Requires ONLY: torch, torchvision, scikit-learn
  pip install torch torchvision scikit-learn
  (NO tensorflow, NO tensorflowjs needed)
"""
import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from sklearn.manifold import TSNE

# ============ CONFIG ============
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '..', 'data')
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(os.path.join(DATA_DIR, 'model'), exist_ok=True)

T = 300           # diffusion timesteps (matches JS)
EPOCHS = 30       # training epochs
BATCH_SIZE = 128
LR = 2e-4
TSNE_N = 1000     # number of points for t-SNE

print(f"Device: {DEVICE}")

# ============ STEP 1: t-SNE DATA ============
print("\n=== Step 1: Generating t-SNE embeddings ===")

dataset = torchvision.datasets.MNIST(root='/tmp/mnist_data', train=True, download=True)
print(f"MNIST loaded: {len(dataset)} samples")

indices = np.random.RandomState(42).choice(len(dataset), TSNE_N, replace=False)
images_flat = []
labels = []
pixels_list = []

for idx in indices:
    img, label = dataset[idx]
    arr = np.array(img)
    images_flat.append(arr.flatten() / 255.0)
    labels.append(int(label))
    pixels_list.append(arr.flatten().tolist())

images_flat = np.array(images_flat)
print(f"Running t-SNE on {TSNE_N} images...")
tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
embeddings = tsne.fit_transform(images_flat)
print("t-SNE done.")

points = []
for i in range(TSNE_N):
    points.append({
        'x': round(float(embeddings[i, 0]), 2),
        'y': round(float(embeddings[i, 1]), 2),
        'label': labels[i],
        'pixels': [int(p) for p in pixels_list[i]]
    })

bounds = {
    'xMin': round(float(embeddings[:, 0].min()), 2),
    'xMax': round(float(embeddings[:, 0].max()), 2),
    'yMin': round(float(embeddings[:, 1].min()), 2),
    'yMax': round(float(embeddings[:, 1].max()), 2),
}

tsne_path = os.path.join(DATA_DIR, 'tsne_data.json')
with open(tsne_path, 'w') as f:
    json.dump({'points': points, 'bounds': bounds}, f)
print(f"Saved {tsne_path} ({os.path.getsize(tsne_path) / 1024:.0f} KB)")

# ============ STEP 2: TRAIN DIFFUSION MODEL ============
print("\n=== Step 2: Training diffusion model ===")

# Noise schedule
beta_start, beta_end = 1e-4, 0.02
betas = torch.linspace(beta_start, beta_end, T).to(DEVICE)
alphas_val = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas_val, dim=0)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

# Small U-Net matching the TF.js architecture EXACTLY
class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Time embedding
        self.temb1 = nn.Linear(1, 64)
        self.temb2 = nn.Linear(64, 64)

        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU()
        )
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU()
        )
        self.pool2 = nn.MaxPool2d(2)

        # Bottleneck
        self.bot1 = nn.Sequential(nn.Conv2d(64, 128, 3, padding=1), nn.ReLU())
        self.tproj = nn.Conv2d(64, 128, 1)
        self.bot2 = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.ReLU())

        # Decoder
        self.up1 = nn.Upsample(scale_factor=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(128 + 64, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU()
        )

        self.up2 = nn.Upsample(scale_factor=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(64 + 32, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU()
        )

        self.out_conv = nn.Conv2d(32, 1, 1)

    def forward(self, x, t_norm):
        te = F.relu(self.temb1(t_norm))
        te = F.relu(self.temb2(te))

        e1 = self.enc1(x)
        p1 = self.pool1(e1)
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        b = self.bot1(p2)
        te_spatial = te.view(-1, 64, 1, 1)
        te_proj = self.tproj(te_spatial)
        b = b + te_proj
        b = self.bot2(b)

        u1 = self.up1(b)
        u1 = torch.cat([u1, e2], dim=1)
        d1 = self.dec1(u1)

        u2 = self.up2(d1)
        u2 = torch.cat([u2, e1], dim=1)
        d2 = self.dec2(u2)

        return self.out_conv(d2)

model = SmallUNet().to(DEVICE)
param_count = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {param_count:,}")

optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# Data
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # -> [-1, 1]
])
train_dataset = torchvision.datasets.MNIST(
    root='/tmp/mnist_data', train=True, download=True, transform=transform
)
train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, drop_last=True
)

# Training loop
for epoch in range(EPOCHS):
    total_loss = 0
    n_batches = 0

    for images, _ in train_loader:
        images = images.to(DEVICE)
        B = images.shape[0]

        t = torch.randint(0, T, (B,), device=DEVICE)
        t_norm = (t.float() / T).unsqueeze(1)

        noise = torch.randn_like(images)
        sqrt_ab = sqrt_alphas_cumprod[t].view(B, 1, 1, 1)
        sqrt_omb = sqrt_one_minus_alphas_cumprod[t].view(B, 1, 1, 1)
        noisy = sqrt_ab * images + sqrt_omb * noise

        predicted = model(noisy, t_norm)
        loss = F.mse_loss(predicted, noise)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    avg_loss = total_loss / n_batches
    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f}")

# Save PyTorch checkpoint
torch.save(model.state_dict(), os.path.join(DATA_DIR, 'model', 'pytorch_weights.pth'))
print("PyTorch weights saved.")

# ============ STEP 3: EXPORT WEIGHTS AS PLAIN JSON ============
print("\n=== Step 3: Exporting weights as plain JSON (no TF/tensorflowjs needed!) ===")

# Map PyTorch layer names -> TF.js layer names (must match diffusion-model.js)
# Format: 'pytorch_state_dict_key_prefix' -> 'tfjs_layer_name'
LAYER_MAP = {
    'temb1':    'temb1',
    'temb2':    'temb2',
    'enc1.0':   'enc1',
    'enc1.2':   'enc1b',
    'enc2.0':   'enc2',
    'enc2.2':   'enc2b',
    'bot1.0':   'bot1',
    'tproj':    'tproj',
    'bot2.0':   'bot2',
    'dec1.0':   'dec1',
    'dec1.2':   'dec1b',
    'dec2.0':   'dec2',
    'dec2.2':   'dec2b',
    'out_conv': 'out',
}

state = model.cpu().state_dict()
weights_export = {}

for pt_prefix, tf_name in LAYER_MAP.items():
    w_key = f"{pt_prefix}.weight"
    b_key = f"{pt_prefix}.bias"

    w = state[w_key].numpy()
    b = state[b_key].numpy()

    # Transpose weights: PyTorch -> TF convention
    if w.ndim == 4:
        # Conv2d: PyTorch [out_ch, in_ch, H, W] -> TF [H, W, in_ch, out_ch]
        w = w.transpose(2, 3, 1, 0)
    elif w.ndim == 2:
        # Linear/Dense: PyTorch [out, in] -> TF [in, out]
        w = w.T

    # Round to 6 decimals to reduce JSON size
    weights_export[tf_name] = {
        'w': w.round(6).tolist(),
        'b': b.round(6).tolist(),
        'w_shape': list(w.shape),
        'b_shape': list(b.shape),
    }

    print(f"  {pt_prefix} -> {tf_name}:  w{list(w.shape)}  b{list(b.shape)}")

weights_path = os.path.join(DATA_DIR, 'model', 'weights.json')
with open(weights_path, 'w') as f:
    json.dump(weights_export, f)

size_mb = os.path.getsize(weights_path) / (1024 * 1024)
print(f"\nSaved {weights_path} ({size_mb:.1f} MB)")

# Metadata
meta = {
    'T': T,
    'architecture': 'SmallUNet',
    'param_count': param_count,
    'epochs': EPOCHS,
    'input_shape': [28, 28, 1],
    'layer_names': list(LAYER_MAP.values()),
    'format': 'plain_json_transposed_for_tf',
    'notes': 'Conv2d: [H,W,in,out], Dense: [in,out], Bias: [out]. Load with DiffusionModel.loadWeights()'
}
with open(os.path.join(DATA_DIR, 'model', 'meta.json'), 'w') as f:
    json.dump(meta, f, indent=2)

print("\n=== Done! ===")
print(f"\nFiles in {DATA_DIR}:")
for root, dirs, files in os.walk(DATA_DIR):
    for fname in sorted(files):
        fpath = os.path.join(root, fname)
        rel = os.path.relpath(fpath, DATA_DIR)
        size = os.path.getsize(fpath)
        if size > 1024 * 1024:
            print(f"  {rel} ({size / (1024*1024):.1f} MB)")
        else:
            print(f"  {rel} ({size / 1024:.0f} KB)")

print(f"""
Next steps:
  1. Copy data/ folder to your diffusion-explorer/data/ directory
  2. Test locally: cd diffusion-explorer && python -m http.server 8000
  3. Open http://localhost:8000
  4. Push to GitHub Pages when ready!
""")