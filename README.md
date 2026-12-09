# Diffusion Explorer

An interactive tutorial that shows how diffusion models generate images — not through the usual "add noise → denoise" perspective, but through **Langevin sampling and image space navigation**.

🌐 **[Live Demo](https://d23csa001.github.io/diffusion-explorer/)**

## What Makes This Different

Most diffusion model tutorials focus on the denoising perspective (Pillar 1). This tutorial shows **Pillar 2: Langevin Sampling** — that image generation is fundamentally the same process as rolling a dice.

### Interactive Demos

1. **Sampling Primer** — Sample from uniform, Gaussian, and mixture distributions
2. **Score Function Visualizer** — See ∇log p(x) arrows pointing toward high-density regions
3. **Langevin Sampling** — Watch particles converge to target distributions in real-time
4. **Noise Ablation** — See what happens when you remove noise (samples collapse to peaks)
5. **MNIST Image Space** — Explore 784-dimensional image space projected to 2D via t-SNE
6. **Real-Time Generation** — Watch a diffusion model generate digits step by step
7. **Score vs Noise Decomposition** — See the "logical artist" and "creative artist" at work

## Setup

### Quick Start (Synthetic Data)
```bash
# Just open index.html — works with synthetic demo data included
# Or serve locally:
python -m http.server 8000
# Open http://localhost:8000
```

### Full Setup (Real MNIST + Trained Model)
```bash
# Install dependencies
pip install torch torchvision scikit-learn tensorflowjs

# Generate real t-SNE data and train the model (~20 min on GPU)
python scripts/prepare_data.py

# Serve
python -m http.server 8000
```

### Deploy to GitHub Pages
```bash
git init
git add .
git commit -m "Initial commit: Diffusion Explorer"
git remote add origin https://github.com/D23CSA001/diffusion-explorer.git
git push -u origin main
# Enable GitHub Pages in repo Settings → Pages → Source: main branch
```

## Tech Stack

- **HTML/CSS/JS** — No build step, no framework, just static files
- **TensorFlow.js** — Runs the diffusion model in the browser (inference)
- **Canvas API** — All visualizations are native canvas (no D3 dependency)
- **MathJax** — Renders LaTeX equations

## Project Structure

```
diffusion-explorer/
├── index.html              # Main page
├── css/style.css           # Styles
├── js/
│   ├── distributions.js    # PDF, score functions for toy distributions
│   ├── demos-sampling.js   # Sampling demo
│   ├── demos-score.js      # Score function visualization
│   ├── demos-langevin.js   # Langevin sampling + noise ablation
│   ├── demos-image-space.js # MNIST t-SNE visualization
│   ├── diffusion-model.js  # TF.js U-Net + DDPM sampling
│   ├── demos-generate.js   # Generation, decomposition, ablation demos
│   └── main.js             # Init, nav, responsive
├── data/
│   ├── tsne_data.json      # t-SNE embeddings (synthetic or real)
│   └── model/              # TF.js model weights (after training)
├── scripts/
│   └── prepare_data.py     # Train model + generate real t-SNE data
└── README.md
```

## Credits

- Inspired by the "two-pillar framework" for understanding diffusion models
- MNIST dataset by Yann LeCun et al.
- Built at CSIR-IHBT, Palampur
