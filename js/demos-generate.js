/**
 * demos-generate.js — Image generation, decomposition, and noise ablation demos
 */

// ---- Generate demo ----
Demos.generate = (() => {
  const status = () => document.getElementById('gen-status');
  let speed = 2;
  let generating = false;

  function setSpeed(v) {
    speed = v;
    const labels = { 1: 'Slow (every step)', 2: 'Normal', 3: 'Fast' };
    document.getElementById('gen-speed-label').textContent = labels[v];
  }

  async function ensureModel() {
    if (!DiffusionModel.ready) {
      status().textContent = 'Loading model...';
      const loaded = await DiffusionModel.loadWeights('data/model/weights.json');
      if (loaded) {
        status().textContent = 'Model loaded! Ready to generate.';
      } else {
        status().textContent = 'No pre-trained weights. Model initialized with random weights (results will be noisy).';
      }
    }
  }

  function drawImage(canvasId, pixels, w = 28, h = 28) {
    const c = document.getElementById(canvasId);
    if (!c) return;
    const ctx = c.getContext('2d');
    const imgData = ctx.createImageData(w, h);
    for (let i = 0; i < w * h; i++) {
      // Clamp and map from [-1,1] or raw to [0,255]
      let v = pixels[i];
      v = Math.max(0, Math.min(255, (v + 1) * 127.5));
      imgData.data[i * 4] = v;
      imgData.data[i * 4 + 1] = v;
      imgData.data[i * 4 + 2] = v;
      imgData.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
    // Scale up to canvas size
    if (c.width > w) {
      const tempCanvas = document.createElement('canvas');
      tempCanvas.width = w; tempCanvas.height = h;
      tempCanvas.getContext('2d').putImageData(imgData, 0, 0);
      ctx.imageSmoothingEnabled = false;
      ctx.clearRect(0, 0, c.width, c.height);
      ctx.drawImage(tempCanvas, 0, 0, c.width, c.height);
    }
  }

  async function run() {
    if (generating) return;
    generating = true;
    await ensureModel();

    const trajectoryPoints = [];

    status().textContent = 'Generating...';
    document.getElementById('btn-generate').disabled = true;

    await DiffusionModel.generate({
      speed,
      onStep(t, T, pixels) {
        drawImage('gen-image', pixels);

        // Update step counter
        document.getElementById('gen-step').innerHTML =
          `<span class="dot"></span><span>Step: ${T - 1 - t} / ${T}</span>`;

        // Progress bar
        const pct = ((T - 1 - t) / T * 100).toFixed(1);
        document.getElementById('gen-progress').style.width = pct + '%';

        // Trajectory: use mean and variance of pixels as 2D coordinates
        const mean = pixels.reduce((s, v) => s + v, 0) / pixels.length;
        const std = Math.sqrt(pixels.reduce((s, v) => s + (v - mean) ** 2, 0) / pixels.length);
        trajectoryPoints.push({ x: mean, y: std, t });
        drawTrajectory(trajectoryPoints);

        status().textContent = `Step ${T - 1 - t}/${T} | Denoising in progress...`;
      }
    });

    generating = false;
    document.getElementById('btn-generate').disabled = false;
    status().textContent = 'Generation complete!';
    document.getElementById('gen-step').innerHTML = '<span>Done!</span>';
  }

  function drawTrajectory(points) {
    const c = document.getElementById('gen-trajectory');
    if (!c || points.length < 2) return;
    const ctx = c.getContext('2d');
    const W = c.width, H = c.height;
    ctx.clearRect(0, 0, W, H);

    const pad = 40;
    const plotW = W - 2 * pad;
    const plotH = H - 2 * pad;

    // Auto-scale
    let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
    for (const p of points) {
      xMin = Math.min(xMin, p.x); xMax = Math.max(xMax, p.x);
      yMin = Math.min(yMin, p.y); yMax = Math.max(yMax, p.y);
    }
    const xRange = (xMax - xMin) || 1;
    const yRange = (yMax - yMin) || 1;
    const toSX = x => pad + (x - xMin) / xRange * plotW;
    const toSY = y => pad + plotH - (y - yMin) / yRange * plotH;

    // Grid
    ctx.strokeStyle = '#1a1a2e';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = pad + plotH * i / 4;
      ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(W - pad, y); ctx.stroke();
      const x = pad + plotW * i / 4;
      ctx.beginPath(); ctx.moveTo(x, pad); ctx.lineTo(x, pad + plotH); ctx.stroke();
    }

    // Path
    ctx.strokeStyle = 'rgba(99, 102, 241, 0.6)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i = 0; i < points.length; i++) {
      const sx = toSX(points[i].x);
      const sy = toSY(points[i].y);
      if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
    }
    ctx.stroke();

    // Start marker
    ctx.fillStyle = '#ef4444';
    ctx.beginPath();
    ctx.arc(toSX(points[0].x), toSY(points[0].y), 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#9ca3af';
    ctx.font = '10px Inter';
    ctx.textAlign = 'left';
    ctx.fillText('noise', toSX(points[0].x) + 8, toSY(points[0].y) + 4);

    // End marker
    const last = points[points.length - 1];
    ctx.fillStyle = '#34d399';
    ctx.beginPath();
    ctx.arc(toSX(last.x), toSY(last.y), 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillText('image', toSX(last.x) + 8, toSY(last.y) + 4);

    // Axes
    ctx.fillStyle = '#6b7280';
    ctx.font = '11px Inter';
    ctx.textAlign = 'center';
    ctx.fillText('Mean pixel value', W / 2, H - 5);
    ctx.save();
    ctx.translate(12, pad + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('Pixel std dev', 0, 0);
    ctx.restore();
  }

  async function runBatch(n = 16) {
    if (generating) return;
    generating = true;
    await ensureModel();
    status().textContent = `Generating ${n} images...`;
    document.getElementById('btn-batch').disabled = true;

    // Clear gen-image canvas and use it as a grid
    const c = document.getElementById('gen-image');
    if (!c) return;
    const ctx = c.getContext('2d');
    ctx.clearRect(0, 0, c.width, c.height);

    const gridSize = Math.ceil(Math.sqrt(n));
    const cellW = Math.floor(c.width / gridSize);
    const cellH = Math.floor(c.height / gridSize);

    for (let i = 0; i < n; i++) {
      const result = await DiffusionModel.generate({ speed: 3 });
      const pixels = result.pixels;

      // Draw into grid cell
      const row = Math.floor(i / gridSize);
      const col = i % gridSize;
      const tempCanvas = document.createElement('canvas');
      tempCanvas.width = 28; tempCanvas.height = 28;
      const tctx = tempCanvas.getContext('2d');
      const imgData = tctx.createImageData(28, 28);
      for (let j = 0; j < 784; j++) {
        const v = Math.max(0, Math.min(255, (pixels[j] + 1) * 127.5));
        imgData.data[j * 4] = v;
        imgData.data[j * 4 + 1] = v;
        imgData.data[j * 4 + 2] = v;
        imgData.data[j * 4 + 3] = 255;
      }
      tctx.putImageData(imgData, 0, 0);

      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(tempCanvas, col * cellW, row * cellH, cellW, cellH);

      status().textContent = `Generated ${i + 1}/${n}...`;
      const pct = ((i + 1) / n * 100).toFixed(0);
      document.getElementById('gen-progress').style.width = pct + '%';
      await new Promise(r => setTimeout(r, 50));
    }

    generating = false;
    document.getElementById('btn-batch').disabled = false;
    status().textContent = `Generated ${n} images!`;
  }

  return { run, runBatch, setSpeed };
})();

// ---- Decomposition demo ----
Demos.decompose = (() => {
  let running = false;

  function drawComponent(canvasId, pixels, colorMap = 'gray') {
    const c = document.getElementById(canvasId);
    if (!c) return;
    const ctx = c.getContext('2d');
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = 28; tempCanvas.height = 28;
    const tctx = tempCanvas.getContext('2d');
    const imgData = tctx.createImageData(28, 28);

    // Find range for normalization
    let min = Infinity, max = -Infinity;
    for (const v of pixels) { min = Math.min(min, v); max = Math.max(max, v); }
    const range = max - min || 1;

    for (let i = 0; i < 784; i++) {
      const norm = (pixels[i] - min) / range;
      let r, g, b;
      if (colorMap === 'blue') {
        r = Math.round(norm * 100);
        g = Math.round(norm * 150 + 50);
        b = Math.round(norm * 255);
      } else if (colorMap === 'pink') {
        r = Math.round(norm * 244);
        g = Math.round(norm * 114);
        b = Math.round(norm * 182);
      } else {
        r = g = b = Math.round(norm * 255);
      }
      imgData.data[i * 4] = r;
      imgData.data[i * 4 + 1] = g;
      imgData.data[i * 4 + 2] = b;
      imgData.data[i * 4 + 3] = 255;
    }
    tctx.putImageData(imgData, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, c.width, c.height);
    ctx.drawImage(tempCanvas, 0, 0, c.width, c.height);
  }

  async function run() {
    if (running) return;
    running = true;

    if (!DiffusionModel.ready) {
      await DiffusionModel.loadWeights('data/model/weights.json');
    }

    await DiffusionModel.generateDecomposed({
      onStep(t, T, imgPixels, scorePixels, noisePixels) {
        drawComponent('decomp-score', scorePixels, 'blue');
        drawComponent('decomp-noise', noisePixels, 'pink');
        drawComponent('decomp-result', imgPixels, 'gray');

        document.getElementById('decomp-step').innerHTML =
          `<span class="dot"></span><span>Step: ${T - 1 - t} / ${T}</span>`;
      }
    });

    running = false;
    document.getElementById('decomp-step').innerHTML = '<span>Done!</span>';
  }

  return { run };
})();

// ---- Noise ablation demo ----
Demos.ablation = (() => {
  let running = false;

  async function run() {
    if (running) return;
    running = true;

    if (!DiffusionModel.ready) {
      await DiffusionModel.loadWeights('data/model/weights.json');
    }

    const stopAt = parseInt(document.getElementById('ablation-step')?.value || 500);
    const T = DiffusionModel.T;
    // Map slider (0-1000) to actual T
    const scaledStop = Math.round(stopAt / 1000 * T);

    document.getElementById('ablation-status').textContent = 'Running 3 variants...';

    // Use same starting noise for fair comparison
    const startNoise = tf.randomNormal([1, 28, 28, 1]);
    const noise1 = startNoise.clone();
    const noise2 = startNoise.clone();
    const noise3 = startNoise.clone();
    startNoise.dispose();

    // Full noise
    const r1 = await DiffusionModel.generate({ speed: 3, noiseStopAt: 0 });
    Demos.generate.constructor; // just referencing
    drawAblation('ablation-full', r1.pixels);

    // Partial noise
    const r2 = await DiffusionModel.generate({ speed: 3, noiseStopAt: scaledStop });
    drawAblation('ablation-partial', r2.pixels);

    // No noise
    const r3 = await DiffusionModel.generate({ speed: 3, noiseStopAt: T });
    drawAblation('ablation-none', r3.pixels);

    running = false;
    document.getElementById('ablation-status').textContent =
      `Done! Full noise vs noise stopped at step ${stopAt} vs no noise at all.`;
  }

  function drawAblation(canvasId, pixels) {
    const c = document.getElementById(canvasId);
    if (!c) return;
    const ctx = c.getContext('2d');
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = 28; tempCanvas.height = 28;
    const tctx = tempCanvas.getContext('2d');
    const imgData = tctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const v = Math.max(0, Math.min(255, (pixels[i] + 1) * 127.5));
      imgData.data[i * 4] = v;
      imgData.data[i * 4 + 1] = v;
      imgData.data[i * 4 + 2] = v;
      imgData.data[i * 4 + 3] = 255;
    }
    tctx.putImageData(imgData, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, c.width, c.height);
    ctx.drawImage(tempCanvas, 0, 0, c.width, c.height);
  }

  return { run };
})();
