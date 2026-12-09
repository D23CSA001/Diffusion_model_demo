/**
 * demos-langevin.js — Langevin sampling visualization + 1D noise ablation
 */
Demos.langevin = (() => {
  const canvas = () => document.getElementById('langevin-canvas');
  const status = () => document.getElementById('langevin-status');
  let currentDist = 'twoPeaks';
  let trajectory = [];
  let collectedSamples = [];
  let running = false;

  function switchDist(name) {
    currentDist = name;
    trajectory = [];
    collectedSamples = [];
    draw();
    status().textContent = `Distribution: ${Distributions.dists[name].name}`;
  }

  function reset() {
    trajectory = [];
    collectedSamples = [];
    running = false;
    draw();
    status().textContent = 'Reset.';
  }

  async function run() {
    if (running) return;
    running = true;
    const dist = Distributions.dists[currentDist];
    const [xMin, xMax] = dist.range;
    const eps = parseFloat(document.getElementById('langevin-eps')?.value || 0.01);

    // Start from random position
    let x = xMin + Math.random() * (xMax - xMin);
    trajectory = [x];

    const nSteps = 500;
    const burnIn = 200;

    for (let t = 0; t < nSteps; t++) {
      if (!running) break;
      const s = dist.score(x);
      const noise = Distributions.randn();
      x = x + eps * s + Math.sqrt(2 * eps) * noise;
      // Soft boundary
      x = Math.max(xMin + 0.1, Math.min(xMax - 0.1, x));
      trajectory.push(x);

      if (t >= burnIn) {
        collectedSamples.push(x);
      }

      if (t % 5 === 0) {
        draw();
        status().textContent = `Step ${t}/${nSteps} | x = ${x.toFixed(3)} | Collected: ${collectedSamples.length} samples`;
        await new Promise(r => requestAnimationFrame(r));
      }
    }
    running = false;
    draw();
    status().textContent = `Done. ${collectedSamples.length} samples collected after burn-in.`;
  }

  async function collectMany() {
    if (running) return;
    running = true;
    const dist = Distributions.dists[currentDist];
    const [xMin, xMax] = dist.range;
    const eps = parseFloat(document.getElementById('langevin-eps')?.value || 0.01);

    collectedSamples = [];
    trajectory = [];
    let x = xMin + Math.random() * (xMax - xMin);

    const totalSteps = 5000;
    const burnIn = 500;

    for (let t = 0; t < totalSteps; t++) {
      if (!running) break;
      const s = dist.score(x);
      x = x + eps * s + Math.sqrt(2 * eps) * Distributions.randn();
      x = Math.max(xMin + 0.1, Math.min(xMax - 0.1, x));

      if (t >= burnIn && t % 5 === 0) {
        collectedSamples.push(x);
      }

      if (t % 50 === 0) {
        draw();
        status().textContent = `Collecting... Step ${t}/${totalSteps} | ${collectedSamples.length} samples`;
        await new Promise(r => requestAnimationFrame(r));
      }
    }
    running = false;
    draw();
    status().textContent = `Collected ${collectedSamples.length} samples. Compare histogram with PDF.`;
  }

  function draw() {
    const c = canvas();
    if (!c) return;
    const ctx = c.getContext('2d');
    const W = c.width, H = c.height;
    const dist = Distributions.dists[currentDist];
    const [xMin, xMax] = dist.range;

    ctx.clearRect(0, 0, W, H);

    const pad = { l: 50, r: 20, t: 20, b: 50 };
    const plotW = W - pad.l - pad.r;
    const plotH = H - pad.t - pad.b;
    const toX = x => pad.l + (x - xMin) / (xMax - xMin) * plotW;

    let maxPdf = 0;
    for (let i = 0; i <= plotW; i++) {
      maxPdf = Math.max(maxPdf, dist.pdf(xMin + (xMax - xMin) * i / plotW));
    }
    const toY = y => pad.t + plotH - (y / (maxPdf * 1.3)) * plotH;

    // Grid
    ctx.strokeStyle = '#1a1a2e';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 5; i++) {
      const y = pad.t + plotH * i / 5;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    }

    // Histogram of collected samples
    if (collectedSamples.length > 10) {
      const nBins = 50;
      const bins = new Array(nBins).fill(0);
      const binW = (xMax - xMin) / nBins;
      for (const s of collectedSamples) {
        const bi = Math.floor((s - xMin) / binW);
        if (bi >= 0 && bi < nBins) bins[bi]++;
      }
      const maxBin = Math.max(...bins);

      ctx.fillStyle = 'rgba(251, 191, 36, 0.25)';
      ctx.strokeStyle = 'rgba(251, 191, 36, 0.5)';
      ctx.lineWidth = 1;
      for (let i = 0; i < nBins; i++) {
        const x = toX(xMin + i * binW);
        const w = plotW / nBins;
        const h = maxBin > 0 ? (bins[i] / maxBin) * (maxPdf / (maxPdf * 1.3)) * plotH : 0;
        ctx.fillRect(x, pad.t + plotH - h, w, h);
        ctx.strokeRect(x, pad.t + plotH - h, w, h);
      }
    }

    // PDF curve
    ctx.strokeStyle = '#22d3ee';
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i <= plotW; i++) {
      const x = xMin + (xMax - xMin) * i / plotW;
      const y = toY(dist.pdf(x));
      if (i === 0) ctx.moveTo(toX(x), y); else ctx.lineTo(toX(x), y);
    }
    ctx.stroke();

    // Trajectory
    if (trajectory.length > 1) {
      ctx.strokeStyle = 'rgba(99, 102, 241, 0.4)';
      ctx.lineWidth = 1;
      const baseY = pad.t + plotH - 10;
      ctx.beginPath();
      for (let i = 0; i < trajectory.length; i++) {
        const x = toX(trajectory[i]);
        const y = baseY - (i / trajectory.length) * 30;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Current position
      const last = trajectory[trajectory.length - 1];
      ctx.fillStyle = '#f472b6';
      ctx.beginPath();
      ctx.arc(toX(last), baseY, 5, 0, Math.PI * 2);
      ctx.fill();
    }

    // X axis
    ctx.fillStyle = '#6b7280';
    ctx.font = '12px Inter, sans-serif';
    ctx.textAlign = 'center';
    for (let i = 0; i <= 8; i++) {
      const x = xMin + (xMax - xMin) * i / 8;
      ctx.fillText(x.toFixed(1), toX(x), H - 10);
    }
  }

  return { switchDist, run, collectMany, reset, draw };
})();

// ---- 1D Noise Ablation ----
Demos.noiseAblation1D = (() => {
  const status = () => document.getElementById('ablation1d-status');
  let running = false;

  async function run() {
    if (running) return;
    running = true;
    const dist = Distributions.dists.twoPeaks;
    const [xMin, xMax] = dist.range;
    const eps = 0.01;
    const nSamples = 500;
    const nSteps = 1000;
    const burnIn = 300;

    const withNoise = [], withoutNoise = [];

    for (let s = 0; s < nSamples; s++) {
      let x1 = xMin + Math.random() * (xMax - xMin);
      let x2 = x1;  // same start

      for (let t = 0; t < nSteps; t++) {
        const s1 = dist.score(x1);
        const s2 = dist.score(x2);
        // With noise
        x1 = x1 + eps * s1 + Math.sqrt(2 * eps) * Distributions.randn();
        x1 = Math.max(xMin + 0.1, Math.min(xMax - 0.1, x1));
        // Without noise
        x2 = x2 + eps * s2;
        x2 = Math.max(xMin + 0.1, Math.min(xMax - 0.1, x2));
      }

      withNoise.push(x1);
      withoutNoise.push(x2);

      if (s % 50 === 0) {
        status().textContent = `Sampling... ${s}/${nSamples}`;
        drawAblation(withNoise, withoutNoise, dist);
        await new Promise(r => requestAnimationFrame(r));
      }
    }

    running = false;
    drawAblation(withNoise, withoutNoise, dist);
    status().textContent = `Done! With noise: proper distribution. Without noise: collapsed to peaks.`;
  }

  function drawAblation(withNoise, withoutNoise, dist) {
    drawOne('ablation1d-with', withNoise, dist, '#34d399');
    drawOne('ablation1d-without', withoutNoise, dist, '#fbbf24');
  }

  function drawOne(canvasId, samples, dist, color) {
    const c = document.getElementById(canvasId);
    if (!c) return;
    const ctx = c.getContext('2d');
    const W = c.width, H = c.height;
    const [xMin, xMax] = dist.range;

    ctx.clearRect(0, 0, W, H);

    const pad = { l: 10, r: 10, t: 10, b: 30 };
    const plotW = W - pad.l - pad.r;
    const plotH = H - pad.t - pad.b;
    const toX = x => pad.l + (x - xMin) / (xMax - xMin) * plotW;

    let maxPdf = 0;
    for (let i = 0; i <= plotW; i++) {
      maxPdf = Math.max(maxPdf, dist.pdf(xMin + (xMax - xMin) * i / plotW));
    }

    // Histogram
    if (samples.length > 0) {
      const nBins = 40;
      const bins = new Array(nBins).fill(0);
      const binW = (xMax - xMin) / nBins;
      for (const s of samples) {
        const bi = Math.floor((s - xMin) / binW);
        if (bi >= 0 && bi < nBins) bins[bi]++;
      }
      const maxBin = Math.max(...bins);

      ctx.fillStyle = color + '40';
      ctx.strokeStyle = color + '80';
      ctx.lineWidth = 1;
      for (let i = 0; i < nBins; i++) {
        const x = toX(xMin + i * binW);
        const w = plotW / nBins;
        const h = maxBin > 0 ? (bins[i] / maxBin) * plotH * 0.8 : 0;
        ctx.fillRect(x, pad.t + plotH - h, w, h);
        ctx.strokeRect(x, pad.t + plotH - h, w, h);
      }
    }

    // PDF curve
    ctx.strokeStyle = '#22d3ee';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i = 0; i <= plotW; i++) {
      const x = xMin + (xMax - xMin) * i / plotW;
      const y = pad.t + plotH - (dist.pdf(x) / (maxPdf * 1.3)) * plotH;
      if (i === 0) ctx.moveTo(toX(x), y); else ctx.lineTo(toX(x), y);
    }
    ctx.stroke();
  }

  function reset() {
    running = false;
    for (const id of ['ablation1d-with', 'ablation1d-without']) {
      const c = document.getElementById(id);
      if (c) c.getContext('2d').clearRect(0, 0, c.width, c.height);
    }
    status().textContent = 'Reset.';
  }

  return { run, reset };
})();
