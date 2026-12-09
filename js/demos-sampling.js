/**
 * demos-sampling.js — Interactive sampling from distributions
 */
const Demos = window.Demos || {};

Demos.sampling = (() => {
  const canvas = () => document.getElementById('sampling-canvas');
  const status = () => document.getElementById('sampling-status');
  let currentDist = 'gaussian';
  let samples = [];

  function switchDist(name) {
    currentDist = name;
    samples = [];
    draw();
    status().textContent = `Distribution: ${Distributions.dists[name].name}. Click "Sample" to draw.`;
  }

  function sample(n = 100) {
    const dist = Distributions.dists[currentDist];
    for (let i = 0; i < n; i++) {
      samples.push(dist.sample());
    }
    draw();
    status().textContent = `${samples.length} samples drawn from ${dist.name}`;
  }

  function reset() {
    samples = [];
    draw();
    status().textContent = 'Reset. Choose a distribution and sample.';
  }

  function draw() {
    const c = canvas();
    if (!c) return;
    const ctx = c.getContext('2d');
    const W = c.width, H = c.height;
    const dist = Distributions.dists[currentDist];
    const [xMin, xMax] = dist.range;

    ctx.clearRect(0, 0, W, H);

    // Coordinate mapping
    const pad = { l: 50, r: 20, t: 20, b: 50 };
    const plotW = W - pad.l - pad.r;
    const plotH = H - pad.t - pad.b;
    const toX = x => pad.l + (x - xMin) / (xMax - xMin) * plotW;
    const toY = y => pad.t + plotH - y * plotH;

    // Find max PDF for scaling
    let maxPdf = 0;
    for (let px = 0; px < plotW; px++) {
      const x = xMin + px / plotW * (xMax - xMin);
      maxPdf = Math.max(maxPdf, dist.pdf(x));
    }
    const scaleY = y => pad.t + plotH - (y / (maxPdf * 1.3)) * plotH;

    // Grid lines
    ctx.strokeStyle = '#1a1a2e';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 5; i++) {
      const y = pad.t + plotH * i / 5;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    }

    // Histogram of samples
    if (samples.length > 0) {
      const nBins = 60;
      const bins = new Array(nBins).fill(0);
      const binW = (xMax - xMin) / nBins;
      for (const s of samples) {
        const bi = Math.floor((s - xMin) / binW);
        if (bi >= 0 && bi < nBins) bins[bi]++;
      }
      const maxBin = Math.max(...bins);

      ctx.fillStyle = 'rgba(99, 102, 241, 0.3)';
      ctx.strokeStyle = 'rgba(99, 102, 241, 0.6)';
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
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    for (let px = 0; px <= plotW; px++) {
      const x = xMin + px / plotW * (xMax - xMin);
      const y = scaleY(dist.pdf(x));
      if (px === 0) ctx.moveTo(toX(x), y);
      else ctx.lineTo(toX(x), y);
    }
    ctx.stroke();

    // X-axis labels
    ctx.fillStyle = '#6b7280';
    ctx.font = '12px Inter, sans-serif';
    ctx.textAlign = 'center';
    const nTicks = 8;
    for (let i = 0; i <= nTicks; i++) {
      const x = xMin + (xMax - xMin) * i / nTicks;
      ctx.fillText(x.toFixed(1), toX(x), H - 10);
    }

    // Axis labels
    ctx.fillStyle = '#9ca3af';
    ctx.font = '13px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('x', W / 2, H - 2);

    ctx.save();
    ctx.translate(14, pad.t + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('p(x)', 0, 0);
    ctx.restore();
  }

  return { switchDist, sample, reset, draw };
})();
