/**
 * demos-score.js — Score function (gradient of log PDF) visualization
 */
Demos.score = (() => {
  const canvas = () => document.getElementById('score-canvas');
  const status = () => document.getElementById('score-status');
  let currentDist = 'gaussian';
  let showLog = false;
  let hoverX = null;

  function switchDist(name) {
    currentDist = name;
    draw();
    status().textContent = `Score function for ${Distributions.dists[name].name}`;
  }

  function toggleLog() {
    showLog = !showLog;
    draw();
    status().textContent = showLog ? 'Showing log p(x) — note how the slope is amplified far from peaks' : 'Showing p(x)';
  }

  function draw() {
    const c = canvas();
    if (!c) return;
    const ctx = c.getContext('2d');
    const W = c.width, H = c.height;
    const dist = Distributions.dists[currentDist];
    const [xMin, xMax] = dist.range;

    ctx.clearRect(0, 0, W, H);

    const pad = { l: 50, r: 20, t: 30, b: 60 };
    const plotW = W - pad.l - pad.r;
    const plotH = H - pad.t - pad.b;
    const toX = x => pad.l + (x - xMin) / (xMax - xMin) * plotW;

    // Compute values
    const nPts = plotW;
    const xs = [], pdfs = [], logPdfs = [], scores = [];
    let maxPdf = 0, minLog = Infinity, maxLog = -Infinity, maxScore = 0;

    for (let i = 0; i <= nPts; i++) {
      const x = xMin + (xMax - xMin) * i / nPts;
      xs.push(x);
      const p = dist.pdf(x);
      pdfs.push(p);
      maxPdf = Math.max(maxPdf, p);

      const lp = p > 1e-30 ? Math.log(p) : -20;
      logPdfs.push(lp);
      if (lp > -20) { minLog = Math.min(minLog, lp); maxLog = Math.max(maxLog, lp); }

      const s = dist.score(x);
      scores.push(s);
      maxScore = Math.max(maxScore, Math.abs(s));
    }

    // Grid
    ctx.strokeStyle = '#1a1a2e';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 5; i++) {
      const y = pad.t + plotH * i / 5;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    }

    // PDF or log PDF curve
    ctx.strokeStyle = '#22d3ee';
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i <= nPts; i++) {
      let y;
      if (showLog) {
        const range = maxLog - minLog || 1;
        y = pad.t + plotH - ((logPdfs[i] - minLog) / range) * plotH * 0.9;
      } else {
        y = pad.t + plotH - (pdfs[i] / (maxPdf * 1.2)) * plotH;
      }
      if (i === 0) ctx.moveTo(toX(xs[i]), y);
      else ctx.lineTo(toX(xs[i]), y);
    }
    ctx.stroke();

    // Score arrows (subsample)
    const arrowSpacing = Math.max(1, Math.floor(nPts / 40));
    const arrowY = pad.t + plotH + 15;  // below the curve area
    const maxArrowLen = 25;

    for (let i = 0; i <= nPts; i += arrowSpacing) {
      const x = xs[i];
      const s = scores[i];
      if (Math.abs(s) < 0.01) continue;

      const sx = toX(x);
      const len = Math.min(Math.abs(s) / maxScore * maxArrowLen, maxArrowLen);
      const dir = Math.sign(s);

      // Color by magnitude
      const intensity = Math.min(Math.abs(s) / maxScore, 1);
      const r = Math.round(99 + intensity * 156);
      const g = Math.round(102 - intensity * 50);
      const b = Math.round(241);
      ctx.strokeStyle = `rgb(${r},${g},${b})`;
      ctx.fillStyle = ctx.strokeStyle;
      ctx.lineWidth = 1.5;

      // Arrow shaft
      ctx.beginPath();
      ctx.moveTo(sx, arrowY);
      ctx.lineTo(sx + dir * len, arrowY);
      ctx.stroke();

      // Arrowhead
      ctx.beginPath();
      ctx.moveTo(sx + dir * len, arrowY);
      ctx.lineTo(sx + dir * (len - 4), arrowY - 3);
      ctx.lineTo(sx + dir * (len - 4), arrowY + 3);
      ctx.closePath();
      ctx.fill();
    }

    // Hover info
    if (hoverX !== null) {
      const dist_ = Distributions.dists[currentDist];
      const sx = toX(hoverX);
      const sv = dist_.score(hoverX);
      const pv = dist_.pdf(hoverX);

      // Vertical line
      ctx.strokeStyle = 'rgba(244, 114, 182, 0.5)';
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(sx, pad.t); ctx.lineTo(sx, pad.t + plotH); ctx.stroke();
      ctx.setLineDash([]);

      // Info box
      ctx.fillStyle = 'rgba(18, 18, 26, 0.9)';
      ctx.fillRect(sx + 10, pad.t + 10, 160, 55);
      ctx.strokeStyle = '#6366f1';
      ctx.lineWidth = 1;
      ctx.strokeRect(sx + 10, pad.t + 10, 160, 55);

      ctx.fillStyle = '#e4e4e7';
      ctx.font = '12px JetBrains Mono, monospace';
      ctx.textAlign = 'left';
      ctx.fillText(`x = ${hoverX.toFixed(2)}`, sx + 18, pad.t + 28);
      ctx.fillText(`p(x) = ${pv.toFixed(4)}`, sx + 18, pad.t + 43);
      ctx.fillStyle = '#f472b6';
      ctx.fillText(`score = ${sv.toFixed(3)}`, sx + 18, pad.t + 58);
    }

    // X-axis labels
    ctx.fillStyle = '#6b7280';
    ctx.font = '12px Inter, sans-serif';
    ctx.textAlign = 'center';
    for (let i = 0; i <= 8; i++) {
      const x = xMin + (xMax - xMin) * i / 8;
      ctx.fillText(x.toFixed(1), toX(x), H - 2);
    }

    // Legend
    ctx.font = '11px Inter, sans-serif';
    ctx.fillStyle = '#22d3ee';
    ctx.textAlign = 'left';
    ctx.fillText(showLog ? '── log p(x)' : '── p(x)', pad.l + 10, pad.t + 15);
    ctx.fillStyle = '#6366f1';
    ctx.fillText('→ ∇ log p(x) (score)', pad.l + 10 + 100, pad.t + 15);
  }

  // Mouse tracking
  function initMouse() {
    const c = canvas();
    if (!c) return;
    c.addEventListener('mousemove', e => {
      const rect = c.getBoundingClientRect();
      const mx = (e.clientX - rect.left) * (c.width / rect.width);
      const dist = Distributions.dists[currentDist];
      const [xMin, xMax] = dist.range;
      const pad = 50;
      const plotW = c.width - pad - 20;
      hoverX = xMin + (mx - pad) / plotW * (xMax - xMin);
      if (hoverX < xMin || hoverX > xMax) hoverX = null;
      draw();
    });
    c.addEventListener('mouseleave', () => { hoverX = null; draw(); });
  }

  // Init on load
  setTimeout(initMouse, 100);

  return { switchDist, toggleLog, draw };
})();
