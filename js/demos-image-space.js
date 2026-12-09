/**
 * demos-image-space.js — MNIST 2D image space visualization
 * Uses pre-computed t-SNE embeddings loaded from data/tsne_data.json
 */
Demos.imageSpace = (() => {
  const canvas = () => document.getElementById('image-space-canvas');
  const status = () => document.getElementById('image-space-status');

  let data = null;  // { points: [{x, y, label, pixels}], bounds: {xMin,xMax,yMin,yMax} }
  let highlightClass = -1;
  let hoverIdx = -1;

  const COLORS = [
    '#ef4444', '#f97316', '#eab308', '#22c55e', '#14b8a6',
    '#3b82f6', '#6366f1', '#a855f7', '#ec4899', '#8b5cf6'
  ];

  async function load() {
    status().textContent = 'Loading image space data...';
    try {
      const resp = await fetch('data/tsne_data.json');
      data = await resp.json();
      initMouse();
      draw();
      status().textContent = `Loaded ${data.points.length} points. Hover to see images.`;
    } catch (e) {
      // If no pre-computed data, generate synthetic demo
      status().textContent = 'Generating synthetic image space (pre-computed data not found)...';
      generateSyntheticData();
      initMouse();
      draw();
      status().textContent = `Showing synthetic clusters (${data.points.length} points). Deploy with pre-computed data for real MNIST.`;
    }
  }

  function generateSyntheticData() {
    // Generate synthetic clustered data that mimics MNIST t-SNE
    const points = [];
    const clusterCenters = [
      [-25, -20], [20, -25], [-30, 15], [25, 10], [0, 30],
      [-15, 0], [15, -5], [30, 25], [-10, -30], [5, 15]
    ];

    for (let label = 0; label < 10; label++) {
      const [cx, cy] = clusterCenters[label];
      const n = 100;
      for (let i = 0; i < n; i++) {
        const x = cx + (Distributions.randn() * 5);
        const y = cy + (Distributions.randn() * 5);
        // Generate a simple digit-like pattern
        const pixels = new Array(784).fill(0);
        // Simple pattern based on digit
        for (let r = 0; r < 28; r++) {
          for (let c = 0; c < 28; c++) {
            const idx = r * 28 + c;
            const dx = c - 14, dy = r - 14;
            const d = Math.sqrt(dx * dx + dy * dy);
            if (d < 8 + label) {
              pixels[idx] = Math.max(0, Math.min(255, 200 - d * 15 + Math.random() * 30));
            }
          }
        }
        points.push({ x, y, label, pixels });
      }
    }

    let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
    for (const p of points) {
      xMin = Math.min(xMin, p.x); xMax = Math.max(xMax, p.x);
      yMin = Math.min(yMin, p.y); yMax = Math.max(yMax, p.y);
    }

    data = { points, bounds: { xMin, xMax, yMin, yMax } };
  }

  function filterClass(cls) {
    highlightClass = cls;
    document.getElementById('class-label').textContent = cls === -1 ? 'All' : cls.toString();
    draw();
  }

  function draw() {
    const c = canvas();
    if (!c || !data) return;
    const ctx = c.getContext('2d');
    const W = c.width, H = c.height;

    ctx.clearRect(0, 0, W, H);

    const pad = 40;
    const plotW = W - 2 * pad;
    const plotH = H - 2 * pad;
    const { xMin, xMax, yMin, yMax } = data.bounds;
    const xRange = xMax - xMin || 1;
    const yRange = yMax - yMin || 1;
    const toSX = x => pad + (x - xMin) / xRange * plotW;
    const toSY = y => pad + plotH - (y - yMin) / yRange * plotH;

    // Draw points
    for (let i = 0; i < data.points.length; i++) {
      const p = data.points[i];
      const sx = toSX(p.x);
      const sy = toSY(p.y);

      let alpha = 0.7;
      let radius = 3;
      if (highlightClass >= 0) {
        if (p.label === highlightClass) { alpha = 0.9; radius = 4; }
        else { alpha = 0.08; radius = 2; }
      }
      if (i === hoverIdx) { alpha = 1; radius = 6; }

      ctx.fillStyle = COLORS[p.label] + (alpha < 0.2 ? '20' : alpha < 0.5 ? '80' : 'cc');
      ctx.beginPath();
      ctx.arc(sx, sy, radius, 0, Math.PI * 2);
      ctx.fill();
    }

    // Legend
    ctx.font = '12px Inter, sans-serif';
    for (let d = 0; d < 10; d++) {
      const lx = W - 35;
      const ly = pad + d * 20;
      ctx.fillStyle = COLORS[d];
      ctx.beginPath(); ctx.arc(lx, ly, 5, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#9ca3af';
      ctx.textAlign = 'right';
      ctx.fillText(d.toString(), lx - 10, ly + 4);
    }
  }

  function initMouse() {
    const c = canvas();
    if (!c || !data) return;

    c.addEventListener('mousemove', e => {
      const rect = c.getBoundingClientRect();
      const mx = (e.clientX - rect.left) * (c.width / rect.width);
      const my = (e.clientY - rect.top) * (c.height / rect.height);

      const pad = 40;
      const plotW = c.width - 2 * pad;
      const plotH = c.height - 2 * pad;
      const { xMin, xMax, yMin, yMax } = data.bounds;
      const xRange = xMax - xMin || 1;
      const yRange = yMax - yMin || 1;
      const toSX = x => pad + (x - xMin) / xRange * plotW;
      const toSY = y => pad + plotH - (y - yMin) / yRange * plotH;

      // Find nearest point
      let minDist = 20;  // pixel threshold
      let nearest = -1;
      for (let i = 0; i < data.points.length; i++) {
        const p = data.points[i];
        const dx = toSX(p.x) - mx;
        const dy = toSY(p.y) - my;
        const d = Math.sqrt(dx * dx + dy * dy);
        if (d < minDist) { minDist = d; nearest = i; }
      }

      hoverIdx = nearest;
      draw();

      // Show tooltip with image
      const tooltip = document.getElementById('image-tooltip');
      if (nearest >= 0 && tooltip) {
        const p = data.points[nearest];
        tooltip.style.display = 'block';
        tooltip.style.left = (e.clientX + 15) + 'px';
        tooltip.style.top = (e.clientY - 40) + 'px';
        document.getElementById('tooltip-label').textContent = p.label;

        // Draw the digit image
        const tc = document.getElementById('tooltip-canvas');
        const tctx = tc.getContext('2d');
        const imgData = tctx.createImageData(28, 28);
        for (let j = 0; j < 784; j++) {
          const v = p.pixels[j];
          imgData.data[j * 4] = v;
          imgData.data[j * 4 + 1] = v;
          imgData.data[j * 4 + 2] = v;
          imgData.data[j * 4 + 3] = 255;
        }
        tctx.putImageData(imgData, 0, 0);
        // Scale up
        tc.style.width = '56px';
        tc.style.height = '56px';
      } else if (tooltip) {
        tooltip.style.display = 'none';
      }
    });

    c.addEventListener('mouseleave', () => {
      hoverIdx = -1;
      draw();
      const tooltip = document.getElementById('image-tooltip');
      if (tooltip) tooltip.style.display = 'none';
    });
  }

  return { load, filterClass, draw };
})();
