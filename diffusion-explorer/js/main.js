/**
 * main.js — Initialization, nav scroll behavior, and global setup
 */
(function () {
  // ---- Sticky nav on scroll ----
  const nav = document.getElementById('nav');
  let lastScroll = 0;
  window.addEventListener('scroll', () => {
    const y = window.scrollY;
    if (y > 400) {
      nav.classList.add('visible');
    } else {
      nav.classList.remove('visible');
    }
    lastScroll = y;
  });

  // ---- Initialize canvases on load ----
  window.addEventListener('DOMContentLoaded', () => {
    // Draw initial states
    if (Demos.sampling) {
      Demos.sampling.switchDist('gaussian');
    }
    if (Demos.score) {
      Demos.score.switchDist('gaussian');
    }
    if (Demos.langevin) {
      Demos.langevin.switchDist('twoPeaks');
    }

    // Handle high-DPI displays
    document.querySelectorAll('canvas').forEach(c => {
      // Don't mess with canvases that are already sized for display
      if (c.style.width) return;
      const dpr = window.devicePixelRatio || 1;
      if (dpr > 1 && c.width <= 800) {
        // Keep logical size, scale for DPI
        // Actually, for simplicity, leave as-is since we're drawing at native resolution
      }
    });

    console.log('Diffusion Explorer initialized.');
    console.log('Sections: Sampling, Score Function, Langevin, Image Space, Generate, Ablation');
  });

  // ---- Smooth scroll for nav links ----
  document.querySelectorAll('.nav-links a').forEach(a => {
    a.addEventListener('click', e => {
      e.preventDefault();
      const target = document.querySelector(a.getAttribute('href'));
      if (target) {
        target.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
    });
  });

  // ---- Responsive canvas sizing ----
  function resizeCanvases() {
    // On mobile, make canvases fit the screen width
    if (window.innerWidth < 640) {
      document.querySelectorAll('.canvas-wrap canvas, .demo-box canvas').forEach(c => {
        if (c.width > window.innerWidth - 60) {
          const ratio = c.height / c.width;
          c.style.width = '100%';
          c.style.height = 'auto';
        }
      });
    }
  }

  window.addEventListener('resize', resizeCanvases);
  resizeCanvases();
})();
