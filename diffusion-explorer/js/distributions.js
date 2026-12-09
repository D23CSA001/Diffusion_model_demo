/**
 * distributions.js — PDF, log-PDF, and score functions for toy distributions
 */
const Distributions = (() => {
  // Standard Gaussian PDF
  function gaussPdf(x, mu = 0, sigma = 1) {
    const z = (x - mu) / sigma;
    return Math.exp(-0.5 * z * z) / (sigma * Math.sqrt(2 * Math.PI));
  }

  // Score of Gaussian: d/dx log N(x; mu, sigma) = -(x - mu) / sigma^2
  function gaussScore(x, mu = 0, sigma = 1) {
    return -(x - mu) / (sigma * sigma);
  }

  // ---- Named distributions ----
  const dists = {
    uniform: {
      name: 'Uniform [0, 1]',
      range: [-0.5, 1.5],
      pdf(x) { return (x >= 0 && x <= 1) ? 1.0 : 0.0; },
      logPdf(x) { return (x >= 0 && x <= 1) ? 0.0 : -Infinity; },
      score(x) {
        if (x < 0) return 50;        // push right (wall)
        if (x > 1) return -50;       // push left (wall)
        return 0;                     // flat inside
      },
      sample() { return Math.random(); }
    },

    gaussian: {
      name: 'Gaussian (μ=0, σ=1)',
      range: [-4, 4],
      pdf(x) { return gaussPdf(x, 0, 1); },
      logPdf(x) { return -0.5 * x * x - 0.5 * Math.log(2 * Math.PI); },
      score(x) { return gaussScore(x, 0, 1); },
      sample() {
        // Box-Muller
        const u1 = Math.random(), u2 = Math.random();
        return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      }
    },

    twoPeaks: {
      name: 'Two Peaks (Mixture of Gaussians)',
      range: [-5, 7],
      pdf(x) {
        return 0.6 * gaussPdf(x, -1, 0.8) + 0.4 * gaussPdf(x, 3, 0.6);
      },
      logPdf(x) {
        return Math.log(this.pdf(x) + 1e-30);
      },
      score(x) {
        const p = this.pdf(x);
        if (p < 1e-30) return 0;
        const dp = 0.6 * gaussPdf(x, -1, 0.8) * gaussScore(x, -1, 0.8)
                 + 0.4 * gaussPdf(x, 3, 0.6)   * gaussScore(x, 3, 0.6);
        return dp / p;  // d/dx log p(x) = p'(x) / p(x)
      },
      sample() {
        const mu = Math.random() < 0.6 ? -1 : 3;
        const sigma = mu === -1 ? 0.8 : 0.6;
        return mu + sigma * dists.gaussian.sample();
      }
    },

    complex: {
      name: 'Complex (4-modal)',
      range: [-6, 10],
      _components: [
        { w: 0.25, mu: -3, sigma: 0.6 },
        { w: 0.35, mu: 1,  sigma: 1.0 },
        { w: 0.15, mu: 5,  sigma: 0.4 },
        { w: 0.25, mu: 7.5, sigma: 0.7 },
      ],
      pdf(x) {
        return this._components.reduce((s, c) => s + c.w * gaussPdf(x, c.mu, c.sigma), 0);
      },
      logPdf(x) {
        return Math.log(this.pdf(x) + 1e-30);
      },
      score(x) {
        const p = this.pdf(x);
        if (p < 1e-30) return 0;
        const dp = this._components.reduce((s, c) =>
          s + c.w * gaussPdf(x, c.mu, c.sigma) * gaussScore(x, c.mu, c.sigma), 0);
        return dp / p;
      },
      sample() {
        let r = Math.random(), cum = 0;
        for (const c of this._components) {
          cum += c.w;
          if (r < cum) return c.mu + c.sigma * dists.gaussian.sample();
        }
        const last = this._components[this._components.length - 1];
        return last.mu + last.sigma * dists.gaussian.sample();
      }
    }
  };

  // 2D Gaussian mixture for Langevin 2D demos
  const dist2D = {
    name: '2D Gaussian Mixture',
    components: [
      { w: 0.3, mu: [-2, -1], sigma: [0.6, 0.6] },
      { w: 0.3, mu: [2, 1],   sigma: [0.7, 0.5] },
      { w: 0.2, mu: [-1, 3],  sigma: [0.5, 0.5] },
      { w: 0.2, mu: [3, -2],  sigma: [0.4, 0.8] },
    ],
    pdf(x, y) {
      return this.components.reduce((s, c) => {
        return s + c.w * gaussPdf(x, c.mu[0], c.sigma[0]) * gaussPdf(y, c.mu[1], c.sigma[1]);
      }, 0);
    },
    score(x, y) {
      const p = this.pdf(x, y);
      if (p < 1e-30) return [0, 0];
      let dx = 0, dy = 0;
      for (const c of this.components) {
        const px = gaussPdf(x, c.mu[0], c.sigma[0]);
        const py = gaussPdf(y, c.mu[1], c.sigma[1]);
        const joint = c.w * px * py;
        dx += joint * gaussScore(x, c.mu[0], c.sigma[0]);
        dy += joint * gaussScore(y, c.mu[1], c.sigma[1]);
      }
      return [dx / p, dy / p];
    }
  };

  // Utility: sample from standard normal
  function randn() {
    const u1 = Math.random(), u2 = Math.random();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }

  return { dists, dist2D, gaussPdf, gaussScore, randn };
})();
