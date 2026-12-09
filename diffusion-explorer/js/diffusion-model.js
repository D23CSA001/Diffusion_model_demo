/**
 * diffusion-model.js — DDPM in TensorFlow.js (small U-Net for MNIST 28x28)
 * Loads pre-trained weights from plain JSON (no tf.loadLayersModel needed)
 */
const DiffusionModel = (() => {
  const T = 300;  // Fewer steps for browser speed (not 1000)
  let betas, alphas, alphasCumprod, sqrtAlphasCumprod, sqrtOneMinusAlphasCumprod;
  let model = null;
  let isReady = false;

  // ---- Noise schedule ----
  function initSchedule() {
    const betaStart = 1e-4, betaEnd = 0.02;
    betas = [];
    alphas = [];
    alphasCumprod = [];
    sqrtAlphasCumprod = [];
    sqrtOneMinusAlphasCumprod = [];

    let cumProd = 1.0;
    for (let t = 0; t < T; t++) {
      const beta = betaStart + (betaEnd - betaStart) * t / (T - 1);
      betas.push(beta);
      const alpha = 1 - beta;
      alphas.push(alpha);
      cumProd *= alpha;
      alphasCumprod.push(cumProd);
      sqrtAlphasCumprod.push(Math.sqrt(cumProd));
      sqrtOneMinusAlphasCumprod.push(Math.sqrt(1 - cumProd));
    }
  }

  // ---- Build a small U-Net ----
  function buildModel() {
    const imgInput = tf.input({ shape: [28, 28, 1], name: 'image' });
    const tInput = tf.input({ shape: [1], name: 'timestep' });

    // Timestep embedding: MLP
    const tEmb = tf.layers.dense({ units: 64, activation: 'relu', name: 'temb1' }).apply(tInput);
    const tEmb2 = tf.layers.dense({ units: 64, activation: 'relu', name: 'temb2' }).apply(tEmb);

    // Encoder
    const enc1 = tf.layers.conv2d({ filters: 32, kernelSize: 3, padding: 'same', activation: 'relu', name: 'enc1' }).apply(imgInput);
    const enc1b = tf.layers.conv2d({ filters: 32, kernelSize: 3, padding: 'same', activation: 'relu', name: 'enc1b' }).apply(enc1);
    const pool1 = tf.layers.maxPooling2d({ poolSize: 2, name: 'pool1' }).apply(enc1b);

    const enc2 = tf.layers.conv2d({ filters: 64, kernelSize: 3, padding: 'same', activation: 'relu', name: 'enc2' }).apply(pool1);
    const enc2b = tf.layers.conv2d({ filters: 64, kernelSize: 3, padding: 'same', activation: 'relu', name: 'enc2b' }).apply(enc2);
    const pool2 = tf.layers.maxPooling2d({ poolSize: 2, name: 'pool2' }).apply(enc2b);

    // Bottleneck
    const bot = tf.layers.conv2d({ filters: 128, kernelSize: 3, padding: 'same', activation: 'relu', name: 'bot1' }).apply(pool2);
    const tReshape = tf.layers.reshape({ targetShape: [1, 1, 64], name: 'treshape' }).apply(tEmb2);
    const tProj = tf.layers.conv2d({ filters: 128, kernelSize: 1, padding: 'same', name: 'tproj' }).apply(tReshape);
    const botT = tf.layers.add({ name: 'add_time' }).apply([bot, tProj]);
    const bot2 = tf.layers.conv2d({ filters: 128, kernelSize: 3, padding: 'same', activation: 'relu', name: 'bot2' }).apply(botT);

    // Decoder
    const up1 = tf.layers.upSampling2d({ size: [2, 2], name: 'up1' }).apply(bot2);
    const cat1 = tf.layers.concatenate({ name: 'cat1' }).apply([up1, enc2b]);
    const dec1 = tf.layers.conv2d({ filters: 64, kernelSize: 3, padding: 'same', activation: 'relu', name: 'dec1' }).apply(cat1);
    const dec1b = tf.layers.conv2d({ filters: 64, kernelSize: 3, padding: 'same', activation: 'relu', name: 'dec1b' }).apply(dec1);

    const up2 = tf.layers.upSampling2d({ size: [2, 2], name: 'up2' }).apply(dec1b);
    const cat2 = tf.layers.concatenate({ name: 'cat2' }).apply([up2, enc1b]);
    const dec2 = tf.layers.conv2d({ filters: 32, kernelSize: 3, padding: 'same', activation: 'relu', name: 'dec2' }).apply(cat2);
    const dec2b = tf.layers.conv2d({ filters: 32, kernelSize: 3, padding: 'same', activation: 'relu', name: 'dec2b' }).apply(dec2);

    const output = tf.layers.conv2d({ filters: 1, kernelSize: 1, padding: 'same', name: 'out' }).apply(dec2b);

    model = tf.model({ inputs: [imgInput, tInput], outputs: output });
    console.log('Model built. Parameters:', model.countParams());
    return model;
  }

  // ---- Load pre-trained weights from plain JSON ----
  async function loadWeights(url = 'data/model/weights.json') {
    initSchedule();
    buildModel();

    try {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const weightsData = await response.json();

      // The JSON has: { layerName: { w: [...], b: [...], w_shape: [...], b_shape: [...] } }
      // We need to set weights on each named layer in the TF.js model
      const layerNames = [
        'temb1', 'temb2',
        'enc1', 'enc1b', 'enc2', 'enc2b',
        'bot1', 'tproj', 'bot2',
        'dec1', 'dec1b', 'dec2', 'dec2b',
        'out'
      ];

      for (const name of layerNames) {
        if (!weightsData[name]) {
          console.warn(`Weight data missing for layer: ${name}`);
          continue;
        }

        const layer = model.getLayer(name);
        const { w, b, w_shape, b_shape } = weightsData[name];

        // Flatten nested arrays and create tensors with correct shapes
        const wFlat = flattenNested(w);
        const bFlat = Array.isArray(b[0]) ? flattenNested(b) : b;

        const wTensor = tf.tensor(wFlat, w_shape);
        const bTensor = tf.tensor(bFlat, b_shape);

        layer.setWeights([wTensor, bTensor]);

        wTensor.dispose();
        bTensor.dispose();

        console.log(`  Loaded ${name}: w${JSON.stringify(w_shape)} b${JSON.stringify(b_shape)}`);
      }

      isReady = true;
      console.log('Pre-trained weights loaded from JSON.');
      return true;
    } catch (e) {
      console.warn('Could not load weights:', e.message);
      console.log('Using randomly initialized model (results will be noise).');
      isReady = true;
      return false;
    }
  }

  // Helper: flatten arbitrarily nested arrays into a 1D array
  function flattenNested(arr) {
    const result = [];
    const stack = [arr];
    while (stack.length > 0) {
      const item = stack.pop();
      if (Array.isArray(item)) {
        // Push in reverse so we process left-to-right
        for (let i = item.length - 1; i >= 0; i--) {
          stack.push(item[i]);
        }
      } else {
        result.push(item);
      }
    }
    return result;
  }

  // ---- Training (in-browser, optional) ----
  async function train(getDataBatch, epochs = 10, batchSize = 32, onProgress) {
    if (!model) { initSchedule(); buildModel(); }

    model.compile({
      optimizer: tf.train.adam(2e-4),
      loss: 'meanSquaredError'
    });

    for (let epoch = 0; epoch < epochs; epoch++) {
      const { images } = await getDataBatch(batchSize);

      const loss = await tf.tidy(() => {
        const tArr = Array.from({ length: batchSize }, () => Math.floor(Math.random() * T));
        const tTensor = tf.tensor2d(tArr.map(t => [t / T]), [batchSize, 1]);

        const noise = tf.randomNormal(images.shape);
        const sqrtAB = tf.tensor1d(tArr.map(t => sqrtAlphasCumprod[t])).reshape([batchSize, 1, 1, 1]);
        const sqrtOMB = tf.tensor1d(tArr.map(t => sqrtOneMinusAlphasCumprod[t])).reshape([batchSize, 1, 1, 1]);

        const noisyImages = images.mul(sqrtAB).add(noise.mul(sqrtOMB));
        return model.trainOnBatch([noisyImages, tTensor], noise);
      });

      if (onProgress) onProgress(epoch, epochs, loss);
    }

    isReady = true;
  }

  // ---- Sampling (reverse process) ----
  function sampleStep(xt, t) {
    return tf.tidy(() => {
      const tNorm = tf.tensor2d([[t / T]]);
      const predictedNoise = model.predict([xt, tNorm]);

      const beta = betas[t];
      const alpha = alphas[t];
      const alphaCum = alphasCumprod[t];

      const coeff = beta / Math.sqrt(1 - alphaCum);
      const mean = xt.sub(predictedNoise.mul(coeff)).div(Math.sqrt(alpha));

      if (t > 0) {
        const noise = tf.randomNormal(xt.shape);
        return mean.add(noise.mul(Math.sqrt(beta)));
      }
      return mean;
    });
  }

  // Full sampling with optional noise cutoff (for ablation)
  async function generate(options = {}) {
    const { onStep, noiseStopAt = 0, speed = 1 } = options;

    let xt = tf.randomNormal([1, 28, 28, 1]);
    const snapshots = [];
    const skipEvery = speed === 3 ? 10 : speed === 2 ? 5 : 1;

    for (let t = T - 1; t >= 0; t--) {
      const oldXt = xt;

      xt = tf.tidy(() => {
        const tNorm = tf.tensor2d([[t / T]]);
        const predictedNoise = model.predict([oldXt, tNorm]);

        const beta = betas[t];
        const alpha = alphas[t];
        const alphaCum = alphasCumprod[t];
        const coeff = beta / Math.sqrt(1 - alphaCum);
        const mean = oldXt.sub(predictedNoise.mul(coeff)).div(Math.sqrt(alpha));

        if (t > 0 && t > noiseStopAt) {
          return mean.add(tf.randomNormal(oldXt.shape).mul(Math.sqrt(beta)));
        }
        return mean;
      });

      oldXt.dispose();

      if (t % skipEvery === 0 || t === 0) {
        const imgData = await xt.data();
        snapshots.push({ t, pixels: Array.from(imgData) });

        if (onStep) {
          onStep(t, T, imgData);
          await new Promise(r => requestAnimationFrame(r));
        }
      }
    }

    const finalData = await xt.data();
    xt.dispose();
    return { pixels: Array.from(finalData), snapshots };
  }

  // Generate with decomposition info (score term vs noise term)
  async function generateDecomposed(options = {}) {
    const { onStep } = options;
    let xt = tf.randomNormal([1, 28, 28, 1]);

    for (let t = T - 1; t >= 0; t--) {
      const oldXt = xt;

      const { newXt, scoreTerm, noiseTerm } = tf.tidy(() => {
        const tNorm = tf.tensor2d([[t / T]]);
        const predictedNoise = model.predict([oldXt, tNorm]);

        const beta = betas[t];
        const alpha = alphas[t];
        const alphaCum = alphasCumprod[t];
        const coeff = beta / Math.sqrt(1 - alphaCum);

        const scoreT = predictedNoise.mul(-coeff / Math.sqrt(alpha));
        const mean = oldXt.sub(predictedNoise.mul(coeff)).div(Math.sqrt(alpha));

        let noiseT, result;
        if (t > 0) {
          noiseT = tf.randomNormal(oldXt.shape).mul(Math.sqrt(beta));
          result = mean.add(noiseT);
        } else {
          noiseT = tf.zerosLike(oldXt);
          result = mean;
        }

        return {
          newXt: result.clone(),
          scoreTerm: scoreT.clone(),
          noiseTerm: noiseT.clone()
        };
      });

      xt = newXt;
      oldXt.dispose();

      if (t % 5 === 0 || t === 0) {
        const imgD = await xt.data();
        const scoreD = await scoreTerm.data();
        const noiseD = await noiseTerm.data();

        if (onStep) {
          onStep(t, T, imgD, scoreD, noiseD);
          await new Promise(r => requestAnimationFrame(r));
        }
      }

      scoreTerm.dispose();
      noiseTerm.dispose();
    }

    const finalData = await xt.data();
    xt.dispose();
    return Array.from(finalData);
  }

  return {
    get T() { return T; },
    get ready() { return isReady; },
    get schedule() { return { betas, alphas, alphasCumprod, sqrtAlphasCumprod, sqrtOneMinusAlphasCumprod }; },
    initSchedule,
    buildModel,
    loadWeights,
    train,
    generate,
    generateDecomposed,
    sampleStep
  };
})();