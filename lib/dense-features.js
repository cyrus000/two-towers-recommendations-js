export function validateFeatureHiddenLayers(configuration = {}) {
  if (!configuration || typeof configuration !== "object" || Array.isArray(configuration)) {
    throw new TypeError("featureHiddenLayers must be an object with optional user and item arrays");
  }
  const result = {};
  for (const side of ["user", "item"]) {
    const layers = configuration[side] ?? [];
    if (!Array.isArray(layers) || layers.some((width) => !Number.isInteger(width) || width <= 0)) {
      throw new TypeError(`featureHiddenLayers.${side} must be an array of positive integers`);
    }
    result[side] = [...layers];
  }
  return result;
}

function randomGenerator(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

export function createDenseFeatureNetwork(dimension, hiddenLayers, seed) {
  if (!hiddenLayers.length) return null;
  const widths = [dimension, ...hiddenLayers, dimension];
  const random = randomGenerator(seed);
  const layers = [];
  for (let layerIndex = 0; layerIndex < widths.length - 1; layerIndex++) {
    const inputDimension = widths[layerIndex];
    const outputDimension = widths[layerIndex + 1];
    const weights = new Float32Array(inputDimension * outputDimension);
    const limit = Math.sqrt(6 / (inputDimension + outputDimension));
    for (let index = 0; index < weights.length; index++) {
      weights[index] = (random() * 2 - 1) * limit;
    }
    layers.push({
      inputDimension,
      outputDimension,
      weights,
      biases: new Float32Array(outputDimension),
      weightAccumulator: new Float32Array(weights.length),
      biasAccumulator: new Float32Array(outputDimension),
    });
  }
  return { layers };
}

export function forwardDenseFeatureNetwork(network, input) {
  if (!network) return null;
  const activations = [input];
  for (let layerIndex = 0; layerIndex < network.layers.length; layerIndex++) {
    const layer = network.layers[layerIndex];
    const previous = activations[layerIndex];
    const output = new Float32Array(layer.outputDimension);
    for (let unit = 0; unit < layer.outputDimension; unit++) {
      const offset = unit * layer.inputDimension;
      let value = layer.biases[unit];
      for (let inputIndex = 0; inputIndex < layer.inputDimension; inputIndex++) {
        value += layer.weights[offset + inputIndex] * previous[inputIndex];
      }
      if (layerIndex < network.layers.length - 1 && value < 0) value = 0;
      output[unit] = value;
    }
    activations.push(output);
  }
  return activations;
}

export function createDenseFeatureGradients(network) {
  return network?.layers.map((layer) => ({
    weights: new Float64Array(layer.weights.length),
    biases: new Float64Array(layer.biases.length),
  })) ?? null;
}

export function accumulateDenseFeatureGradients(network, activations, outputGradient, gradients) {
  if (!network || !activations || !gradients) return;
  let delta = Float64Array.from(outputGradient);
  for (let layerIndex = network.layers.length - 1; layerIndex >= 0; layerIndex--) {
    const layer = network.layers[layerIndex];
    const previous = activations[layerIndex];
    const layerGradients = gradients[layerIndex];
    const previousDelta = layerIndex > 0 ? new Float64Array(layer.inputDimension) : null;
    for (let unit = 0; unit < layer.outputDimension; unit++) {
      const derivative = layerIndex === network.layers.length - 1 ||
        activations[layerIndex + 1][unit] > 0 ? 1 : 0;
      const value = delta[unit] * derivative;
      layerGradients.biases[unit] += value;
      const offset = unit * layer.inputDimension;
      for (let inputIndex = 0; inputIndex < layer.inputDimension; inputIndex++) {
        layerGradients.weights[offset + inputIndex] += value * previous[inputIndex];
        if (previousDelta) previousDelta[inputIndex] += layer.weights[offset + inputIndex] * value;
      }
    }
    if (previousDelta) delta = previousDelta;
  }
}

export function applyDenseFeatureGradients(network, gradients, learningRate, divisor) {
  if (!network || !gradients) return;
  for (let layerIndex = 0; layerIndex < network.layers.length; layerIndex++) {
    const layer = network.layers[layerIndex];
    const layerGradients = gradients[layerIndex];
    for (let index = 0; index < layer.weights.length; index++) {
      const gradient = layerGradients.weights[index] / divisor;
      layer.weightAccumulator[index] += gradient * gradient;
      layer.weights[index] -= learningRate * gradient /
        Math.sqrt(layer.weightAccumulator[index] + 1e-8);
    }
    for (let index = 0; index < layer.biases.length; index++) {
      const gradient = layerGradients.biases[index] / divisor;
      layer.biasAccumulator[index] += gradient * gradient;
      layer.biases[index] -= learningRate * gradient /
        Math.sqrt(layer.biasAccumulator[index] + 1e-8);
    }
  }
}

export function runDenseFeatureNetwork(network, input) {
  if (!network) return null;
  return forwardDenseFeatureNetwork(network, input).at(-1);
}
