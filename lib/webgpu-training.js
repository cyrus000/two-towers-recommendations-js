const WORKGROUP_SIZE = 64;

const LOGITS_SHADER = /* wgsl */`
struct Params {
  n: u32, dim: u32, batch: u32, step: u32,
  temperature: f32, learningRate: f32, trainingPop: f32, flags: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> pairs: array<u32>;
@group(0) @binding(2) var<storage, read> users: array<f32>;
@group(0) @binding(3) var<storage, read> items: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read> counts: array<f32>;
@group(0) @binding(6) var<storage, read_write> logits: array<f32>;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let idx = id.x;
  let total = p.n * p.n;
  if (idx >= total) { return; }
  let i = idx / p.n;
  let j = idx % p.n;
  let user = pairs[i * 2u];
  let item = pairs[j * 2u + 1u];
  let sameUser = user == pairs[j * 2u];
  let sameItem = item == pairs[i * 2u + 1u];
  if (i != j && (sameUser || sameItem)) {
    logits[i * p.batch + j] = -3.402823e+38;
    return;
  }
  var dot = 0.0;
  for (var d = 0u; d < p.dim; d++) {
    dot += users[user * p.dim + d] * items[item * p.dim + d];
  }
  logits[i * p.batch + j] = dot / p.temperature + bias[item] +
    (p.trainingPop / p.temperature) * log(1.0 + counts[item]);
}`;

const SOFTMAX_SHADER = /* wgsl */`
struct Params {
  n: u32, dim: u32, batch: u32, step: u32,
  temperature: f32, learningRate: f32, trainingPop: f32, flags: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> logits: array<f32>;
@group(0) @binding(3) var<storage, read_write> probs: array<f32>;
@group(0) @binding(4) var<storage, read_write> batchLoss: array<f32>;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= p.n) { return; }
  var maxLogit = -3.402823e+38;
  for (var j = 0u; j < p.n; j++) {
    maxLogit = max(maxLogit, logits[i * p.batch + j]);
  }
  var denominator = 0.0;
  for (var j = 0u; j < p.n; j++) {
    denominator += exp(logits[i * p.batch + j] - maxLogit);
  }
  let sampleWeight = weights[i];
  let rowLoss = (log(denominator) + maxLogit - logits[i * p.batch + i]) * sampleWeight;
  batchLoss[i] = rowLoss;
  for (var j = 0u; j < p.n; j++) {
    let probability = exp(logits[i * p.batch + j] - maxLogit) / denominator;
    probs[i * p.batch + j] = (probability - select(0.0, 1.0, i == j)) * sampleWeight;
  }
}`;

const REDUCE_LOSS_SHADER = /* wgsl */`
struct Params {
  n: u32, dim: u32, batch: u32, step: u32,
  temperature: f32, learningRate: f32, trainingPop: f32, flags: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> batchLoss: array<f32>;
@group(0) @binding(2) var<storage, read_write> losses: array<f32>;
@compute @workgroup_size(1)
fn main() {
  var total = 0.0;
  for (var i = 0u; i < p.n; i++) { total += batchLoss[i]; }
  losses[p.step] = total / f32(p.n);
}`;

const GRADIENT_SHADER = /* wgsl */`
struct Params {
  n: u32, dim: u32, batch: u32, step: u32,
  temperature: f32, learningRate: f32, trainingPop: f32, flags: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> pairs: array<u32>;
@group(0) @binding(2) var<storage, read> users: array<f32>;
@group(0) @binding(3) var<storage, read> items: array<f32>;
@group(0) @binding(4) var<storage, read> probs: array<f32>;
@group(0) @binding(5) var<storage, read_write> userGrad: array<f32>;
@group(0) @binding(6) var<storage, read_write> itemGrad: array<f32>;
@group(0) @binding(7) var<storage, read_write> biasGrad: array<f32>;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let idx = id.x;
  if (idx >= p.n * p.dim) { return; }
  let row = idx / p.dim;
  let d = idx % p.dim;
  var userValue = 0.0;
  var itemValue = 0.0;
  for (var other = 0u; other < p.n; other++) {
    let item = pairs[other * 2u + 1u];
    userValue += probs[row * p.batch + other] * items[item * p.dim + d] / p.temperature;
    itemValue += probs[other * p.batch + row] * users[pairs[other * 2u] * p.dim + d] / p.temperature;
  }
  userGrad[row * p.dim + d] = userValue;
  itemGrad[row * p.dim + d] = itemValue;
  if (d == 0u) {
    var value = 0.0;
    for (var other = 0u; other < p.n; other++) {
      value += probs[other * p.batch + row];
    }
    biasGrad[row] = value;
  }
}`;

const UPDATE_USERS_SHADER = /* wgsl */`
struct Params {
  n: u32, dim: u32, batch: u32, step: u32,
  temperature: f32, learningRate: f32, trainingPop: f32, flags: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> pairs: array<u32>;
@group(0) @binding(2) var<storage, read_write> users: array<f32>;
@group(0) @binding(3) var<storage, read_write> accumulator: array<f32>;
@group(0) @binding(4) var<storage, read> gradients: array<f32>;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let idx = id.x;
  if (idx >= p.n * p.dim) { return; }
  let row = idx / p.dim;
  let d = idx % p.dim;
  let selected = pairs[row * 2u];
  for (var earlier = 0u; earlier < row; earlier++) {
    if (pairs[earlier * 2u] == selected) { return; }
  }
  var gradient = 0.0;
  for (var other = row; other < p.n; other++) {
    if (pairs[other * 2u] == selected) {
      gradient += gradients[other * p.dim + d];
    }
  }
  gradient /= f32(p.n);
  let offset = selected * p.dim + d;
  accumulator[offset] += gradient * gradient;
  users[offset] -= p.learningRate * gradient / sqrt(accumulator[offset] + 1e-8);
}`;

const UPDATE_ITEMS_SHADER = /* wgsl */`
struct Params {
  n: u32, dim: u32, batch: u32, step: u32,
  temperature: f32, learningRate: f32, trainingPop: f32, flags: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> pairs: array<u32>;
@group(0) @binding(2) var<storage, read_write> items: array<f32>;
@group(0) @binding(3) var<storage, read_write> accumulator: array<f32>;
@group(0) @binding(4) var<storage, read> gradients: array<f32>;
@group(0) @binding(5) var<storage, read_write> bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> biasAccumulator: array<f32>;
@group(0) @binding(7) var<storage, read> biasGrad: array<f32>;
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let idx = id.x;
  if (idx >= p.n * p.dim) { return; }
  let row = idx / p.dim;
  let d = idx % p.dim;
  let selected = pairs[row * 2u + 1u];
  for (var earlier = 0u; earlier < row; earlier++) {
    if (pairs[earlier * 2u + 1u] == selected) { return; }
  }
  var gradient = 0.0;
  for (var other = row; other < p.n; other++) {
    if (pairs[other * 2u + 1u] == selected) {
      gradient += gradients[other * p.dim + d];
    }
  }
  gradient /= f32(p.n);
  let offset = selected * p.dim + d;
  accumulator[offset] += gradient * gradient;
  items[offset] -= p.learningRate * gradient / sqrt(accumulator[offset] + 1e-8);
  if (d == 0u) {
    var biasGradient = 0.0;
    for (var other = row; other < p.n; other++) {
      if (pairs[other * 2u + 1u] == selected) {
        biasGradient += biasGrad[other];
      }
    }
    biasGradient /= f32(p.n);
    biasAccumulator[selected] += biasGradient * biasGradient;
    bias[selected] -= p.learningRate * biasGradient /
      sqrt(biasAccumulator[selected] + 1e-8);
  }
}`;

function dispatch(pass, pipeline, bindGroup, count) {
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(Math.ceil(count / WORKGROUP_SIZE));
}

export async function createWebGPUTrainer(model, stepsPerEpoch) {
  let gpu;
  let destroyRuntime = false;
  if (globalThis.navigator?.gpu) {
    gpu = globalThis.navigator.gpu;
  } else {
    let webgpu;
    try {
      webgpu = await import("webgpu");
    } catch (error) {
      throw new Error('WebGPU training requires the optional "webgpu" runtime; install it with `npm install webgpu`', { cause: error });
    }
    gpu = webgpu.create([]);
    destroyRuntime = true;
  }
  const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("No WebGPU adapter is available");
  const device = await adapter.requestDevice({
    requiredLimits: {
      maxBufferSize: adapter.limits.maxBufferSize,
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    },
  });
  const usage = globalThis.GPUBufferUsage ?? (await import("webgpu")).globals.GPUBufferUsage;
  const mapMode = globalThis.GPUMapMode ?? (await import("webgpu")).globals.GPUMapMode;
  const batchSize = Math.trunc(model.options.batchSize);
  const dimension = Math.trunc(model.options.embeddingDimension);
  const makeBuffer = (array, extraUsage = 0) => {
    const buffer = device.createBuffer({
      size: Math.max(array.byteLength, 4),
      usage: usage.STORAGE | usage.COPY_DST | usage.COPY_SRC | extraUsage,
    });
    if (array.byteLength) device.queue.writeBuffer(buffer, 0, array);
    return buffer;
  };
  const params = device.createBuffer({ size: 32, usage: usage.UNIFORM | usage.COPY_DST });
  const pairs = device.createBuffer({
    size: batchSize * 2 * Uint32Array.BYTES_PER_ELEMENT,
    usage: usage.STORAGE | usage.COPY_DST,
  });
  const sampleWeights = device.createBuffer({
    size: batchSize * Float32Array.BYTES_PER_ELEMENT,
    usage: usage.STORAGE | usage.COPY_DST,
  });
  device.queue.writeBuffer(sampleWeights, 0, new Float32Array(batchSize).fill(1));
  let sampleWeightsAreOnes = true;
  const combinedWeights = (weights, features) => {
    if (!features) return weights;
    const combined = weights.slice();
    for (let index = 0; index < combined.length; index++) combined[index] += features[index];
    return combined;
  };
  const userWeights = makeBuffer(combinedWeights(model.userEmbeddings, model.userFeatureVectors));
  const itemWeights = makeBuffer(combinedWeights(model.itemEmbeddings, model.itemFeatureVectors));
  // Feature projections are folded into GPU embedding buffers. Besides avoiding
  // extra storage bindings, this keeps within common WebGPU per-stage limits.
  const userAccumulator = makeBuffer(model.userAccumulator);
  const itemAccumulator = makeBuffer(model.itemAccumulator);
  const itemBias = makeBuffer(model.itemBias);
  const itemBiasAccumulator = makeBuffer(model.itemBiasAccumulator);
  const itemCounts = makeBuffer(model.itemCounts);
  const logits = device.createBuffer({
    size: batchSize * batchSize * 4,
    usage: usage.STORAGE,
  });
  const probabilities = device.createBuffer({
    size: batchSize * batchSize * 4,
    usage: usage.STORAGE,
  });
  const userGradients = device.createBuffer({
    size: batchSize * dimension * 4,
    usage: usage.STORAGE,
  });
  const itemGradients = device.createBuffer({
    size: batchSize * dimension * 4,
    usage: usage.STORAGE,
  });
  const biasGradients = device.createBuffer({ size: batchSize * 4, usage: usage.STORAGE });
  const lossBuffer = device.createBuffer({
    size: stepsPerEpoch * 4,
    usage: usage.STORAGE | usage.COPY_SRC,
  });
  const batchLoss = device.createBuffer({
    size: batchSize * 4,
    usage: usage.STORAGE,
  });
  const lossReadback = device.createBuffer({
    size: stepsPerEpoch * 4,
    usage: usage.MAP_READ | usage.COPY_DST,
  });
  const pipelines = {};
  const makePipeline = (name, code, buffers) => {
    const module = device.createShaderModule({ code });
    const pipeline = device.createComputePipeline({
      layout: "auto",
      compute: { module, entryPoint: "main" },
    });
    const entries = [params, ...buffers].map((buffer, binding) => ({
      binding,
      resource: { buffer },
    }));
    pipelines[name] = {
      pipeline,
      bindGroup: device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries,
      }),
    };
  };
  makePipeline("logits", LOGITS_SHADER, [
    pairs, userWeights, itemWeights, itemBias, itemCounts, logits,
  ]);
  makePipeline("softmax", SOFTMAX_SHADER, [sampleWeights, logits, probabilities, batchLoss]);
  makePipeline("reduceLoss", REDUCE_LOSS_SHADER, [batchLoss, lossBuffer]);
  makePipeline("gradients", GRADIENT_SHADER, [
    pairs, userWeights, itemWeights, probabilities, userGradients, itemGradients, biasGradients,
  ]);
  makePipeline("userUpdate", UPDATE_USERS_SHADER, [
    pairs, userWeights, userAccumulator, userGradients,
  ]);
  makePipeline("itemUpdate", UPDATE_ITEMS_SHADER, [
    pairs, itemWeights, itemAccumulator, itemGradients, itemBias, itemBiasAccumulator, biasGradients,
  ]);
  const paramsBytes = new ArrayBuffer(32);
  const paramsView = new DataView(paramsBytes);
  const featureFlags = 0;
  const updateParams = (n, step) => {
    paramsView.setUint32(0, n, true);
    paramsView.setUint32(4, dimension, true);
    paramsView.setUint32(8, batchSize, true);
    paramsView.setUint32(12, step, true);
    paramsView.setFloat32(16, model.options.temperature, true);
    paramsView.setFloat32(20, model.options.learningRate, true);
    paramsView.setFloat32(24, model.options.trainingPopularityWeight, true);
    paramsView.setUint32(28, featureFlags, true);
    device.queue.writeBuffer(params, 0, paramsBytes);
  };

  return {
    deviceName: adapter.info?.device || adapter.info?.description || "WebGPU adapter",
    trainBatch(batch, globalStep) {
      const step = globalStep % stepsPerEpoch;
      const values = new Uint32Array(batch.length * 2);
      const weights = new Float32Array(batch.length);
      let allUnitWeights = true;
      for (let i = 0; i < batch.length; i++) {
        values[i * 2] = batch[i].user;
        values[i * 2 + 1] = batch[i].item;
        weights[i] = batch[i].weight ?? 1;
        if (weights[i] !== 1) allUnitWeights = false;
      }
      device.queue.writeBuffer(pairs, 0, values);
      if (!allUnitWeights || !sampleWeightsAreOnes) {
        const uploadWeights = allUnitWeights
          ? new Float32Array(batchSize).fill(1)
          : weights;
        device.queue.writeBuffer(sampleWeights, 0, uploadWeights);
        sampleWeightsAreOnes = allUnitWeights;
      }
      updateParams(batch.length, step);
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      dispatch(pass, pipelines.logits.pipeline, pipelines.logits.bindGroup, batch.length * batch.length);
      dispatch(pass, pipelines.softmax.pipeline, pipelines.softmax.bindGroup, batch.length);
      dispatch(pass, pipelines.reduceLoss.pipeline, pipelines.reduceLoss.bindGroup, 1);
      dispatch(pass, pipelines.gradients.pipeline, pipelines.gradients.bindGroup, batch.length * dimension);
      dispatch(pass, pipelines.userUpdate.pipeline, pipelines.userUpdate.bindGroup, batch.length * dimension);
      dispatch(pass, pipelines.itemUpdate.pipeline, pipelines.itemUpdate.bindGroup, batch.length * dimension);
      pass.end();
      device.queue.submit([encoder.finish()]);
    },
    async finishEpoch(stepCount) {
      await device.queue.onSubmittedWorkDone();
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(lossBuffer, 0, lossReadback, 0, stepCount * 4);
      device.queue.submit([encoder.finish()]);
      await lossReadback.mapAsync(mapMode.READ);
      const values = new Float32Array(lossReadback.getMappedRange());
      let total = 0;
      for (let step = 0; step < stepCount; step++) total += values[step] || 0;
      lossReadback.unmap();
      return total;
    },
    async finish() {
      await device.queue.onSubmittedWorkDone();
      const copyBack = async (gpuBuffer, target) => {
        const buffer = device.createBuffer({
          size: target.byteLength,
          usage: usage.MAP_READ | usage.COPY_DST,
        });
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(gpuBuffer, 0, buffer, 0, target.byteLength);
        device.queue.submit([encoder.finish()]);
        await buffer.mapAsync(mapMode.READ);
        target.set(new Float32Array(buffer.getMappedRange()));
        buffer.unmap();
        buffer.destroy();
      };
      await Promise.all([
        copyBack(userWeights, model.userEmbeddings),
        copyBack(itemWeights, model.itemEmbeddings),
        copyBack(userAccumulator, model.userAccumulator),
        copyBack(itemAccumulator, model.itemAccumulator),
        copyBack(itemBias, model.itemBias),
        copyBack(itemBiasAccumulator, model.itemBiasAccumulator),
      ]);
      model.userFeatureVectors = null;
      model.itemFeatureVectors = null;
      for (const buffer of [
        params, pairs, sampleWeights, userWeights, itemWeights,
        userAccumulator, itemAccumulator,
        itemBias, itemBiasAccumulator, itemCounts, logits, probabilities,
        userGradients, itemGradients, biasGradients, batchLoss, lossBuffer, lossReadback,
      ]) buffer.destroy();
      device.destroy();
      if (destroyRuntime) gpu = undefined;
    },
  };
}
