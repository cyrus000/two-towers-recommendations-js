import { performance } from "node:perf_hooks";
import { TwoTowerRecommender } from "../index.js";
import { createWebGPUInferenceScorer } from "../lib/webgpu-inference.js";

const [modelPath] = process.argv.slice(2);
if (!modelPath) throw new Error("Usage: node scripts/benchmark-inference.js <model-file>");

const positiveInteger = (name, fallback, allowZero = false) => {
  const value = Number(process.env[name] ?? fallback);
  if (!Number.isInteger(value) || value < (allowZero ? 0 : 1)) {
    throw new RangeError(`${name} must be an integer ${allowZero ? ">= 0" : "> 0"}`);
  }
  return value;
};
const recommendationCount = positiveInteger("INFERENCE_USERS", 100);
const warmupCount = positiveInteger("INFERENCE_WARMUP_USERS", 10, true);
const scoreCount = positiveInteger("INFERENCE_SCORE_PAIRS", 10_000, true);
const k = positiveInteger("INFERENCE_K", 10);
const selectedBackend = process.env.INFERENCE_BACKEND ?? "both";
if (!["cpu", "webgpu", "both"].includes(selectedBackend)) {
  throw new TypeError('INFERENCE_BACKEND must be "cpu", "webgpu", or "both"');
}

const percentile = (values, fraction) => {
  const sorted = [...values].sort((left, right) => left - right);
  return sorted[Math.min(sorted.length - 1, Math.floor((sorted.length - 1) * fraction))];
};
const latencySummary = (values) => values.length === 0 ? null : ({
  meanMs: +(values.reduce((sum, value) => sum + value, 0) / values.length).toFixed(4),
  p50Ms: +percentile(values, 0.50).toFixed(4),
  p95Ms: +percentile(values, 0.95).toFixed(4),
  maxMs: +values.reduce((maximum, value) => Math.max(maximum, value), 0).toFixed(4),
});
const timingFor = (latencies, totalMs) => ({
  totalMilliseconds: +totalMs.toFixed(2),
  latency: latencySummary(latencies),
});

async function loadModel() {
  const started = performance.now();
  const model = await TwoTowerRecommender.load(modelPath);
  return { model, milliseconds: performance.now() - started };
}

async function benchmarkCpu() {
  const { model, milliseconds: loadMilliseconds } = await loadModel();
  const users = model.users.ids;
  const items = model.items.ids;
  const firstUser = users[0];
  const coldStarted = performance.now();
  const firstRecommendations = model.recommend(firstUser, { k });
  const coldMilliseconds = performance.now() - coldStarted;
  for (let index = 0; index < warmupCount; index++) {
    model.recommend(users[index % users.length], { k });
  }

  const recommendationLatencies = [];
  const recommendationStarted = performance.now();
  for (let index = 0; index < recommendationCount; index++) {
    const user = users[(warmupCount + index) % users.length];
    const started = performance.now();
    model.recommend(user, { k });
    recommendationLatencies.push(performance.now() - started);
  }
  const recommendationMilliseconds = performance.now() - recommendationStarted;

  const pairLatencies = [];
  const pairStarted = performance.now();
  for (let index = 0; index < scoreCount; index++) {
    const started = performance.now();
    model.score(users[index % users.length], items[index % items.length]);
    pairLatencies.push(performance.now() - started);
  }
  const pairMilliseconds = performance.now() - pairStarted;
  return {
    model,
    firstRecommendations,
    metrics: {
      modelLoadMilliseconds: +loadMilliseconds.toFixed(2),
      coldRecommendationMilliseconds: +coldMilliseconds.toFixed(2),
      coldRecommendationsReturned: firstRecommendations.length,
      recommendation: {
        users: recommendationCount,
        warmupUsers: warmupCount,
        k,
        candidatesPerRequest: items.length,
        returnedRecommendations: recommendationCount * Math.min(k, items.length),
        ...timingFor(recommendationLatencies, recommendationMilliseconds),
        requestsPerSecond: +(recommendationCount / (recommendationMilliseconds / 1000)).toFixed(2),
      },
      pairScoring: {
        pairs: scoreCount,
        ...timingFor(pairLatencies, pairMilliseconds),
        pairsPerSecond: scoreCount
          ? +(scoreCount / (pairMilliseconds / 1000)).toFixed(2)
          : null,
      },
      rssMiB: +(process.memoryUsage().rss / 1048576).toFixed(1),
    },
  };
}

async function benchmarkWebGPU(expectedTopItems) {
  const { model, milliseconds: loadMilliseconds } = await loadModel();
  const setupStarted = performance.now();
  const scorer = await createWebGPUInferenceScorer(model);
  const setupMilliseconds = performance.now() - setupStarted;
  try {
    const users = model.users.ids;
    const coldStarted = performance.now();
    const firstRecommendations = await scorer.recommend(users[0], { k });
    const coldMilliseconds = performance.now() - coldStarted;
    const topKOverlap = expectedTopItems
      ? firstRecommendations.filter((row) => expectedTopItems.has(row.itemId)).length / Math.min(k, expectedTopItems.size)
      : null;
    for (let index = 0; index < warmupCount; index++) {
      await scorer.recommend(users[index % users.length], { k });
    }

    const latencies = [];
    const startedAll = performance.now();
    let returnedRecommendations = 0;
    for (let index = 0; index < recommendationCount; index++) {
      const user = users[(warmupCount + index) % users.length];
      const started = performance.now();
      returnedRecommendations += (await scorer.recommend(user, { k })).length;
      latencies.push(performance.now() - started);
    }
    const totalMilliseconds = performance.now() - startedAll;
    return {
      metrics: {
        modelLoadMilliseconds: +loadMilliseconds.toFixed(2),
        setupMilliseconds: +setupMilliseconds.toFixed(2),
        adapter: scorer.adapterName,
        coldRecommendationMilliseconds: +coldMilliseconds.toFixed(2),
        coldRecommendationsReturned: firstRecommendations.length,
        topKOverlapWithCpu: topKOverlap === null ? null : +topKOverlap.toFixed(4),
        recommendation: {
          users: recommendationCount,
          warmupUsers: warmupCount,
          k,
          candidatesPerRequest: scorer.itemCount,
          returnedRecommendations,
          ...timingFor(latencies, totalMilliseconds),
          requestsPerSecond: +(recommendationCount / (totalMilliseconds / 1000)).toFixed(2),
        },
        rssMiB: +(process.memoryUsage().rss / 1048576).toFixed(1),
      },
    };
  } finally {
    scorer.close();
  }
}

const cpu = selectedBackend === "webgpu" ? null : await benchmarkCpu();
let webgpu = null;
if (selectedBackend !== "cpu") {
  try {
    const expectedTopItems = cpu
      ? new Set(cpu.firstRecommendations.map((row) => row.itemId))
      : null;
    ({ webgpu } = { webgpu: (await benchmarkWebGPU(expectedTopItems)).metrics });
  } catch (error) {
    if (selectedBackend === "webgpu") throw error;
    webgpu = { available: false, error: error.message };
  }
}

const model = cpu?.model ?? (await loadModel()).model;
console.log(JSON.stringify({
  modelPath,
  modelUsers: model.users.ids.length,
  modelItems: model.items.ids.length,
  embeddingDimension: model.options.embeddingDimension,
  servingPopularityWeight: model.options.popularityWeight,
  featureHiddenLayers: model.featureHiddenLayers,
  trainingBackend: model.trainingSummary?.trainingBackend ?? "unknown",
  trainingDevice: model.trainingSummary?.trainingDevice ?? "unknown",
  inference: { requestedBackend: selectedBackend, cpu: cpu?.metrics ?? null, webgpu },
}));
