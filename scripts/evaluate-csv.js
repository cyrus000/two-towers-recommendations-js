import { performance } from "node:perf_hooks";
import { evaluateRanking, readInteractionsCsv, TwoTowerRecommender } from "../index.js";

const [path, userColumn = "userId", itemColumn = "itemId"] = process.argv.slice(2);
if (!path) {
  console.error("Usage: node scripts/evaluate-csv.js <events.csv> [user-column] [item-column]");
  process.exitCode = 2;
} else {
  const hash = (value) => {
    let result = 2166136261;
    for (const char of String(value)) {
      result ^= char.charCodeAt(0);
      result = Math.imul(result, 16777619);
    }
    return result >>> 0;
  };
  const testModulo = Number(process.env.TEST_MODULO ?? 5);
  const userSampleModulo = Number(process.env.USER_SAMPLE_MODULO ?? 53);
  const valueColumn = process.env.VALUE_COLUMN;
  const minimumValue = process.env.MIN_VALUE === undefined ? -Infinity : Number(process.env.MIN_VALUE);
  const isHeldOut = ({ userId, itemId }) => hash(`${userId}\0${itemId}`) % testModulo === 0;
  const isPositive = (row) => !valueColumn || Number(row[valueColumn]) >= minimumValue;
  const isSampledUser = (userId) => hash(userId) % userSampleModulo === 0;
  const source = readInteractionsCsv(path, { userColumn, itemColumn, fields: valueColumn ? [valueColumn] : [] });
  const trainSource = async function* () {
    for await (const row of source()) if (isPositive(row) && !isHeldOut(row)) yield row;
  };

  const model = new TwoTowerRecommender({
    embeddingDimension: Number(process.env.EMBEDDING_DIMENSION ?? 16),
    batchSize: Number(process.env.BATCH_SIZE ?? 128),
    epochs: Number(process.env.EPOCHS ?? 3),
    learningRate: Number(process.env.LEARNING_RATE ?? 0.05),
    trainingPopularityWeight: Number(process.env.TRAINING_POPULARITY_WEIGHT ?? 0.05),
    popularityWeight: Number(process.env.POPULARITY_WEIGHT ?? 0.2),
    seed: Number(process.env.SEED ?? 42),
    trainingBackend: process.env.TRAINING_BACKEND ?? "cpu",
    vocabularyBackend: process.env.VOCABULARY_BACKEND ?? "map",
  });
  const trainingStarted = performance.now();
  const training = await model.fitStream(trainSource, {
    epochs: model.options.epochs,
    shuffleBufferSize: Number(process.env.SHUFFLE_BUFFER_SIZE ?? 10_000),
  });
  const trainingSeconds = (performance.now() - trainingStarted) / 1000;

  const validation = [];
  const test = [];
  const seen = new Map();
  const popularity = new Map();
  let rowCount = 0;
  for await (const row of source()) {
    rowCount++;
    if (isPositive(row) && isSampledUser(row.userId)) {
      if (isHeldOut(row)) {
        const userSplit = hash(`${row.userId}\0validation`) % 2 === 0;
        (userSplit ? validation : test).push(row);
      }
      else {
        if (!seen.has(row.userId)) seen.set(row.userId, new Set());
        seen.get(row.userId).add(row.itemId);
      }
    }
    if (isPositive(row) && !isHeldOut(row)) popularity.set(row.itemId, (popularity.get(row.itemId) ?? 0) + 1);
  }
  const sampledTrain = [];
  for (const [userId, items] of seen) {
    for (const itemId of items) sampledTrain.push({ userId, itemId });
  }
  const trainingPopularityWeight = model.options.trainingPopularityWeight;
  const rankingWeights = (process.env.RANKING_POPULARITY_WEIGHTS ?? String(trainingPopularityWeight))
    .split(",")
    .map(Number);
  if (rankingWeights.some((weight) => !Number.isFinite(weight) || weight < 0)) {
    throw new RangeError("RANKING_POPULARITY_WEIGHTS must be comma-separated non-negative numbers");
  }
  const rankings = rankingWeights.map((weight) => {
    model.options.popularityWeight = weight;
    const result = evaluateRanking(model, validation, { trainInteractions: sampledTrain, k: 10 });
    return { popularityWeight: weight, recallAt10: result.recall, ndcgAt10: result.ndcg };
  });
  const selectedRanking = rankings.reduce((best, result) => result.ndcgAt10 > best.ndcgAt10 ? result : best);
  model.options.popularityWeight = selectedRanking.popularityWeight;
  const testRanking = evaluateRanking(model, test, { trainInteractions: sampledTrain, k: 10 });

  const relevant = new Map();
  for (const { userId, itemId } of test) {
    if (!model.users.lookup.has(userId) || !model.items.lookup.has(itemId)) continue;
    if (!relevant.has(userId)) relevant.set(userId, new Set());
    relevant.get(userId).add(itemId);
  }
  const popularItems = [...popularity].sort((a, b) => b[1] - a[1]).map(([itemId]) => itemId);
  let popularityRecall = 0;
  let popularityNdcg = 0;
  for (const [userId, items] of relevant) {
    const known = seen.get(userId) ?? new Set();
    const recommendations = [];
    for (const itemId of popularItems) {
      if (!known.has(itemId)) recommendations.push(itemId);
      if (recommendations.length === 10) break;
    }
    let hits = 0;
    let dcg = 0;
    for (let rank = 0; rank < recommendations.length; rank++) {
      if (items.has(recommendations[rank])) {
        hits++;
        dcg += 1 / Math.log2(rank + 2);
      }
    }
    let idcg = 0;
    for (let rank = 0; rank < Math.min(10, items.size); rank++) idcg += 1 / Math.log2(rank + 2);
    popularityRecall += hits / items.size;
    popularityNdcg += idcg ? dcg / idcg : 0;
  }

  const latencyMs = [];
  for (const userId of relevant.keys()) {
    const start = performance.now();
    model.recommend(userId, { k: 10, excludeItems: [...(seen.get(userId) ?? [])] });
    latencyMs.push(performance.now() - start);
  }
  latencyMs.sort((a, b) => a - b);
  const percentile = (p) => latencyMs[Math.min(latencyMs.length - 1, Math.floor(latencyMs.length * p))] ?? 0;
  console.log(JSON.stringify({
    rows: rowCount,
    trainInteractions: training.interactions,
    sampledValidationInteractions: validation.length,
    sampledTestInteractions: test.length,
    sampledValidationUsers: new Set(validation.map((row) => row.userId)).size,
    sampledUsers: relevant.size,
    epochs: training.epochs,
    trainingLoss: +training.loss.toFixed(4),
    embeddingDimension: model.options.embeddingDimension,
    batchSize: model.options.batchSize,
    trainingBackend: training.trainingBackend,
    trainingDevice: training.trainingDevice ?? "CPU",
    vocabularyBackend: training.vocabularyBackend,
    trainingPopularityWeight,
    trainingSeconds: +trainingSeconds.toFixed(2),
    trainingRowsPerSecond: Math.round(training.interactions * training.epochs / trainingSeconds),
    selectedPopularityWeight: selectedRanking.popularityWeight,
    recallAt10: +testRanking.recall.toFixed(4),
    ndcgAt10: +testRanking.ndcg.toFixed(4),
    popularityRecallAt10: +(popularityRecall / relevant.size).toFixed(4),
    popularityNdcgAt10: +(popularityNdcg / relevant.size).toFixed(4),
    validationRankingSweep: rankings.map((result) => ({
      popularityWeight: result.popularityWeight,
      recallAt10: +result.recallAt10.toFixed(4),
      ndcgAt10: +result.ndcgAt10.toFixed(4),
    })),
    recommendationLatencyMsP50: +percentile(0.5).toFixed(3),
    recommendationLatencyMsP95: +percentile(0.95).toFixed(3),
    rssMiB: +(process.memoryUsage().rss / 1048576).toFixed(1),
    heapUsedMiB: +(process.memoryUsage().heapUsed / 1048576).toFixed(1),
  }));
}
