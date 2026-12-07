import { createReadStream } from "node:fs";
import { readFile } from "node:fs/promises";
import { performance } from "node:perf_hooks";
import { createInterface } from "node:readline";
import { evaluateRanking, parseInteractionsCsv, readInteractionsCsv, TwoTowerRecommender } from "../index.js";

const [directory = "./ml-25m"] = process.argv.slice(2);
const ratingsPath = `${directory}/ratings.csv`;
const moviesPath = `${directory}/movies.csv`;
const tagsPath = `${directory}/tags.csv`;
const genomeScoresPath = `${directory}/genome-scores.csv`;
const genomeTagsPath = `${directory}/genome-tags.csv`;
const loadingExistingModel = Boolean(process.env.LOAD_MODEL_PATH);
const preparationStarted = performance.now();
const debugStage = (stage) => {
  if (process.env.DEBUG_BENCHMARK === "1") {
    console.error(`${stage}: ${(performance.now() - preparationStarted).toFixed(0)} ms`);
  }
};

const hash = (value) => {
  let result = 2166136261;
  for (const char of String(value)) {
    result ^= char.charCodeAt(0);
    result = Math.imul(result, 16777619);
  }
  return result >>> 0;
};
const testModulo = Number(process.env.TEST_MODULO ?? 5);
const userSampleModulo = Number(process.env.USER_SAMPLE_MODULO ?? 163);
const trainingSampleModulo = Number(process.env.TRAINING_SAMPLE_MODULO ?? 1);
const minimumRating = process.env.MIN_RATING === undefined ? -Infinity : Number(process.env.MIN_RATING);
if (!Number.isInteger(testModulo) || testModulo <= 0 ||
    !Number.isInteger(userSampleModulo) || userSampleModulo <= 0 ||
    !Number.isInteger(trainingSampleModulo) || trainingSampleModulo <= 0 ||
    (process.env.MIN_RATING !== undefined && !Number.isFinite(minimumRating))) {
  throw new RangeError("TEST_MODULO, USER_SAMPLE_MODULO and TRAINING_SAMPLE_MODULO must be positive integers; MIN_RATING must be finite");
}
const isPositive = (row) => Number(row.rating) >= minimumRating;
const selected = new Set((process.env.MOVIELENS_FEATURES ?? "").split(",").filter(Boolean));
const has = (name) => selected.has(name);
const supportedFeatures = new Set(["genres", "title", "tags", "genome", "user-profile", "time"]);
for (const name of selected) {
  if (!supportedFeatures.has(name)) throw new TypeError(`Unsupported MovieLens feature group: ${name}`);
}
const splitMode = process.env.SPLIT_MODE ?? (has("time") ? "chronological" : "random");
if (!["random", "chronological"].includes(splitMode)) {
  throw new TypeError('SPLIT_MODE must be "random" or "chronological"');
}
if (splitMode === "chronological" && has("tags")) {
  throw new Error('The time-aware benchmark excludes timestamped user tags to avoid look-ahead; run the tags ablation with SPLIT_MODE=random');
}
const isHeldOut = ({ userId, itemId }) => hash(`${userId}\0${itemId}`) % testModulo === 0;
const isTrainingSample = (row) =>
  trainingSampleModulo === 1 || hash(`${row.userId}\0${row.itemId}\0train`) % trainingSampleModulo === 0;
const parseLayerWidths = (name) => {
  const value = process.env[name] ?? "";
  if (!value.trim()) return [];
  const widths = value.split(",").map((part) => Number(part.trim()));
  if (widths.some((width) => !Number.isInteger(width) || width <= 0)) {
    throw new RangeError(`${name} must be comma-separated positive integers`);
  }
  return widths;
};
const denseFeatureLayers = {
  user: parseLayerWidths("DENSE_USER_LAYERS"),
  item: parseLayerWidths("DENSE_ITEM_LAYERS"),
};
const chronologicalBounds = new Map();

const movieRows = loadingExistingModel ? [] : parseInteractionsCsv(await readFile(moviesPath, "utf8"), {
  userColumn: "movieId", itemColumn: "movieId", fields: ["title", "genres"],
});
const movies = new Map(movieRows.map((row) => [row.userId, row]));

const tags = new Map();
if (has("tags") && !loadingExistingModel) {
  const source = readInteractionsCsv(tagsPath, {
    userColumn: "movieId", itemColumn: "movieId", fields: ["tag"],
  });
  for await (const row of source()) {
    if (!tags.has(row.userId)) tags.set(row.userId, []);
    tags.get(row.userId).push(row.tag);
  }
}

let genomeTagNames;
const genome = new Map();
const genomeText = new Map();
if (has("genome") && !loadingExistingModel) {
  const genomeTagRows = parseInteractionsCsv(await readFile(genomeTagsPath, "utf8"), {
    userColumn: "tagId", itemColumn: "tagId", fields: ["tag"],
  });
  genomeTagNames = [];
  for (const row of genomeTagRows) genomeTagNames[Number(row.userId)] = row.tag;
  const input = createInterface({ input: createReadStream(genomeScoresPath), crlfDelay: Infinity });
  let header = true;
  for await (const line of input) {
    if (header) { header = false; continue; }
    const firstComma = line.indexOf(",");
    const secondComma = line.indexOf(",", firstComma + 1);
    if (firstComma < 0 || secondComma < 0) continue;
    const movieId = Number(line.slice(0, firstComma));
    const tagId = Number(line.slice(firstComma + 1, secondComma));
    const relevance = Number(line.slice(secondComma + 1));
    let values = genome.get(movieId);
    if (!values) {
      values = new Float32Array(genomeTagNames.length - 1);
      genome.set(movieId, values);
    }
    const index = tagId - 1;
    if (index >= 0 && index < values.length) values[index] = relevance;
    if (relevance >= 0.95) {
      if (!genomeText.has(movieId)) genomeText.set(movieId, []);
      genomeText.get(movieId).push(genomeTagNames[tagId]);
    }
  }
}
debugStage("metadata loaded");

// The official ratings file has four unquoted fields, so line splitting is
// faster here than the fully general CSV parser used by the public API.
const ratings = async function* () {
  const input = createInterface({ input: createReadStream(ratingsPath), crlfDelay: Infinity });
  let header = true;
  for await (const line of input) {
    if (header) { header = false; continue; }
    const [userId, itemId, rating, timestamp] = line.split(",");
    if (userId && itemId && rating !== undefined && timestamp !== undefined) {
      yield { userId, itemId, rating, timestamp };
    }
  }
};
const profiles = new Map();
let rows = 0;
for await (const row of ratings()) {
  rows++;
  if (splitMode !== "chronological" || !isPositive(row)) continue;
  const timestamp = Number(row.timestamp);
  const bounds = chronologicalBounds.get(row.userId) ?? [];
  if (!bounds.includes(timestamp)) {
    bounds.push(timestamp);
    bounds.sort((a, b) => b - a);
    if (bounds.length > 3) bounds.pop();
    chronologicalBounds.set(row.userId, bounds);
  }
}
const isTraining = (row) => {
  if (splitMode === "random") return !isHeldOut(row);
  const bounds = chronologicalBounds.get(row.userId);
  return !bounds || bounds.length < 3 || Number(row.timestamp) < bounds[1];
};
const isValidation = (row) => {
  if (splitMode === "random") {
    return isHeldOut(row) && hash(`${row.userId}\0validation`) % 2 === 0;
  }
  const bounds = chronologicalBounds.get(row.userId);
  return Boolean(bounds?.length >= 3 && Number(row.timestamp) >= bounds[1] &&
    Number(row.timestamp) < bounds[0]);
};
const isTest = (row) => {
  if (splitMode === "random") {
    return isHeldOut(row) && hash(`${row.userId}\0validation`) % 2 !== 0;
  }
  const bounds = chronologicalBounds.get(row.userId);
  return Boolean(bounds?.length >= 3 && Number(row.timestamp) >= bounds[0]);
};
const needsUserProfiles = has("user-profile") || has("time");
if (needsUserProfiles && !loadingExistingModel) {
  for await (const row of ratings()) {
    if (!isPositive(row) || !isTraining(row)) continue;
    let profile = profiles.get(row.userId);
    if (!profile) profiles.set(row.userId, profile = { count: 0, rating: 0, latest: 0 });
    profile.count++;
    profile.rating += Number(row.rating);
    profile.latest = Math.max(profile.latest, Number(row.timestamp));
  }
}
debugStage("split/profile scan complete");

const itemSchema = {};
if (has("genres")) itemSchema.genres = "multiCategorical";
if (has("title")) itemSchema.title = "text";
if (has("tags")) itemSchema.tags = "text";
if (has("genome")) {
  itemSchema.genome = "numericVector";
  itemSchema.genomeTags = "text";
}
const userSchema = {};
if (has("user-profile")) {
  userSchema.averageRating = { type: "numeric", mean: 3.5, scale: 1.5 };
  userSchema.interactionCount = { type: "numeric", mean: 100, scale: 100 };
}
if (has("time")) userSchema.lastActivity = "datetime";
const featureWeight = Number(process.env.FEATURE_WEIGHT ?? 0.1);
if (!Number.isFinite(featureWeight) || featureWeight < 0) {
  throw new RangeError("FEATURE_WEIGHT must be finite and non-negative");
}
for (const fields of [userSchema, itemSchema]) {
  for (const [name, definition] of Object.entries(fields)) {
    fields[name] = typeof definition === "string"
      ? { type: definition, weight: featureWeight }
      : { ...definition, weight: featureWeight };
  }
}
const schema = {
  ...(Object.keys(userSchema).length ? { user: userSchema } : {}),
  ...(Object.keys(itemSchema).length ? { item: itemSchema } : {}),
};
const hasItemFeatures = Object.keys(itemSchema).length > 0;
const hasUserFeatures = Object.keys(userSchema).length > 0;
const datasetPreparationSeconds = (performance.now() - preparationStarted) / 1000;

const model = loadingExistingModel
  ? await TwoTowerRecommender.load(process.env.LOAD_MODEL_PATH)
  : new TwoTowerRecommender({
    embeddingDimension: Number(process.env.EMBEDDING_DIMENSION ?? 32),
    batchSize: Number(process.env.BATCH_SIZE ?? 128),
    epochs: Number(process.env.EPOCHS ?? 1),
    learningRate: Number(process.env.LEARNING_RATE ?? 0.05),
    trainingPopularityWeight: Number(process.env.TRAINING_POPULARITY_WEIGHT ?? 0.05),
    popularityWeight: Number(process.env.POPULARITY_WEIGHT ?? 0.2),
    seed: Number(process.env.SEED ?? 42),
    trainingBackend: process.env.TRAINING_BACKEND ?? "cpu",
    vocabularyBackend: process.env.VOCABULARY_BACKEND ?? "map",
    featureSchema: schema,
    featureHiddenLayers: denseFeatureLayers,
  });
const itemFeatureCache = new Map();
const userFeatureCache = new Map();
const attachFeatures = (row) => {
  let itemFeatures = itemFeatureCache.get(row.itemId);
  if (hasItemFeatures && !itemFeatures) {
    const movie = movies.get(row.itemId);
    itemFeatures = {};
    if (has("genres")) itemFeatures.genres = movie?.genres;
    if (has("title")) itemFeatures.title = movie?.title;
    if (has("tags")) {
      const itemTags = tags.get(row.itemId);
      itemFeatures.tags = itemTags?.join(" ");
    }
    if (has("genome")) itemFeatures.genome = genome.get(Number(row.itemId));
    if (has("genome")) itemFeatures.genomeTags = genomeText.get(Number(row.itemId))?.join(" ");
    itemFeatureCache.set(row.itemId, itemFeatures);
  }
  let userFeatures = userFeatureCache.get(row.userId);
  if (hasUserFeatures && !userFeatures) {
    const profile = profiles.get(row.userId);
    userFeatures = {};
    if (has("user-profile") && profile) {
      userFeatures.averageRating = profile.rating / profile.count;
      userFeatures.interactionCount = profile.count;
    }
    if (has("time") && profile) userFeatures.lastActivity = profile.latest;
    userFeatureCache.set(row.userId, userFeatures);
  }
  if (itemFeatures) row.itemFeatures = itemFeatures;
  if (userFeatures) row.userFeatures = userFeatures;
  if (process.env.RATING_WEIGHT === "1") row.weight = Number(row.rating) / 5;
  return row;
};
const trainSource = async function* () {
  for await (const row of ratings()) {
    if (isPositive(row) && isTraining(row) && isTrainingSample(row)) yield attachFeatures(row);
  }
};

let training;
let trainingSeconds = null;
if (loadingExistingModel) {
  training = model.trainingSummary;
  debugStage("model loaded");
} else {
  const start = performance.now();
  training = await model.fitStream(trainSource, {
    epochs: model.options.epochs,
    shuffleBufferSize: Number(process.env.SHUFFLE_BUFFER_SIZE ?? 10_000),
  });
  trainingSeconds = (performance.now() - start) / 1000;
  debugStage("training complete");
}

const validation = [];
const test = [];
const seen = new Map();
const popularity = new Map();
for await (const row of ratings()) {
  if (!isPositive(row)) continue;
  if (hash(row.userId) % userSampleModulo === 0) {
    if (isValidation(row)) validation.push(row);
    else if (isTest(row)) test.push(row);
    else if (isTraining(row)) {
      if (!seen.has(row.userId)) seen.set(row.userId, new Set());
      seen.get(row.userId).add(row.itemId);
    }
  }
  if (isTraining(row) && isTrainingSample(row)) {
    popularity.set(row.itemId, (popularity.get(row.itemId) ?? 0) + 1);
  }
}
const sampledTrain = [];
for (const [userId, items] of seen) {
  for (const itemId of items) sampledTrain.push({ userId, itemId });
}
const weights = (process.env.RANKING_POPULARITY_WEIGHTS ?? "0.05")
  .split(",").map(Number);
if (weights.length === 0 || weights.some((weight) => !Number.isFinite(weight) || weight < 0)) {
  throw new RangeError("RANKING_POPULARITY_WEIGHTS must be comma-separated non-negative numbers");
}
const validationSweep = validation.length > 0 ? weights.map((weight) => {
  model.options.popularityWeight = weight;
  const result = evaluateRanking(model, validation, { trainInteractions: sampledTrain, k: 10 });
  return { weight, recall: result.recall, ndcg: result.ndcg };
}) : [];
if (validationSweep.length) debugStage("validation ranking complete");
const best = validationSweep.length
  ? validationSweep.reduce((a, b) => b.ndcg > a.ndcg ? b : a)
  : { weight: weights[0] };
model.options.popularityWeight = best.weight;
const validationResult = validationSweep.find((row) => row.weight === best.weight);
if (process.env.SAVE_MODEL_PATH) await model.save(process.env.SAVE_MODEL_PATH);
const result = evaluateRanking(model, test, { trainInteractions: sampledTrain, k: 10 });
debugStage("ranking complete");
const relevantUsers = new Set(test.map((row) => row.userId));
const popularItems = [...popularity].sort((a, b) => b[1] - a[1]).map(([id]) => id);
let baselineRecall = 0;
let baselineNdcg = 0;
let baselineUsers = 0;
for (const userId of relevantUsers) {
  const known = seen.get(userId) ?? new Set();
  const relevant = new Set(test
    .filter((row) => row.userId === userId && model.items.lookup.has(row.itemId) && !known.has(row.itemId))
    .map((row) => row.itemId));
  if (!model.users.lookup.has(userId) || relevant.size === 0) continue;
  const recs = popularItems.filter((id) => !known.has(id)).slice(0, 10);
  let hits = 0;
  let dcg = 0;
  for (let index = 0; index < recs.length; index++) {
    if (relevant.has(recs[index])) {
      hits++;
      dcg += 1 / Math.log2(index + 2);
    }
  }
  let idcg = 0;
  for (let index = 0; index < Math.min(10, relevant.size); index++) idcg += 1 / Math.log2(index + 2);
  baselineRecall += hits / relevant.size;
  baselineNdcg += idcg ? dcg / idcg : 0;
  baselineUsers++;
}
console.log(JSON.stringify({
  rows,
  trainInteractions: training.interactions,
  sampledValidationInteractions: validation.length,
  sampledTestInteractions: test.length,
  sampledUsers: result.users,
  userSampleModulo,
  trainingSampleModulo,
  testModulo: splitMode === "random" ? testModulo : null,
  epochs: training.epochs,
  trainingLoss: +training.loss.toFixed(4),
  embeddingDimension: model.options.embeddingDimension,
  batchSize: model.options.batchSize,
  trainingBackend: training.trainingBackend,
  requestedTrainingBackend: model.options.trainingBackend,
  trainingDevice: training.trainingDevice,
  denseFeatureTrainingFallback: training.denseFeatureTrainingFallback ?? null,
  features: [...selected],
  featureWeight,
  denseFeatureLayers: model.featureHiddenLayers,
  loadedModelPath: process.env.LOAD_MODEL_PATH ?? null,
  splitMode,
  ratingWeight: process.env.RATING_WEIGHT === "1",
  minimumRating,
  trainingSeconds: trainingSeconds === null ? null : +trainingSeconds.toFixed(2),
  trainingRowsPerSecond: trainingSeconds === null
    ? null
    : Math.round(training.interactions * training.epochs / trainingSeconds),
  datasetPreparationSeconds: +datasetPreparationSeconds.toFixed(2),
  selectedPopularityWeight: best.weight,
  savedModelPath: process.env.SAVE_MODEL_PATH ?? null,
  validationRecallAt10: validationResult ? +validationResult.recall.toFixed(4) : null,
  validationNdcgAt10: validationResult ? +validationResult.ndcg.toFixed(4) : null,
  recallAt10: +result.recall.toFixed(4),
  ndcgAt10: +result.ndcg.toFixed(4),
  popularityRecallAt10: +(baselineRecall / baselineUsers).toFixed(4),
  popularityNdcgAt10: +(baselineNdcg / baselineUsers).toFixed(4),
  validationSweep: validationSweep.map((row) => ({
    weight: row.weight, recallAt10: +row.recall.toFixed(4), ndcgAt10: +row.ndcg.toFixed(4),
  })),
  rssMiB: +(process.memoryUsage().rss / 1048576).toFixed(1),
}));
