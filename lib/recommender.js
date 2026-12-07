import { open, rename, unlink } from "node:fs/promises";
import { endianness } from "node:os";
import { encodeFeatureVector, packFeatureVectors, validateFeatureSchema } from "./features.js";
import {
  accumulateDenseFeatureGradients,
  applyDenseFeatureGradients,
  createDenseFeatureGradients,
  createDenseFeatureNetwork,
  forwardDenseFeatureNetwork,
  runDenseFeatureNetwork,
  validateFeatureHiddenLayers,
} from "./dense-features.js";

const DEFAULTS = {
  embeddingDimension: 32,
  epochs: 10,
  batchSize: 256,
  learningRate: 0.05,
  temperature: 0.1,
  trainingPopularityWeight: 0.05,
  popularityWeight: 0.2,
  seed: 42,
  backend: "auto",
  trainingBackend: "cpu",
  vocabularyBackend: "map",
};

function validateInteractions(interactions) {
  if (!Array.isArray(interactions) || interactions.length === 0) {
    throw new Error("interactions must be a non-empty array");
  }
  for (const [index, row] of interactions.entries()) {
    if (row?.userId === undefined || row?.itemId === undefined) {
      throw new Error(`interaction at index ${index} must have userId and itemId`);
    }
  }
}

function makeRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function vocabulary(values, trackCounts = false) {
  const ids = [];
  const lookup = new Map();
  const counts = trackCounts ? [] : undefined;
  for (const value of values) {
    const key = String(value);
    if (!lookup.has(key)) {
      lookup.set(key, ids.length);
      ids.push(key);
      if (counts) counts.push(0);
    }
    if (counts) counts[lookup.get(key)]++;
  }
  return { ids, lookup, ...(counts ? { counts } : {}) };
}

function addVocabulary(vocab, value) {
  const key = String(value);
  if (vocab.add) {
    return vocab.add(key);
  }
  if (!vocab.lookup.has(key)) {
    vocab.lookup.set(key, vocab.ids.length);
    vocab.ids.push(key);
    if (vocab.counts) vocab.counts.push(0);
  }
  const index = vocab.lookup.get(key);
  if (vocab.counts) vocab.counts[index]++;
  return index;
}

function createBeyondHeapVocabulary(BeyondMap, trackCounts) {
  const lookupStore = new BeyondMap();
  const reverseStore = new BeyondMap();
  let size = 0;
  const ids = new Proxy([], {
    get(target, property, receiver) {
      if (property === "length") return size;
      if (property === Symbol.iterator) {
        return function* iterateIds() {
          for (let index = 0; index < size; index++) yield reverseStore.get(String(index));
        };
      }
      if (typeof property === "string" && /^(0|[1-9]\d*)$/.test(property)) {
        const index = Number(property);
        return index < size ? reverseStore.get(property) : undefined;
      }
      return Reflect.get(target, property, receiver);
    },
  });
  const lookup = {
    get(key) {
      const value = lookupStore.get(String(key));
      return value === undefined ? undefined : Number(value);
    },
    has(key) {
      return lookupStore.has(String(key));
    },
  };
  return {
    ids,
    lookup,
    ...(trackCounts ? { counts: [] } : {}),
    add(key) {
      key = String(key);
      const existing = lookup.get(key);
      if (existing !== undefined) {
        if (this.counts) this.counts[existing]++;
        return existing;
      }
      const index = size++;
      lookupStore.set(key, String(index));
      reverseStore.set(String(index), key);
      if (this.counts) this.counts.push(1);
      return index;
    },
    close() {
      lookupStore.close();
      reverseStore.close();
    },
  };
}

async function createVocabularies(backend) {
  if (backend === "map") {
    return {
      users: { ids: [], lookup: new Map() },
      items: { ids: [], lookup: new Map(), counts: [] },
    };
  }
  let BeyondMap;
  try {
    ({ BeyondMap } = await import("beyond-heap"));
  } catch (error) {
    throw new Error('vocabularyBackend "beyond-heap" requires the optional package; install it with `npm install beyond-heap`', { cause: error });
  }
  return {
    users: createBeyondHeapVocabulary(BeyondMap, false),
    items: createBeyondHeapVocabulary(BeyondMap, true),
  };
}

function interactionWeight(row) {
  const weight = row.weight === undefined ? 1 : Number(row.weight);
  if (!Number.isFinite(weight) || weight < 0) {
    throw new RangeError("interaction weight must be a finite non-negative number");
  }
  return weight;
}

function collectEntityFeatureRows(row, userIndex, itemIndex, userRows, itemRows, schema, dimension, seed) {
  if (schema?.user && !userRows[userIndex] && row.userFeatures) {
    userRows[userIndex] = encodeFeatureVector(row.userFeatures, schema.user, dimension, seed ^ 0x517cc1b7);
  }
  if (schema?.item && !itemRows[itemIndex] && row.itemFeatures) {
    itemRows[itemIndex] = encodeFeatureVector(row.itemFeatures, schema.item, dimension, seed ^ 0x6d2b79f5);
  }
}

/**
 * ID-embedding two-tower retrieval model. Float32Array stores model weights in
 * native buffers (outside the V8 object heap); no TensorFlow dependency is used.
 */
export class TwoTowerRecommender {
  constructor(options = {}) {
    this.options = { ...DEFAULTS, ...options };
    const { embeddingDimension, epochs, batchSize, learningRate, temperature } = this.options;
    for (const [name, value] of Object.entries({ embeddingDimension, epochs, batchSize, learningRate, temperature })) {
      if (!Number.isFinite(value) || value <= 0) throw new RangeError(`${name} must be greater than zero`);
    }
    if (!Number.isFinite(this.options.popularityWeight) || this.options.popularityWeight < 0) {
      throw new RangeError("popularityWeight must be a non-negative number");
    }
    if (!Number.isFinite(this.options.trainingPopularityWeight) || this.options.trainingPopularityWeight < 0) {
      throw new RangeError("trainingPopularityWeight must be a non-negative number");
    }
    if (!["cpu", "webgpu"].includes(this.options.trainingBackend)) {
      throw new TypeError('trainingBackend must be "cpu" or "webgpu"');
    }
    if (!["map", "beyond-heap"].includes(this.options.vocabularyBackend)) {
      throw new TypeError('vocabularyBackend must be "map" or "beyond-heap"');
    }
    this.featureSchema = validateFeatureSchema(this.options.featureSchema);
    this.featureHiddenLayers = validateFeatureHiddenLayers(this.options.featureHiddenLayers);
    this.backend = resolveBackend(this.options.backend);
    this.fitted = false;
  }

  /** Train with in-batch sampled-softmax retrieval loss. */
  fit(interactions) {
    if (this.options.trainingBackend !== "cpu") {
      throw new Error('WebGPU training is asynchronous; use fitAsync() or fitStream()');
    }
    if (this.options.vocabularyBackend !== "map") {
      throw new Error('Off-heap vocabulary setup is asynchronous; use fitAsync() or fitStream()');
    }
    validateInteractions(interactions);
    this.users = vocabulary(interactions.map((row) => row.userId));
    this.items = vocabulary(interactions.map((row) => row.itemId), true);
    const dim = this.options.embeddingDimension;
    this.userEmbeddings = initialize(this.users.ids.length * dim, this.options.seed);
    this.itemEmbeddings = initialize(this.items.ids.length * dim, this.options.seed ^ 0x9e3779b9);
    this.userAccumulator = new Float32Array(this.userEmbeddings.length);
    this.itemAccumulator = new Float32Array(this.itemEmbeddings.length);
    this.itemBias = new Float32Array(this.items.ids.length);
    this.itemBiasAccumulator = new Float32Array(this.items.ids.length);
    this.itemCounts = Float32Array.from(this.items.counts);
    delete this.items.counts;

    const userFeatureRows = new Array(this.users.ids.length);
    const itemFeatureRows = new Array(this.items.ids.length);
    const pairs = interactions.map((row) => ({
      user: this.users.lookup.get(String(row.userId)),
      item: this.items.lookup.get(String(row.itemId)),
      weight: interactionWeight(row),
    }));
    for (const row of interactions) {
      collectEntityFeatureRows(
        row,
        this.users.lookup.get(String(row.userId)),
        this.items.lookup.get(String(row.itemId)),
        userFeatureRows,
        itemFeatureRows,
        this.featureSchema,
        dim,
        this.options.seed,
      );
    }
    this.userFeatureVectors = packFeatureVectors(userFeatureRows, this.users.ids.length, dim);
    this.itemFeatureVectors = packFeatureVectors(itemFeatureRows, this.items.ids.length, dim);
    this._initializeDenseNetworks();
    const random = makeRandom(this.options.seed ^ 0x85ebca6b);
    let totalLoss = 0;
    let steps = 0;
    for (let epoch = 0; epoch < this.options.epochs; epoch++) {
      shuffle(pairs, random);
      for (let start = 0; start < pairs.length; start += this.options.batchSize) {
        const batch = pairs.slice(start, start + this.options.batchSize);
        totalLoss += this._trainBatch(batch);
        steps++;
      }
    }
    this.fitted = true;
    this.trainingSummary = {
      users: this.users.ids.length,
      items: this.items.ids.length,
      interactions: interactions.length,
      epochs: this.options.epochs,
      steps,
      loss: totalLoss / Math.max(steps, 1),
      backend: this.backend.name,
      trainingPopularityWeight: this.options.trainingPopularityWeight,
      trainingBackend: this.options.trainingBackend,
      vocabularyBackend: this.options.vocabularyBackend,
      retrievalBackend: this.backend.name,
    };
    return this.trainingSummary;
  }

  /**
   * Train from a repeatable source factory without materializing all events.
   * The source is read once to build ID vocabularies, then once per epoch.
   */
  async fitStream(sourceFactory, { epochs = this.options.epochs, shuffleBufferSize = 10_000 } = {}) {
    if (typeof sourceFactory !== "function") {
      throw new TypeError("fitStream expects a function that returns a fresh iterable for each pass");
    }
    if (!Number.isInteger(epochs) || epochs <= 0) throw new RangeError("epochs must be a positive integer");
    if (!Number.isInteger(shuffleBufferSize) || shuffleBufferSize < 2) {
      throw new RangeError("shuffleBufferSize must be an integer of at least 2");
    }

    const { users, items } = await createVocabularies(this.options.vocabularyBackend);
    const dim = this.options.embeddingDimension;
    const userFeatureRows = [];
    const itemFeatureRows = [];
    let interactionCount = 0;
    try {
      for await (const row of sourceFactory()) {
        if (row?.userId === undefined || row?.itemId === undefined) {
          throw new Error(`interaction at index ${interactionCount} must have userId and itemId`);
        }
        const user = addVocabulary(users, row.userId);
        const item = addVocabulary(items, row.itemId);
        collectEntityFeatureRows(
          row, user, item, userFeatureRows, itemFeatureRows, this.featureSchema, dim, this.options.seed,
        );
        interactionCount++;
      }
    } catch (error) {
      users.close?.();
      items.close?.();
      throw error;
    }
    if (!interactionCount) {
      users.close?.();
      items.close?.();
      throw new Error("interaction source must not be empty");
    }
    this.users = users;
    this.items = items;
    this.userEmbeddings = initialize(users.ids.length * dim, this.options.seed);
    this.itemEmbeddings = initialize(items.ids.length * dim, this.options.seed ^ 0x9e3779b9);
    this.userAccumulator = new Float32Array(this.userEmbeddings.length);
    this.itemAccumulator = new Float32Array(this.itemEmbeddings.length);
    this.itemBias = new Float32Array(items.ids.length);
    this.itemBiasAccumulator = new Float32Array(items.ids.length);
    this.itemCounts = Float32Array.from(items.counts);
    delete items.counts;
    this.userFeatureVectors = packFeatureVectors(userFeatureRows, users.ids.length, dim);
    this.itemFeatureVectors = packFeatureVectors(itemFeatureRows, items.ids.length, dim);
    this._initializeDenseNetworks();

    const stepsPerEpoch = Math.ceil(interactionCount / this.options.batchSize);
    const hasDenseFeatures = Boolean(this.userDenseNetwork || this.itemDenseNetwork);
    const gpuTrainer = this.options.trainingBackend === "webgpu" && !hasDenseFeatures
      ? await import("./webgpu-training.js").then(({ createWebGPUTrainer }) =>
        createWebGPUTrainer(this, stepsPerEpoch))
      : null;
    const random = makeRandom(this.options.seed ^ 0x85ebca6b);
    let totalLoss = 0;
    let steps = 0;
    let completed = 0;
    for (let epoch = 0; epoch < epochs; epoch++) {
      const buffer = [];
      const batch = [];
      const consume = (row) => {
        const user = users.lookup.get(String(row.userId));
        const item = items.lookup.get(String(row.itemId));
        if (user === undefined || item === undefined) throw new Error("source changed between vocabulary and training passes");
        batch.push({ user, item, weight: interactionWeight(row) });
        if (batch.length === this.options.batchSize) {
          if (gpuTrainer) gpuTrainer.trainBatch(batch, steps);
          else totalLoss += this._trainBatch(batch);
          steps++;
          batch.length = 0;
        }
      };
      for await (const row of sourceFactory()) {
        if (buffer.length < shuffleBufferSize) buffer.push(row);
        else {
          const index = Math.floor(random() * buffer.length);
          const selected = buffer[index];
          buffer[index] = row;
          consume(selected);
        }
      }
      shuffle(buffer, random);
      for (const row of buffer) consume(row);
      if (batch.length > 0) {
        if (gpuTrainer) gpuTrainer.trainBatch(batch, steps);
        else totalLoss += this._trainBatch(batch);
        steps++;
      }
      if (gpuTrainer) totalLoss += await gpuTrainer.finishEpoch(steps - epoch * stepsPerEpoch, epoch);
      completed++;
    }
    if (gpuTrainer) await gpuTrainer.finish();
    this.fitted = true;
    this.trainingSummary = {
      users: users.ids.length,
      items: items.ids.length,
      interactions: interactionCount,
      epochs: completed,
      steps,
      loss: totalLoss / Math.max(steps, 1),
      backend: this.backend.name,
      trainingPopularityWeight: this.options.trainingPopularityWeight,
      trainingBackend: gpuTrainer ? "webgpu" : "cpu",
      ...(hasDenseFeatures && this.options.trainingBackend === "webgpu"
        ? { requestedTrainingBackend: "webgpu", denseFeatureTrainingFallback: "cpu" }
        : {}),
      trainingDevice: gpuTrainer?.deviceName ?? "CPU",
      vocabularyBackend: this.options.vocabularyBackend,
      retrievalBackend: this.backend.name,
      streaming: true,
      shuffleBufferSize,
    };
    return this.trainingSummary;
  }

  /** Async in-memory training entry point, required for WebGPU. */
  async fitAsync(interactions) {
    validateInteractions(interactions);
    const rows = interactions;
    return this.fitStream(async function* () {
      yield* rows;
    }, { epochs: this.options.epochs, shuffleBufferSize: Math.max(2, rows.length) });
  }

  /** Release optional native vocabulary stores when the model is no longer needed. */
  dispose() {
    if (this.disposed) return;
    this.users?.close?.();
    this.items?.close?.();
    this.fitted = false;
    this.disposed = true;
  }

  _trainBatch(batch) {
    const dim = this.options.embeddingDimension;
    const size = batch.length;
    const temperature = this.options.temperature;
    const logits = new Float64Array(size * size);
    const userGrad = new Float32Array(size * dim);
    const itemGrad = new Float32Array(size * dim);
    const itemBiasGrad = new Float32Array(size);
    const userActivations = new Array(size);
    const itemActivations = new Array(size);
    const userFeatureOutputs = new Array(size);
    const itemFeatureOutputs = new Array(size);
    for (let i = 0; i < size; i++) {
      const userOffset = batch[i].user * dim;
      const itemOffset = batch[i].item * dim;
      userFeatureOutputs[i] = this._featureOutput("user", batch[i].user, userActivations, i);
      itemFeatureOutputs[i] = this._featureOutput("item", batch[i].item, itemActivations, i);
    }
    let loss = 0;

    for (let i = 0; i < size; i++) {
      const uOffset = batch[i].user * dim;
      const userFeatureOffset = batch[i].user * dim;
      let max = -Infinity;
      for (let j = 0; j < size; j++) {
        // Repeated users/items within a batch are accidental negatives: other
        // observed positives for this user (or duplicate candidate IDs) must
        // not be pushed away from the query embedding.
        if (i !== j && (batch[i].user === batch[j].user || batch[i].item === batch[j].item)) {
          logits[i * size + j] = -Infinity;
          continue;
        }
        const vOffset = batch[j].item * dim;
        const itemFeatureOffset = batch[j].item * dim;
        let dot = 0;
        for (let d = 0; d < dim; d++) {
          const userValue = this.userEmbeddings[uOffset + d] +
            (userFeatureOutputs[i]?.[d] ?? this.userFeatureVectors?.[userFeatureOffset + d] ?? 0);
          const itemValue = this.itemEmbeddings[vOffset + d] +
            (itemFeatureOutputs[j]?.[d] ?? this.itemFeatureVectors?.[itemFeatureOffset + d] ?? 0);
          dot += userValue * itemValue;
        }
        const logit = dot / temperature + this.itemBias[batch[j].item] +
          (this.options.trainingPopularityWeight / temperature) * Math.log1p(this.itemCounts[batch[j].item]);
        logits[i * size + j] = logit;
        if (logit > max) max = logit;
      }
      let denominator = 0;
      for (let j = 0; j < size; j++) denominator += Math.exp(logits[i * size + j] - max);
      const sampleWeight = batch[i].weight ?? 1;
      loss += sampleWeight * (Math.log(denominator) + max - logits[i * size + i]);
      for (let j = 0; j < size; j++) {
        const probability = (Math.exp(logits[i * size + j] - max) / denominator - (i === j ? 1 : 0)) *
          sampleWeight;
        const vOffset = batch[j].item * dim;
        const itemFeatureOffset = batch[j].item * dim;
        for (let d = 0; d < dim; d++) {
          const userValue = this.userEmbeddings[uOffset + d] +
            (userFeatureOutputs[i]?.[d] ?? this.userFeatureVectors?.[userFeatureOffset + d] ?? 0);
          const itemValue = this.itemEmbeddings[vOffset + d] +
            (itemFeatureOutputs[j]?.[d] ?? this.itemFeatureVectors?.[itemFeatureOffset + d] ?? 0);
          userGrad[i * dim + d] += probability * itemValue / temperature;
          itemGrad[j * dim + d] += probability * userValue / temperature;
        }
        itemBiasGrad[j] += probability;
      }
    }

    // Adagrad is a useful fit for sparse ID tables: a given row may only be
    // touched a handful of times, and its step size should not vanish with a
    // large in-batch denominator.
    const scale = this.options.learningRate;
    const userDenseGradients = createDenseFeatureGradients(this.userDenseNetwork);
    const itemDenseGradients = createDenseFeatureGradients(this.itemDenseNetwork);
    for (let i = 0; i < size; i++) {
      const uOffset = batch[i].user * dim;
      const vOffset = batch[i].item * dim;
      for (let d = 0; d < dim; d++) {
        const userIndex = uOffset + d;
        const itemIndex = vOffset + d;
        const userGradient = userGrad[i * dim + d] / size;
        const itemGradient = itemGrad[i * dim + d] / size;
        this.userAccumulator[userIndex] += userGradient * userGradient;
        this.itemAccumulator[itemIndex] += itemGradient * itemGradient;
        this.userEmbeddings[userIndex] -= scale * userGradient / Math.sqrt(this.userAccumulator[userIndex] + 1e-8);
        this.itemEmbeddings[itemIndex] -= scale * itemGradient / Math.sqrt(this.itemAccumulator[itemIndex] + 1e-8);
      }
      if (this.userDenseNetwork) {
        accumulateDenseFeatureGradients(
          this.userDenseNetwork, userActivations[i], userGrad.subarray(i * dim, (i + 1) * dim),
          userDenseGradients,
        );
      }
      if (this.itemDenseNetwork) {
        accumulateDenseFeatureGradients(
          this.itemDenseNetwork, itemActivations[i], itemGrad.subarray(i * dim, (i + 1) * dim),
          itemDenseGradients,
        );
      }
      const biasGradient = itemBiasGrad[i] / size;
      const itemIndex = batch[i].item;
      this.itemBiasAccumulator[itemIndex] += biasGradient * biasGradient;
      this.itemBias[itemIndex] -= scale * biasGradient / Math.sqrt(this.itemBiasAccumulator[itemIndex] + 1e-8);
    }
    applyDenseFeatureGradients(this.userDenseNetwork, userDenseGradients, scale, size);
    applyDenseFeatureGradients(this.itemDenseNetwork, itemDenseGradients, scale, size);
    return loss / size;
  }

  _initializeDenseNetworks() {
    const dimension = this.options.embeddingDimension;
    this._denseFeatureCache = null;
    this.userDenseNetwork = createDenseFeatureNetwork(
      dimension, this.featureHiddenLayers.user, this.options.seed ^ 0x243f6a88,
    );
    this.itemDenseNetwork = createDenseFeatureNetwork(
      dimension, this.featureHiddenLayers.item, this.options.seed ^ 0xb7e15162,
    );
  }

  _featureOutput(side, index, activations, position) {
    const network = side === "user" ? this.userDenseNetwork : this.itemDenseNetwork;
    if (!network) return null;
    const vectors = side === "user" ? this.userFeatureVectors : this.itemFeatureVectors;
    const input = vectors?.subarray(
      index * this.options.embeddingDimension,
      (index + 1) * this.options.embeddingDimension,
    ) ?? new Float32Array(this.options.embeddingDimension);
    const result = forwardDenseFeatureNetwork(network, input);
    activations[position] = result;
    return result.at(-1);
  }

  _servingFeatureVector(side, index) {
    const network = side === "user" ? this.userDenseNetwork : this.itemDenseNetwork;
    const vectors = side === "user" ? this.userFeatureVectors : this.itemFeatureVectors;
    if (network) {
      if (this.fitted) {
        this._denseFeatureCache ??= {};
        if (!this._denseFeatureCache[side]) {
          const entities = side === "user" ? this.users.ids : this.items.ids;
          this._denseFeatureCache[side] = Array.from({ length: entities.length }, (_, entity) => {
            const input = vectors?.subarray(
              entity * this.options.embeddingDimension,
              (entity + 1) * this.options.embeddingDimension,
            ) ?? new Float32Array(this.options.embeddingDimension);
            return runDenseFeatureNetwork(network, input);
          });
        }
        return this._denseFeatureCache[side][index];
      }
      const dimension = this.options.embeddingDimension;
      const input = vectors?.subarray(index * dimension, (index + 1) * dimension) ??
        new Float32Array(dimension);
      return runDenseFeatureNetwork(network, input);
    }
    if (!vectors) return null;
    const start = index * this.options.embeddingDimension;
    return vectors.subarray(start, start + this.options.embeddingDimension);
  }

  /** Return a user's dense embedding, or null for an unknown user. */
  getUserEmbedding(userId) {
    this._assertFitted();
    const index = this.users.lookup.get(String(userId));
    if (index === undefined) return null;
    const start = index * this.options.embeddingDimension;
    const result = this.userEmbeddings.slice(start, start + this.options.embeddingDimension);
    const featureVector = this._servingFeatureVector("user", index);
    if (featureVector) {
      for (let d = 0; d < result.length; d++) result[d] += featureVector[d];
    }
    return result;
  }

  /** Return an item's dense embedding, or null for an unknown item. */
  getItemEmbedding(itemId) {
    this._assertFitted();
    const index = this.items.lookup.get(String(itemId));
    if (index === undefined) return null;
    const start = index * this.options.embeddingDimension;
    const result = this.itemEmbeddings.slice(start, start + this.options.embeddingDimension);
    const featureVector = this._servingFeatureVector("item", index);
    if (featureVector) {
      for (let d = 0; d < result.length; d++) result[d] += featureVector[d];
    }
    return result;
  }

  score(userId, itemId) {
    this._assertFitted();
    const user = this.users.lookup.get(String(userId));
    const item = this.items.lookup.get(String(itemId));
    if (user === undefined || item === undefined) return null;
    const dim = this.options.embeddingDimension;
    let dot = 0;
    const userOffset = user * dim;
    const itemOffset = item * dim;
    const userFeatures = this._servingFeatureVector("user", user);
    const itemFeatures = this._servingFeatureVector("item", item);
    for (let d = 0; d < dim; d++) {
      const userValue = this.userEmbeddings[userOffset + d] + (userFeatures?.[d] ?? 0);
      const itemValue = this.itemEmbeddings[itemOffset + d] + (itemFeatures?.[d] ?? 0);
      dot += userValue * itemValue;
    }
    return dot + this.options.temperature * this.itemBias[item] +
      this.options.popularityWeight * Math.log1p(this.itemCounts[item]);
  }

  /**
   * Return the highest-scoring items. Supports excludeItems to omit already-seen
   * entries. A GPU backend may be injected with scoreBatch(queries, candidates).
   */
  recommend(userId, { k = 10, excludeItems = [], candidates, backend = this.backend } = {}) {
    this._assertFitted();
    if (!Number.isInteger(k) || k < 0) throw new RangeError("k must be a non-negative integer");
    const user = this.users.lookup.get(String(userId));
    if (user === undefined || k === 0) return [];
    const dim = this.options.embeddingDimension;
    let userVector = this.userEmbeddings.subarray(user * dim, (user + 1) * dim);
    const userFeatures = this._servingFeatureVector("user", user);
    if (userFeatures) {
      userVector = Float32Array.from(userVector, (value, d) => value + userFeatures[d]);
    }
    if (!candidates && !backend.scoreBatch) {
      const excluded = new Set(excludeItems
        .map((itemId) => this.items.lookup.get(String(itemId)))
        .filter((item) => item !== undefined));
      const top = [];
      for (let item = 0; item < this.items.ids.length; item++) {
        if (excluded.has(item)) continue;
        const offset = item * dim;
        let affinity = 0;
        for (let d = 0; d < dim; d++) {
          const itemValue = this.itemEmbeddings[offset + d] +
            (this._servingFeatureVector("item", item)?.[d] ?? 0);
          affinity += userVector[d] * itemValue;
        }
        const entry = {
          item,
          score: affinity + this.options.temperature * this.itemBias[item] +
            this.options.popularityWeight * Math.log1p(this.itemCounts[item]),
        };
        if (top.length < k) {
          top.push(entry);
          top.sort((a, b) => b.score - a.score);
        } else if (entry.score > top[top.length - 1].score) {
          top[top.length - 1] = entry;
          top.sort((a, b) => b.score - a.score);
        }
      }
      return top.map(({ item, score }) => ({ itemId: this.items.ids[item], score }));
    }
    const excluded = new Set(excludeItems.map(String));
    const ids = candidates ? candidates.map(String) : Array.from(this.items.ids);
    const candidateVectors = [];
    const candidateIds = [];
    for (const id of ids) {
      const item = this.items.lookup.get(id);
      if (item !== undefined && !excluded.has(id)) {
        candidateIds.push(id);
        const vector = this.itemEmbeddings.subarray(item * dim, (item + 1) * dim);
        const itemFeatures = this._servingFeatureVector("item", item);
        candidateVectors.push(itemFeatures
          ? Float32Array.from(vector, (value, d) => value + itemFeatures[d])
          : vector);
      }
    }
    let scores = backend.scoreBatch
      ? backend.scoreBatch(userVector, candidateVectors)
      : candidateVectors.map((vector, index) => {
        const itemIndex = this.items.lookup.get(candidateIds[index]);
        return dot(userVector, vector) + this.options.temperature * this.itemBias[itemIndex] +
          this.options.popularityWeight * Math.log1p(this.itemCounts[itemIndex]);
      });
    if (backend.scoreBatch) {
      scores = Array.from(scores, (score, i) =>
        score + this.options.temperature * this.itemBias[this.items.lookup.get(candidateIds[i])] +
          this.options.popularityWeight * Math.log1p(this.itemCounts[this.items.lookup.get(candidateIds[i])]));
    }
    if (scores.length !== candidateIds.length) throw new Error("backend scoreBatch returned an invalid number of scores");
    const top = [];
    for (let i = 0; i < scores.length; i++) {
      const entry = { itemId: candidateIds[i], score: scores[i] };
      if (top.length < k) {
        top.push(entry);
        top.sort((a, b) => b.score - a.score);
      } else if (entry.score > top[top.length - 1].score) {
        top[top.length - 1] = entry;
        top.sort((a, b) => b.score - a.score);
      }
    }
    return top;
  }

  /** Save serving weights and vocabularies to a portable versioned binary file. */
  async save(path) {
    this._assertFitted();
    await writeModelFile(path, this);
    return path;
  }

  /** Load a model written by save(). Custom scoring adapters are not serialized. */
  static async load(path) {
    const saved = await readModelFile(path);
    const model = new TwoTowerRecommender({ ...saved.options, backend: "cpu" });
    const dimension = model.options.embeddingDimension;
    if (saved.users.ids.length * dimension !== saved.arrays.userEmbeddings.length ||
        saved.items.ids.length * dimension !== saved.arrays.itemEmbeddings.length ||
        ![0, saved.users.ids.length * dimension].includes(saved.arrays.userFeatureVectors.length) ||
        ![0, saved.items.ids.length * dimension].includes(saved.arrays.itemFeatureVectors.length) ||
        saved.arrays.userAccumulator.length !== saved.arrays.userEmbeddings.length ||
        saved.arrays.itemAccumulator.length !== saved.arrays.itemEmbeddings.length ||
        saved.arrays.itemBias.length !== saved.items.ids.length ||
        saved.arrays.itemBiasAccumulator.length !== saved.items.ids.length ||
        saved.arrays.itemCounts.length !== saved.items.ids.length) {
      throw new Error("Model file tensor dimensions do not match its vocabularies or configuration");
    }
    model.users = saved.users;
    model.items = saved.items;
    Object.assign(model, saved.arrays);
    if (model.userFeatureVectors.length === 0) model.userFeatureVectors = null;
    if (model.itemFeatureVectors.length === 0) model.itemFeatureVectors = null;
    model.userDenseNetwork = restoreDenseFeatureNetwork(
      saved.denseNetworks?.user, dimension, model.featureHiddenLayers.user,
    );
    model.itemDenseNetwork = restoreDenseFeatureNetwork(
      saved.denseNetworks?.item, dimension, model.featureHiddenLayers.item,
    );
    model.trainingSummary = saved.trainingSummary;
    if (model.trainingSummary) {
      model.trainingSummary.backend = "cpu";
      model.trainingSummary.retrievalBackend = "cpu";
    }
    model.fitted = true;
    return model;
  }

  _assertFitted() {
    if (!this.fitted) throw new Error("Call fit() before using the model");
  }
}

const MODEL_MAGIC = Buffer.from("TTRJSM01");
const MODEL_VERSION = 3;
const SAVED_TENSORS = [
  "userEmbeddings",
  "itemEmbeddings",
  "userFeatureVectors",
  "itemFeatureVectors",
  "userAccumulator",
  "itemAccumulator",
  "itemBias",
  "itemBiasAccumulator",
  "itemCounts",
];

function serializeDenseFeatureNetwork(network) {
  return network?.layers.map(({ inputDimension, outputDimension, weights, biases }) => ({
    inputDimension,
    outputDimension,
    weights: Array.from(weights),
    biases: Array.from(biases),
  })) ?? null;
}

function restoreDenseFeatureNetwork(saved, dimension, hiddenLayers) {
  if (!hiddenLayers.length) {
    if (saved) throw new Error("Model file contains an unexpected dense feature network");
    return null;
  }
  if (!Array.isArray(saved) || saved.length !== hiddenLayers.length + 1) {
    throw new Error("Model file dense feature network does not match its configuration");
  }
  const widths = [dimension, ...hiddenLayers, dimension];
  return {
    layers: saved.map((layer, index) => {
      const inputDimension = widths[index];
      const outputDimension = widths[index + 1];
      if (layer.inputDimension !== inputDimension || layer.outputDimension !== outputDimension ||
          !Array.isArray(layer.weights) || layer.weights.length !== inputDimension * outputDimension ||
          !Array.isArray(layer.biases) || layer.biases.length !== outputDimension ||
          [...layer.weights, ...layer.biases].some((value) => !Number.isFinite(value))) {
        throw new Error("Invalid dense feature layer in model file");
      }
      return {
        inputDimension,
        outputDimension,
        weights: Float32Array.from(layer.weights),
        biases: Float32Array.from(layer.biases),
        weightAccumulator: new Float32Array(inputDimension * outputDimension),
        biasAccumulator: new Float32Array(outputDimension),
      };
    }),
  };
}

async function writeAll(file, buffer, position) {
  let offset = 0;
  while (offset < buffer.length) {
    const result = await file.write(buffer, offset, buffer.length - offset, position + offset);
    if (result.bytesWritten === 0) throw new Error("Unable to write complete model file");
    offset += result.bytesWritten;
  }
}

async function readAll(file, buffer, position) {
  let offset = 0;
  while (offset < buffer.length) {
    const result = await file.read(buffer, offset, buffer.length - offset, position + offset);
    if (result.bytesRead === 0) throw new Error("Model file is truncated");
    offset += result.bytesRead;
  }
}

async function writeModelFile(path, model) {
  if (endianness() !== "LE") throw new Error("Model files currently require a little-endian host");
  const options = Object.fromEntries(
    ["embeddingDimension", "epochs", "batchSize", "learningRate", "temperature",
      "trainingPopularityWeight", "popularityWeight", "seed", "featureHiddenLayers"]
      .map((key) => [key, model.options[key]])
  );
  options.featureSchema = model.featureSchema;
  const arrays = {};
  let payloadBytes = 0;
  for (const name of SAVED_TENSORS) {
    const values = model[name] ?? new Float32Array(0);
    arrays[name] = { offset: payloadBytes, length: values.length, byteLength: values.byteLength };
    payloadBytes += values.byteLength;
  }
  const manifest = {
    version: MODEL_VERSION,
    byteOrder: "LE",
      options,
      userIds: Array.from(model.users.ids),
      itemIds: Array.from(model.items.ids),
    tensors: arrays,
    denseNetworks: {
      user: serializeDenseFeatureNetwork(model.userDenseNetwork),
      item: serializeDenseFeatureNetwork(model.itemDenseNetwork),
    },
    trainingSummary: model.trainingSummary ?? null,
  };
  const manifestBuffer = Buffer.from(JSON.stringify(manifest));
  if (manifestBuffer.length > 0xffffffff) throw new RangeError("Model manifest is too large");
  const header = Buffer.alloc(12);
  MODEL_MAGIC.copy(header, 0);
  header.writeUInt32LE(manifestBuffer.length, 8);

  const temporaryPath = `${path}.tmp-${process.pid}-${Math.random().toString(16).slice(2)}`;
  let file;
  try {
    file = await open(temporaryPath, "wx");
    await writeAll(file, header, 0);
    await writeAll(file, manifestBuffer, header.length);
    const payloadStart = header.length + manifestBuffer.length;
    for (const name of SAVED_TENSORS) {
      const values = model[name] ?? new Float32Array(0);
      const bytes = Buffer.from(values.buffer, values.byteOffset, values.byteLength);
      await writeAll(file, bytes, payloadStart + arrays[name].offset);
    }
    await file.sync();
    await file.close();
    file = undefined;
    await rename(temporaryPath, path);
  } catch (error) {
    if (file) await file.close().catch(() => {});
    await unlink(temporaryPath).catch(() => {});
    throw error;
  }
}

async function readModelFile(path) {
  if (endianness() !== "LE") throw new Error("Model files currently require a little-endian host");
  const file = await open(path, "r");
  try {
    const stat = await file.stat();
    const header = Buffer.alloc(12);
    await readAll(file, header, 0);
    if (!header.subarray(0, 8).equals(MODEL_MAGIC)) throw new Error("Not a two-tower JS model file");
    const manifestLength = header.readUInt32LE(8);
    const payloadStart = header.length + manifestLength;
    if (payloadStart > stat.size) throw new Error("Model file is truncated");
    const manifestBuffer = Buffer.alloc(manifestLength);
    await readAll(file, manifestBuffer, header.length);
    const manifest = JSON.parse(manifestBuffer.toString("utf8"));
    if (![1, 2, MODEL_VERSION].includes(manifest.version) || manifest.byteOrder !== "LE") {
      throw new Error(`Unsupported model file version: ${manifest.version}`);
    }
    if (!Array.isArray(manifest.userIds) || !Array.isArray(manifest.itemIds) ||
        !manifest.tensors || !manifest.options) {
      throw new Error("Model file manifest is invalid");
    }
    const arrays = {};
    let expectedOffset = 0;
    const tensorNames = manifest.version === 1
      ? SAVED_TENSORS.filter((name) => name !== "userFeatureVectors" && name !== "itemFeatureVectors")
      : SAVED_TENSORS;
    for (const name of tensorNames) {
      const tensor = manifest.tensors[name];
      if (!tensor || !Number.isSafeInteger(tensor.offset) || tensor.offset !== expectedOffset ||
          !Number.isSafeInteger(tensor.length) || tensor.length < 0 ||
          tensor.byteLength !== tensor.length * Float32Array.BYTES_PER_ELEMENT) {
        throw new Error(`Invalid tensor metadata in model file: ${name}`);
      }
      expectedOffset += tensor.byteLength;
      if (payloadStart + expectedOffset > stat.size) throw new Error(`Truncated tensor in model file: ${name}`);
      const buffer = new ArrayBuffer(tensor.byteLength);
      await readAll(file, Buffer.from(buffer), payloadStart + tensor.offset);
      arrays[name] = new Float32Array(buffer);
    }
    if (manifest.version === 1) {
      arrays.userFeatureVectors = new Float32Array(0);
      arrays.itemFeatureVectors = new Float32Array(0);
    }
    if (payloadStart + expectedOffset !== stat.size) throw new Error("Model file has unexpected trailing data");
    const makeVocabulary = (ids, name) => {
      const lookup = new Map();
      for (let index = 0; index < ids.length; index++) {
        if (typeof ids[index] !== "string" || lookup.has(ids[index])) {
          throw new Error(`Invalid ${name} vocabulary in model file`);
        }
        lookup.set(ids[index], index);
      }
      return { ids, lookup };
    };
    return {
      options: manifest.options,
      users: makeVocabulary(manifest.userIds, "user"),
      items: makeVocabulary(manifest.itemIds, "item"),
      arrays,
      trainingSummary: manifest.trainingSummary,
      denseNetworks: manifest.denseNetworks,
    };
  } finally {
    await file.close();
  }
}

function resolveBackend(backend) {
  if (backend && typeof backend === "object" && typeof backend.scoreBatch === "function") {
    return { name: backend.name ?? "custom", scoreBatch: backend.scoreBatch.bind(backend) };
  }
  if (backend !== "auto" && backend !== "cpu") throw new TypeError('backend must be "auto", "cpu", or an object with scoreBatch()');
  // Node does not currently expose a portable GPU compute API. Keep an explicit
  // CPU fallback rather than silently loading a large native dependency.
  return { name: "cpu" };
}

function initialize(length, seed) {
  const values = new Float32Array(length);
  const random = makeRandom(seed);
  for (let i = 0; i < length; i++) values[i] = (random() * 2 - 1) * 0.05;
  return values;
}

function shuffle(values, random) {
  for (let i = values.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [values[i], values[j]] = [values[j], values[i]];
  }
}

function dot(left, right) {
  let result = 0;
  for (let i = 0; i < left.length; i++) result += left[i] * right[i];
  return result;
}
