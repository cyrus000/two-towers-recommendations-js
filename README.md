# two-towers-recommendations-js

A generic two-tower recommender for retrieval. It learns user and item ID embeddings with in-batch sampled-softmax loss and can combine them with typed user/item content features. Ranking uses embedding affinity, an item bias, and an optional popularity adjustment. The core package has no TensorFlow dependency.

## Data format

Each training event represents one user–item interaction:

```js
const interactions = [
  { userId: "customer-7", itemId: "product-42" },
  { userId: "customer-7", itemId: "product-18" },
  { userId: "customer-9", itemId: "product-42" },
];
```

IDs can be numbers or strings; the package stores them as strings. CSV files need a header and configured user/item columns:

```csv
customer_id,product_id,rating,timestamp
customer-7,product-42,5,1735000000
customer-7,product-18,4,1735000100
customer-9,product-42,5,1735000200
```

By default, each row is treated as a positive interaction and only its IDs are used. You can configure typed user/item features and a per-event loss `weight`. Numeric ratings are not automatically interpreted as labels; choose a threshold to turn ratings into positive/omitted events, or use them as sample weights. Explicit negative labels are not currently supported.

## Typed features

Declare features in `featureSchema` and pass stable entity attributes as `userFeatures` and `itemFeatures` on interactions. Supported types are `categorical`, `multiCategorical`, `text`, `numeric`, `numericVector`, `datetime`, and `boolean`:

```js
const model = new TwoTowerRecommender({
  embeddingDimension: 32,
  featureHiddenLayers: { user: [64], item: [64, 32] },
  featureSchema: {
    user: {
      region: "categorical",
      interests: "multiCategorical",
      profileText: "text",
      accountAgeDays: { type: "numeric", mean: 365, scale: 180 },
    },
    item: {
      genres: "multiCategorical",
      title: "text",
      qualitySignals: "numericVector",
      publishedAt: "datetime",
      available: "boolean",
    },
  },
});
await model.fitStream(async function* () {
  yield {
    userId: "customer-7",
    itemId: "product-42",
    userFeatures: { region: "west", interests: ["cooking", "travel"], accountAgeDays: 410 },
    itemFeatures: {
      genres: ["home", "kitchen"],
      title: "Compact espresso maker",
      qualitySignals: [0.82, 0.17, 0.61],
      publishedAt: "2025-02-10T00:00:00Z",
      available: true,
    },
  };
  yield {
    userId: "customer-7",
    itemId: "product-18",
    userFeatures: { region: "west", interests: ["cooking", "travel"], accountAgeDays: 410 },
    itemFeatures: {
      genres: ["home", "appliances"],
      title: "Hand grinder",
      qualitySignals: [0.68, 0.42, 0.55],
      publishedAt: "2024-11-03T00:00:00Z",
      available: true,
    },
  };
}, { epochs: 3 });
```

Categorical/text/vector fields are converted to deterministic signed-hash projections of the configured `embeddingDimension`; text uses word and adjacent-word tokens. Numeric values can be standardized with `mean` and positive `scale`; multi-valued strings are split on `|`, `;`, or `,`. A feature definition can specify a numeric `weight` multiplier (default `0.1`). Missing values contribute zero. Feature values are collected once per ID (provide stable entity-level features, not changing event context). The ID embeddings learn on top of those fixed projections. Feature-aware training works with both CPU and WebGPU; the WebGPU trainer folds projections into GPU embedding buffers.

`featureHiddenLayers` optionally adds trainable dense feature towers. Configure independent hidden widths for each side, for example `{ user: [64], item: [64, 32] }`; omitted or empty arrays keep the default fixed-projection model. Each tower maps the hashed feature vector through ReLU hidden layers and a linear output back to `embeddingDimension`, then adds that result to its learned ID embedding. The MLP weights are trained with backpropagation and Adagrad and are included in saved models. Dense feature towers currently train on CPU; if `trainingBackend: "webgpu"` is requested with non-empty hidden layers, training explicitly falls back to CPU and the summary reports `trainingBackend: "cpu"` with `requestedTrainingBackend: "webgpu"` and `denseFeatureTrainingFallback: "cpu"`. WebGPU continues to train the default fixed-projection model.

CSV columns can be nested into feature objects with `featureColumns`:

```js
const source = readInteractionsCsv("./events.csv", {
  userColumn: "user_id",
  itemColumn: "item_id",
  featureColumns: {
    user: { region: "region", profile: "profile_text" },
    item: { title: "title", genres: "genres", vector: "quality_json" },
  },
});
```

JSON-array column values are parsed as arrays, which is useful for `numericVector`. Use event `weight` to scale an interaction's loss (for example, a normalized rating); weights must be finite and non-negative. Entity features are serialized with the model. This first feature API uses fixed hash projections rather than trainable feature vocabularies/encoders; it does not yet provide cold-start recommendation for IDs absent from training.

## Train and recommend

For a small, already-loaded array, synchronous `fit()` is the simplest path:

```js
import { TwoTowerRecommender } from "two-towers-recommendations-js";

const model = new TwoTowerRecommender({
  embeddingDimension: 32,
  batchSize: 128,
  epochs: 5,
  seed: 42,
});
const summary = model.fit(interactions);
console.log(summary);
console.log(model.recommend("customer-7", { k: 10 }));
```

For a large file, stream it instead of parsing the whole dataset into an array:

```js
import { TwoTowerRecommender, readInteractionsCsv } from "two-towers-recommendations-js";

const source = readInteractionsCsv("./events.csv", {
  userColumn: "customer_id",
  itemColumn: "product_id",
});
const model = new TwoTowerRecommender({
  embeddingDimension: 32,
  batchSize: 128,
  epochs: 5,
});
const summary = await model.fitStream(source, {
  epochs: 5,
  shuffleBufferSize: 10_000,
});
console.log(summary);
console.log(model.recommend("customer-7", { k: 10 }));
await model.save("./recommendations.ttr");
```

`readInteractionsCsv()` returns a repeatable async-iterable factory. `fitStream()` scans once to build vocabularies, then scans once per epoch; event rows are not retained, and the shuffle buffer is bounded. Memory still grows with the number of distinct users/items and their embedding tables.

As a starting point, try 32–64 dimensions, batch size 128, and 3–5 epochs. Keep a validation set separate from the test set, use it to select `popularityWeight`, and report test metrics only after selection. More epochs are not automatically better; use validation metrics to choose. `trainingPopularityWeight` affects the training loss, while `popularityWeight` affects serving scores.

`save(path)` writes the package's versioned `.ttr` binary model format (not TensorFlow SavedModel or ONNX). `TwoTowerRecommender.load(path)` restores the model for CPU serving. Custom scoring adapters are not serialized.

## CPU and WebGPU training

CPU training remains the default. To opt into WebGPU training in Node, install the native Dawn runtime separately (`npm install webgpu`) and use the async API:

```js
const model = new TwoTowerRecommender({
  trainingBackend: "webgpu",
  embeddingDimension: 32,
  batchSize: 128,
  epochs: 3,
});
const summary = await model.fitStream(source, { shuffleBufferSize: 10_000 });
// For an in-memory array, use: await model.fitAsync(interactions)
console.log(summary.trainingDevice);
```

The existing synchronous `fit()` is CPU-only; it throws if `trainingBackend: "webgpu"` is selected. WebGPU runs GPU compute shaders for the in-batch retrieval loss and Adagrad updates, keeps model weights on the device during training, and copies them back when training finishes. GPU results can differ slightly from CPU results because repeated IDs in a batch have their gradients aggregated for race-free updates. `webgpu` is deliberately not a required package dependency; availability depends on the native runtime and a hardware adapter.

The CSV benchmark accepts `TRAINING_BACKEND=cpu` or `TRAINING_BACKEND=webgpu`. Compare runs using the same CSV, split, batch size, dimensions, epochs, and shuffle-buffer size. WebGPU setup and final weight transfer are included in the reported training time.

For CPU training with a large vocabulary, `vocabularyBackend: "beyond-heap"` stores ID-to-index lookups and the reverse ID table in the optional native [`beyond-heap`](https://www.npmjs.com/package/beyond-heap) store, outside V8's heap:

```js
const model = new TwoTowerRecommender({
  trainingBackend: "cpu",
  vocabularyBackend: "beyond-heap",
});
await model.fitStream(source);
// Close the native stores when finished with the model:
model.dispose();
```

`beyond-heap` is an optional peer dependency; install it only if you select this backend: `npm install beyond-heap@^1.0.1`. It requires Node 24.15+, a C++17 toolchain, and Python. This option trades native process memory and additional native lookups for lower V8 heap use; it does not reduce embedding-table memory. The existing synchronous `fit()` remains available with the default `"map"` vocabulary backend; use `fitAsync()` or `fitStream()` with `"beyond-heap"`, then `dispose()` to close the native stores. Saving an off-heap-vocabulary model currently materializes the ID lists into the model manifest, so very large vocabularies may still need a future streaming model-file format. Version 1.0.1 fixes an install-script omission in 1.0.0.

## Evaluation

For a trustworthy offline estimate, keep validation separate from the final test set. This example first holds out test events, then splits the remaining data into training and validation events:

```js
import { evaluateRanking, splitInteractions } from "two-towers-recommendations-js";

const outer = splitInteractions(interactions, { testFraction: 0.2, seed: 42 });
const inner = splitInteractions(outer.train, { testFraction: 0.1, seed: 43 });
const model = new TwoTowerRecommender({ embeddingDimension: 32, epochs: 5, batchSize: 128 });
model.fit(inner.train);

const validation = [0.05, 0.1, 0.2, 0.3].map((weight) => {
  model.options.popularityWeight = weight;
  return {
    weight,
    ...evaluateRanking(model, inner.test, { trainInteractions: inner.train, k: 10 }),
  };
});
const best = validation.reduce((a, b) => b.ndcg > a.ndcg ? b : a);
model.options.popularityWeight = best.weight;
console.log("validation:", best);
console.log("test:", evaluateRanking(model, outer.test, {
  trainInteractions: outer.train,
  k: 10,
}));
```

`splitInteractions(events, { testFraction, seed })` creates a deterministic per-user random-interaction split while preserving at least one training event per user. `evaluateRanking()` excludes known training items and macro-averages Recall@K and NDCG@K across users with eligible test items. For time-sensitive recommendation, use a chronological split instead. The CSV benchmark implements deterministic sampled validation/test users to avoid loading all events into memory.

For a repeatable CSV benchmark against a train-set popularity baseline:

```sh
node scripts/evaluate-csv.js ./events.csv customer_id product_id
```

The script deterministically hashes interactions into an 80/20 split, separates sampled validation and test users, trains from a stream, samples users for exact full-catalog ranking, and reports Recall@10, NDCG@10, latency, throughput, and memory. Environment variables can tune `EPOCHS`, `EMBEDDING_DIMENSION`, `BATCH_SIZE`, `LEARNING_RATE`, `TRAINING_POPULARITY_WEIGHT`, `POPULARITY_WEIGHT`, `SHUFFLE_BUFFER_SIZE`, `USER_SAMPLE_MODULO`, `TRAINING_BACKEND`, and `VOCABULARY_BACKEND`. `RANKING_POPULARITY_WEIGHTS=0,0.05,0.1` compares inference-time popularity blends on validation users and reports selected-weight metrics on separate test users. For explicit feedback, set `VALUE_COLUMN=rating MIN_VALUE=4` to train/evaluate on events at or above that threshold. Metrics are a sampled offline estimate, not a production load test.

## MovieLens 25M example and measured results

Download and unpack the public MovieLens 25M ratings file:

```sh
curl -L https://files.grouplens.org/datasets/movielens/ml-25m.zip -o ml-25m.zip
unzip -q ml-25m.zip
```

The `ratings.csv` header is `userId,movieId,rating,timestamp`. By default each row is one positive `{ userId, itemId }` event; ratings are not implicitly a positive/negative threshold. The ID-only comparison below ignores rating and time. Use `VALUE_COLUMN=rating MIN_VALUE=4` with `evaluate-csv.js` to filter low ratings, or use the feature evaluator's `RATING_WEIGHT=1` to scale each row's training loss by `rating / 5`.

The following matched one-epoch commands use 32-dimensional embeddings, batch size 128, a 10,000-row shuffle buffer, and the same deterministic split and sampled evaluation users:

```sh
# CPU (no optional accelerator install needed)
TRAINING_BACKEND=cpu EPOCHS=1 EMBEDDING_DIMENSION=32 BATCH_SIZE=128 \
SHUFFLE_BUFFER_SIZE=10000 USER_SAMPLE_MODULO=163 TEST_MODULO=5 \
node scripts/evaluate-csv.js ./ml-25m/ratings.csv userId movieId

# WebGPU: first install the Node WebGPU runtime on a compatible machine.
npm install webgpu
TRAINING_BACKEND=webgpu EPOCHS=1 EMBEDDING_DIMENSION=32 BATCH_SIZE=128 \
SHUFFLE_BUFFER_SIZE=10000 USER_SAMPLE_MODULO=163 TEST_MODULO=5 \
node scripts/evaluate-csv.js ./ml-25m/ratings.csv userId movieId
```

The feature-aware evaluator joins `movies.csv` title/genres, user-assigned `tags.csv` text, and `genome-scores.csv` / `genome-tags.csv` relevance signals. It also builds user interaction-count/average-rating profiles and latest-rating datetime features from training-split rows only. The `time` ablation uses a per-user chronological train/validation/test split to avoid look-ahead; the evaluator excludes timestamped user tags in chronological mode. Select any subset for ablation:

```sh
MOVIELENS_FEATURES=genres,title,genome,user-profile,time \
SPLIT_MODE=chronological \
TRAINING_BACKEND=cpu EPOCHS=1 EMBEDDING_DIMENSION=32 BATCH_SIZE=128 \
SHUFFLE_BUFFER_SIZE=10000 USER_SAMPLE_MODULO=327 RANKING_POPULARITY_WEIGHTS=0.05 \
node scripts/evaluate-movielens.js ./ml-25m

# Same split, model settings, and features on WebGPU:
MOVIELENS_FEATURES=genres,title,genome,user-profile,time \
SPLIT_MODE=chronological \
TRAINING_BACKEND=webgpu EPOCHS=1 EMBEDDING_DIMENSION=32 BATCH_SIZE=128 \
SHUFFLE_BUFFER_SIZE=10000 USER_SAMPLE_MODULO=327 RANKING_POPULARITY_WEIGHTS=0.05 \
node scripts/evaluate-movielens.js ./ml-25m
```

Set `MOVIELENS_FEATURES` to `genres`, `title`, `tags`, `genome`, or `user-profile` individually for a same-split random-interaction ablation against the ID-only run. For a valid timestamp test, measure `time` with `SPLIT_MODE=chronological` and compare with an ID-only run using the same split; `time` defaults to chronological. Run the timestamped `tags` feature as a separate random-split experiment, not together with `time`. Keep `RANKING_POPULARITY_WEIGHTS` fixed (default `0.05`) across runs to isolate feature effects; a comma-separated validation sweep is available but costs extra evaluation time. `FEATURE_WEIGHT` (default `0.1`) scales all MovieLens content/profile projections. `genome` uses both numeric tag-relevance vectors and names of high-relevance tags. Set `MIN_RATING=4` to consider only 4+ star ratings positive, or `RATING_WEIGHT=1` to scale interaction loss by rating/5. `links.csv` contains IMDb/TMDb cross-reference IDs; these identify records in external catalogs rather than describing preference, so the evaluator does not treat them as predictive content. Results use sampled users and exact ranking over the full MovieLens item catalog. Compare held-out metrics, not training loss, and tune only on validation users.

The MovieLens evaluator also accepts `DENSE_USER_LAYERS=64,32` and `DENSE_ITEM_LAYERS=64` to add optional trainable MLPs after the corresponding feature projections; omit them for the fixed-projection model. Dense layers currently train on CPU, so a WebGPU request with these settings is reported as a CPU fallback. `TRAINING_SAMPLE_MODULO=N` (default `1`) deterministically trains on roughly 1/N of eligible training events without changing the validation/test split; use the same value for every configuration in a faster comparative ablation and report it with the metrics. The test and validation ranks still use the same sampled users and full known-item catalog.

For example, run the time-aware ID-only comparator with `SPLIT_MODE=chronological USER_SAMPLE_MODULO=327 TRAINING_BACKEND=webgpu node scripts/evaluate-movielens.js ./ml-25m`; leave `MOVIELENS_FEATURES` unset.

The evaluator reports metadata/profile loading as `datasetPreparationSeconds`, separate from `trainingSeconds` (which includes the vocabulary scan, training scan(s), and GPU setup/weight transfer).

The MovieLens 25M zip includes all required files; the ratings-only commands above still work with `evaluate-csv.js`.

Measured on an Apple M4 with Node 26.13.1, using 25,000,095 interactions (20,002,251 train events). Training time includes the vocabulary scan, training pass, and—in the GPU case—WebGPU initialization and copying trained weights back. Ranking metrics are exact full-catalog Recall@10/NDCG@10 averaged over 508 sampled test users; 514 separate sampled users were used for validation.

| One-epoch run | Training time | Events/sec | Recall@10 | NDCG@10 |
|---|---:|---:|---:|---:|
| CPU | 289.04 s | 69,203 | 0.0686 | 0.0977 |
| WebGPU (Apple M4) | **39.65 s** | **504,477** | **0.0706** | **0.1035** |
| Popularity-only baseline | — | — | 0.0859 | 0.1923 |

That matched run shows WebGPU training about **7.3× faster** on this machine, with similar one-epoch quality. Both one-epoch models are below the popularity-only baseline, so treat this as a speed comparison—not a claim that one epoch is sufficient or that the learned ranker is better. For a stronger model, run 3–5 epochs and tune `RANKING_POPULARITY_WEIGHTS` on validation data; do not tune on the test set. The training backend is independent of inference: the standard `recommend()` method is CPU; use the optional `createWebGPUInferenceScorer()` to run candidate dot products on WebGPU.

### Initial feature ablation (WebGPU)

These one-epoch runs used the same random split, 32 dimensions, batch 128, fixed serving popularity weight 0.05, and the same 508 sampled test users. Only feature projection weight changed:

| Configuration | Feature weight | Recall@10 | Δ vs ID-only | NDCG@10 | Δ vs ID-only |
|---|---:|---:|---:|---:|---:|
| ID-only | — | 0.0706 | — | 0.1035 | — |
| Genres + title + user profile | 1.0 | 0.0395 | −0.0311 | 0.0539 | −0.0496 |
| Genres + title + user profile | **0.1 (default)** | **0.0755** | **+0.0049** | **0.1089** | **+0.0054** |

At full strength, hashed content projections overwhelmed the briefly trained ID embeddings; reducing their scale produced a modest gain after one epoch. The 0.1-weight genres/title/profile model scores 0.0755/0.1089, still below the popularity-only baseline (0.0859/0.1923). The full-data dense+genome experiment below adds genome signals and trainable feature towers.

### Full-data dense-feature model

This run used the complete MovieLens 25M ratings file: 25,000,095 rows, 20,002,251 training interactions, all training events (`TRAINING_SAMPLE_MODULO=1`), one epoch, 32 dimensions, batch size 128, and feature weight 0.1. It trained on CPU because dense towers currently use the CPU trainer; `trainingSeconds` was 1,026.09 s, with 21.70 s of dataset preparation. The fitted vocabulary contained 162,541 users and 56,600 rated items. Ranking metrics are exact over the model's full known-item catalog and macro-averaged over 508 sampled test users.

Validation selected the serving popularity weight from `0.05, 0.2, 0.5, 1`:

| Serving popularity weight | Validation Recall@10 | Validation NDCG@10 |
|---:|---:|---:|
| 0.05 | 0.0796 | 0.1171 |
| **0.2 (selected)** | **0.1838** | **0.3825** |
| 0.5 | 0.1301 | 0.2753 |
| 1.0 | 0.1064 | 0.2316 |

| Full-data model | Test Recall@10 | Test NDCG@10 |
|---|---:|---:|
| ID-only WebGPU baseline | 0.0706 | 0.1035 |
| Genres + title + user profile, fixed projections | 0.0755 | 0.1089 |
| **Genres + title + genome + user profile, 32-unit dense layers, serving weight 0.2** | **0.1839** | **0.3663** |
| Popularity-only baseline | 0.0859 | 0.1923 |

The selected mixed-feature/dense model improves over the matched ID-only baseline by +0.1133 Recall@10 and +0.2628 NDCG@10, and also exceeds the popularity-only baseline. These results use the full ratings/training dataset; evaluation still samples users to keep exact full-catalog ranking tractable.

Reproduce the mixed feature+dense configuration (the script also reports the validation metrics):

```sh
MOVIELENS_FEATURES=genres,title,genome,user-profile FEATURE_WEIGHT=0.1 \
DENSE_USER_LAYERS=32 DENSE_ITEM_LAYERS=32 \
TRAINING_BACKEND=cpu EPOCHS=1 EMBEDDING_DIMENSION=32 BATCH_SIZE=128 \
SHUFFLE_BUFFER_SIZE=10000 USER_SAMPLE_MODULO=163 TEST_MODULO=5 \
TRAINING_SAMPLE_MODULO=1 RANKING_POPULARITY_WEIGHTS=0.05,0.2,0.5,1 \
SAVE_MODEL_PATH=./ml25m-genome-dense.ttr \
node scripts/evaluate-movielens.js ./ml-25m
```

The saved model includes the learned dense towers and the validation-selected serving weight. Load it for inference with the regular API:

```js
import { TwoTowerRecommender } from "two-towers-recommendations-js";

const model = await TwoTowerRecommender.load("./ml25m-genome-dense.ttr");
const recommendations = model.recommend("1", { k: 10 });
const pairScore = model.score("1", recommendations[0]?.itemId);
console.log({ recommendations, pairScore });
```

For WebGPU item-vector scoring, create the optional scorer and close it when finished:

```js
import { createWebGPUInferenceScorer } from "two-towers-recommendations-js";

const gpuScorer = await createWebGPUInferenceScorer(model);
try {
  const gpuRecommendations = await gpuScorer.recommend("1", { k: 10 });
  console.log(gpuRecommendations);
} finally {
  gpuScorer.close();
}
```

The GPU scorer uses WebGPU for query/item dot products and returns scores to CPU for item-bias/popularity adjustment and top-k selection. The standard synchronous `model.recommend()` remains the CPU path.

To re-evaluate or tune serving weights on validation/test events without retraining, set `LOAD_MODEL_PATH` instead of starting a training run; use the same dataset directory and split settings used to create the model.

Measure loaded-model inference on a machine with the model file:

```sh
INFERENCE_BACKEND=both INFERENCE_USERS=1000 INFERENCE_WARMUP_USERS=10 INFERENCE_K=10 \
INFERENCE_SCORE_PAIRS=100000 \
npm run benchmark:inference -- ./ml25m-genome-dense.ttr
```

`INFERENCE_BACKEND=both` compares CPU ranking with WebGPU item-vector dot products over the exact same known-item catalog; the WebGPU path transfers scores back and applies bias/popularity and top-k on CPU. `INFERENCE_BACKEND=cpu` or `webgpu` runs one backend. The benchmark reports model-load/setup time, cold first-recommendation latency, warmed recommendation latency/throughput, CPU pair-score throughput, resident memory, and WebGPU top-k overlap with CPU.

Measured on an Apple M4 with Node 26.13.1 using the full-data model (162,541 users, 56,600 known items, 32 dimensions, two 32-unit dense layers; 10 warmup users, then 1,000 recommendation requests at `k=10`):

| Inference backend | Load | Setup | Cold first recommendation | Warm latency (mean / p95) | Throughput |
|---|---:|---:|---:|---:|---:|
| CPU | 34.69 ms | — | 371.24 ms | 9.16 / 9.56 ms | 109.15 requests/sec |
| WebGPU dot products + CPU ranking | 28.95 ms | 132.58 ms | 273.58 ms | **1.17 / 1.24 ms** | **851.5 requests/sec** |

WebGPU delivered about **7.8× recommendation throughput**. The comparison query had 100% top-10 overlap between CPU and GPU. The GPU scorer computes dot products on the Apple M4 adapter; scores are copied back for bias/popularity adjustment and top-k selection on CPU. The CPU run scored pairs at 3.35 million pairs/sec; pair scoring is not part of the GPU recommendation benchmark. The process RSS was 356.7 MiB after CPU benchmarking and 605.1 MiB after GPU benchmarking; the latter includes both loaded model copies and WebGPU buffers.

This is sequential, single-process inference, not a concurrent-load test. Cold first-request times include dense-feature cache creation (and GPU setup is reported separately); warm measurements rank the full 56,600-item model catalog. The model was trained on the complete MovieLens 25M ratings data, not a training subsample.

For a quality-oriented run, keep the same seed/split and sweep the serving popularity weight on validation users:

```sh
TRAINING_BACKEND=cpu EPOCHS=3 EMBEDDING_DIMENSION=32 BATCH_SIZE=128 \
RANKING_POPULARITY_WEIGHTS=0,0.05,0.1,0.2,0.3,0.5,1.0 \
USER_SAMPLE_MODULO=163 TEST_MODULO=5 \
node scripts/evaluate-csv.js ./ml-25m/ratings.csv userId movieId
```

Change `TRAINING_BACKEND=cpu` to `TRAINING_BACKEND=webgpu` for the corresponding GPU run. The validation sweep chooses the serving weight; the reported test metrics use separate users.

## Memory and performance

Streaming bounds event-row memory, not vocabulary memory: by default, user/item strings and `Map` indexes remain on the V8 heap and can reach Node's heap limit before the machine runs out of RAM. Choose `vocabularyBackend: "beyond-heap"` to move those lookup structures into native memory. On 64-bit Node, inspect `v8.getHeapStatistics().heap_size_limit`; `--max-old-space-size` can raise it, subject to available system memory. Embedding weights and Adagrad accumulators are Float32Array buffers outside the ordinary JS object heap and use approximately `8 * (users + items) * embeddingDimension` bytes, plus `12 * items` bytes for item biases, their accumulators, and item counts. Configured feature projections add up to `4 * (users + items) * embeddingDimension` bytes in host memory. Dense feature towers add their weights/Adagrad state (about 8 bytes per parameter), temporary gradients during training, and a serving cache of up to `4 * (users + items) * embeddingDimension` bytes. WebGPU also allocates device copies of model weights and optimizer state, plus up to `8 * batchSize²` bytes for in-batch logits/probabilities and one loss float per batch in an epoch. These allocations are subject to process, system, and device limits.

On the Apple M4 Dawn adapter used for testing, the adapter supports roughly 4 GiB per buffer/storage binding. The trainer requests those adapter-supported limits rather than WebGPU's smaller defaults; requesting a limit does not reserve memory. At 32 dimensions, the per-buffer ceiling is roughly 33.5 million IDs for each individual embedding/accumulator array, though actual RAM pressure can stop training well before that. Apple Silicon uses unified memory, so GPU allocations compete with system RAM instead of using a separate fixed VRAM pool. CPU is the default training and standard recommendation backend; `createWebGPUInferenceScorer()` optionally computes full-catalog candidate dot products on WebGPU. Approximate-nearest-neighbor indexing is not included.

This is a retrieval baseline, not a complete ranking or personalization stack. Rows are positive by default; filter or weight explicit ratings yourself, and explicit negative labels are not supported. Training uses in-batch sampled negatives, masks duplicate user/item collisions, Adagrad updates for sparse embeddings, and a learned item bias plus configurable log-count prior to represent global candidate popularity. `trainingPopularityWeight` controls the prior in the loss; `popularityWeight` independently controls the serving-time score adjustment.

WebGL is primarily a browser API; this Node.js package uses WebGPU for optional GPU training through the separately installed Dawn runtime.

## Tests

```sh
npm test
```
