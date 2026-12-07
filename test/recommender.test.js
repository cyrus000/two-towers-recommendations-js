import test from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, writeFile, rm } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import {
  createWebGPUInferenceScorer,
  evaluateRanking,
  parseInteractionsCsv,
  readInteractionsCsv,
  splitInteractions,
  TwoTowerRecommender,
} from "../index.js";

let hasBeyondHeap = false;
try {
  await import("beyond-heap");
  hasBeyondHeap = true;
} catch {}

test("parses generic CSV columns including quoted values", () => {
  const data = parseInteractionsCsv('customer_id,product_id,rating\n1,10,4.5\n2,"A, B",3\n', {
    userColumn: "customer_id", itemColumn: "product_id", fields: ["rating"],
  });
  assert.deepEqual(data, [
    { userId: "1", itemId: "10", rating: "4.5" },
    { userId: "2", itemId: "A, B", rating: "3" },
  ]);
});

test("encodes typed user/item features, trains, recommends and round-trips them", async () => {
  const interactions = [
    { userId: "u1", itemId: "a", userFeatures: { region: "north" }, itemFeatures: { genres: ["drama"], title: "Quiet River" } },
    { userId: "u1", itemId: "b", userFeatures: { region: "north" }, itemFeatures: { genres: ["comedy"], title: "Funny Day" } },
    { userId: "u2", itemId: "b", userFeatures: { region: "south" }, itemFeatures: { genres: ["comedy"], title: "Funny Day" } },
    { userId: "u2", itemId: "c", userFeatures: { region: "south" }, itemFeatures: { genres: ["drama"], title: "Quiet Night" } },
  ];
  const model = new TwoTowerRecommender({
    embeddingDimension: 8,
    batchSize: 2,
    epochs: 2,
    featureSchema: {
      user: { region: "categorical" },
      item: { genres: "multiCategorical", title: "text" },
    },
  });
  model.fit(interactions);
  assert.equal(model.featureSchema.user.region.weight, 0.1);
  assert.ok(model.userFeatureVectors instanceof Float32Array);
  assert.ok(model.itemFeatureVectors instanceof Float32Array);
  assert.ok([...model.itemFeatureVectors].some((value) => value !== 0));
  assert.ok(Number.isFinite(model.score("u1", "a")));

  const directory = await mkdtemp(join(tmpdir(), "two-towers-features-"));
  const path = join(directory, "features.ttr");
  try {
    await model.save(path);
    const loaded = await TwoTowerRecommender.load(path);
    assert.deepEqual(loaded.featureSchema, model.featureSchema);
    assert.equal(loaded.score("u1", "a"), model.score("u1", "a"));
    assert.deepEqual(loaded.recommend("u1", { k: 2 }), model.recommend("u1", { k: 2 }));
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test("trains optional dense feature towers and preserves them when saved", async () => {
  const rows = [
    { userId: "u1", itemId: "a", userFeatures: { region: "north" }, itemFeatures: { genre: "drama" } },
    { userId: "u1", itemId: "b", userFeatures: { region: "north" }, itemFeatures: { genre: "comedy" } },
    { userId: "u2", itemId: "b", userFeatures: { region: "south" }, itemFeatures: { genre: "comedy" } },
    { userId: "u2", itemId: "c", userFeatures: { region: "south" }, itemFeatures: { genre: "drama" } },
  ];
  const model = new TwoTowerRecommender({
    embeddingDimension: 8,
    batchSize: 2,
    epochs: 2,
    seed: 7,
    featureSchema: { user: { region: "categorical" }, item: { genre: "categorical" } },
    featureHiddenLayers: { user: [6], item: [5, 4] },
  });
  model.fit(rows);
  assert.equal(model.userDenseNetwork.layers.length, 2);
  assert.equal(model.itemDenseNetwork.layers.length, 3);
  assert.ok(model.userDenseNetwork.layers.some((layer) => layer.weightAccumulator.some((value) => value > 0)));
  assert.ok(Number.isFinite(model.score("u1", "a")));
  assert.equal(model._servingFeatureVector("item", model.items.lookup.get("a")),
    model._servingFeatureVector("item", model.items.lookup.get("a")));
  assert.equal(model.getUserEmbedding("u1").length, 8);
  const directory = await mkdtemp(join(tmpdir(), "two-towers-dense-"));
  const path = join(directory, "dense.ttr");
  try {
    await model.save(path);
    const loaded = await TwoTowerRecommender.load(path);
    assert.deepEqual(loaded.featureHiddenLayers, { user: [6], item: [5, 4] });
    assert.equal(loaded.score("u1", "a"), model.score("u1", "a"));
    assert.deepEqual(loaded.recommend("u1", { k: 2 }), model.recommend("u1", { k: 2 }));
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
  assert.throws(() => new TwoTowerRecommender({ featureHiddenLayers: { user: [0] } }), /positive integers/);

  const requestedGpu = new TwoTowerRecommender({
    trainingBackend: "webgpu",
    embeddingDimension: 4,
    batchSize: 2,
    epochs: 1,
    featureSchema: { item: { genre: "categorical" } },
    featureHiddenLayers: { item: [3] },
  });
  const summary = await requestedGpu.fitAsync(rows);
  assert.equal(summary.trainingBackend, "cpu");
  assert.equal(summary.requestedTrainingBackend, "webgpu");
  assert.equal(summary.denseFeatureTrainingFallback, "cpu");
});

test("trains typed features with WebGPU when a runtime and adapter are available", async (t) => {
  let webgpu;
  try {
    webgpu = await import("webgpu");
  } catch {
    t.skip("optional webgpu runtime is not installed");
    return;
  }
  let runtime;
  let adapter;
  try {
    runtime = webgpu.create([]);
    adapter = await runtime.requestAdapter({ powerPreference: "high-performance" });
  } catch {
    runtime?.destroy?.();
    t.skip("WebGPU runtime is installed but unavailable on this host");
    return;
  }
  if (!adapter) {
    runtime.destroy?.();
    t.skip("no WebGPU adapter is available");
    return;
  }
  runtime.destroy?.();
  const model = new TwoTowerRecommender({
    trainingBackend: "webgpu",
    embeddingDimension: 8,
    batchSize: 2,
    epochs: 2,
    featureSchema: { user: { region: "categorical" }, item: { genres: "multiCategorical" } },
  });
  const summary = await model.fitAsync([
    { userId: "u1", itemId: "a", userFeatures: { region: "north" }, itemFeatures: { genres: ["drama"] } },
    { userId: "u1", itemId: "b", userFeatures: { region: "north" }, itemFeatures: { genres: ["comedy"] } },
    { userId: "u2", itemId: "b", userFeatures: { region: "south" }, itemFeatures: { genres: ["comedy"] } },
    { userId: "u2", itemId: "c", userFeatures: { region: "south" }, itemFeatures: { genres: ["drama"] } },
    { userId: "u3", itemId: "d", weight: 0.5, userFeatures: { region: "west" }, itemFeatures: { genres: ["documentary"] } },
  ]);
  assert.equal(summary.trainingBackend, "webgpu");
  assert.ok(Number.isFinite(model.score("u1", "a")));
  assert.equal(model.userFeatureVectors, null);
  assert.equal(model.itemFeatureVectors, null);
});

test("WebGPU inference returns the same top items as CPU inference", async (t) => {
  try {
    await import("webgpu");
  } catch {
    t.skip("optional webgpu runtime is not installed");
    return;
  }
  const model = new TwoTowerRecommender({
    embeddingDimension: 4,
    batchSize: 2,
    epochs: 1,
    featureSchema: { item: { genre: "categorical" } },
    featureHiddenLayers: { item: [4] },
    seed: 3,
  });
  model.fit([
    { userId: "u1", itemId: "a", itemFeatures: { genre: "drama" } },
    { userId: "u1", itemId: "b", itemFeatures: { genre: "comedy" } },
    { userId: "u2", itemId: "a", itemFeatures: { genre: "drama" } },
    { userId: "u2", itemId: "c", itemFeatures: { genre: "action" } },
  ]);
  let scorer;
  try {
    scorer = await createWebGPUInferenceScorer(model);
  } catch (error) {
    if (/adapter|WebGPU/.test(error.message)) {
      t.skip(`WebGPU inference unavailable: ${error.message}`);
      return;
    }
    throw error;
  }
  try {
    const cpu = model.recommend("u1", { k: 3 });
    const gpu = await scorer.recommend("u1", { k: 3 });
    assert.deepEqual(gpu.map((row) => row.itemId), cpu.map((row) => row.itemId));
    for (let index = 0; index < cpu.length; index++) {
      assert.ok(Math.abs(gpu[index].score - cpu[index].score) < 1e-4);
    }
  } finally {
    scorer.close();
  }
});

test("trains, scores pairs and recommends known items in score order", () => {
  const interactions = [
    { userId: "u1", itemId: "a" }, { userId: "u1", itemId: "b" },
    { userId: "u2", itemId: "b" }, { userId: "u2", itemId: "c" },
    { userId: "u3", itemId: "a" }, { userId: "u3", itemId: "c" },
  ];
  const model = new TwoTowerRecommender({ embeddingDimension: 8, epochs: 3, batchSize: 3, seed: 1 });
  const summary = model.fit(interactions);
  assert.equal(summary.users, 3);
  assert.equal(summary.items, 3);
  assert.ok(Number.isFinite(summary.loss));
  assert.ok(Number.isFinite(model.score("u1", "a")));
  const results = model.recommend("u1", { k: 2, excludeItems: ["a"] });
  assert.equal(results.length, 2);
  assert.ok(results[0].score >= results[1].score);
  assert.equal(model.score("unknown", "a"), null);
  assert.deepEqual(model.recommend("unknown"), []);
});

test("supports an injected scoring backend", () => {
  const model = new TwoTowerRecommender({ embeddingDimension: 2, epochs: 1, batchSize: 2,
    backend: { name: "test-accelerator", scoreBatch: (_query, candidates) => candidates.map((_, i) => i) } });
  model.fit([{ userId: "u", itemId: "x" }, { userId: "v", itemId: "y" }]);
  assert.equal(model.trainingSummary.backend, "test-accelerator");
  assert.equal(model.trainingSummary.trainingPopularityWeight, 0.05);
  assert.equal(model.options.popularityWeight, 0.2);
  assert.deepEqual(model.recommend("u", { k: 2 }).map((row) => row.itemId), ["y", "x"]);
});

test("rejects incomplete interactions and use before fit", () => {
  const model = new TwoTowerRecommender();
  assert.throws(() => model.fit([]), /non-empty/);
  assert.throws(() => model.recommend("u"), /fit/);
  assert.throws(() => parseInteractionsCsv("userId,rating\n1,4"), /itemId/);
});

test("selects the asynchronous training backend without changing sync CPU fit", () => {
  const model = new TwoTowerRecommender({ trainingBackend: "webgpu", epochs: 1, batchSize: 2 });
  assert.throws(() => model.fit([{ userId: "u", itemId: "i" }]), /fitAsync\(\) or fitStream/);
  assert.throws(() => new TwoTowerRecommender({ trainingBackend: "cuda" }), /trainingBackend/);
  assert.throws(() => new TwoTowerRecommender({ vocabularyBackend: "unknown" }), /vocabularyBackend/);
});

test("supports an optional off-heap vocabulary backend", { skip: !hasBeyondHeap }, async () => {
  const rows = [
    { userId: "u1", itemId: "a" }, { userId: "u1", itemId: "b" },
    { userId: "u2", itemId: "b" }, { userId: "u2", itemId: "c" },
  ];
  const standard = new TwoTowerRecommender({ embeddingDimension: 4, epochs: 2, batchSize: 2, seed: 7 });
  const offHeap = new TwoTowerRecommender({
    embeddingDimension: 4, epochs: 2, batchSize: 2, seed: 7, vocabularyBackend: "beyond-heap",
  });
  standard.fit(rows);
  await offHeap.fitAsync(rows);
  assert.equal(offHeap.score("u1", "a"), standard.score("u1", "a"));
  assert.deepEqual(offHeap.recommend("u1", { k: 3 }), standard.recommend("u1", { k: 3 }));
  offHeap.dispose();
});

test("reports the optional off-heap dependency when it is not installed", { skip: hasBeyondHeap }, async () => {
  const model = new TwoTowerRecommender({ vocabularyBackend: "beyond-heap" });
  await assert.rejects(
    model.fitStream(async function* () { yield { userId: "u", itemId: "i" }; }),
    /install it with `npm install beyond-heap`/,
  );
});

test("streams repeatable sources with bounded buffering and evaluates ranking", async () => {
  const rows = [
    { userId: "u1", itemId: "a" }, { userId: "u1", itemId: "b" }, { userId: "u1", itemId: "c" },
    { userId: "u2", itemId: "a" }, { userId: "u2", itemId: "b" }, { userId: "u2", itemId: "c" },
  ];
  let passes = 0;
  const source = async function* () {
    passes++;
    yield* rows;
  };
  const model = new TwoTowerRecommender({ embeddingDimension: 4, batchSize: 2, epochs: 2 });
  const summary = await model.fitStream(source, { shuffleBufferSize: 3 });
  assert.equal(passes, 3);
  assert.equal(summary.interactions, rows.length);
  assert.equal(summary.streaming, true);
  assert.ok(Number.isFinite(summary.loss));

  const { train, test: heldOut } = splitInteractions(rows, { testFraction: 0.34, seed: 1 });
  const evalModel = new TwoTowerRecommender({ embeddingDimension: 4, batchSize: 2, epochs: 2 });
  evalModel.fit(train);
  const metrics = evaluateRanking(evalModel, heldOut, { trainInteractions: train, k: 2 });
  assert.equal(metrics.users, 2);
  assert.ok(metrics.recall >= 0 && metrics.recall <= 1);
  assert.ok(metrics.ndcg >= 0 && metrics.ndcg <= 1);
});

test("reads CSV in repeatable streaming passes", async () => {
  const directory = await mkdtemp(join(tmpdir(), "two-towers-"));
  const path = join(directory, "events.csv");
  try {
    await writeFile(path, "\uFEFFcustomer,sku,rating\r\nu1,p1,5\r\nu2,\"p,2\",4\r\nu3,\"p\"\"3\",3\r\n");
    const source = readInteractionsCsv(path, {
      userColumn: "customer", itemColumn: "sku", fields: ["rating"], chunkSize: 1,
    });
    const firstPass = [];
    for await (const row of source()) firstPass.push(row);
    const secondPass = [];
    for await (const row of source()) secondPass.push(row);
    assert.deepEqual(firstPass, [
      { userId: "u1", itemId: "p1", rating: "5" },
      { userId: "u2", itemId: "p,2", rating: "4" },
      { userId: "u3", itemId: 'p"3', rating: "3" },
    ]);
    assert.deepEqual(secondPass, firstPass);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test("reads configured nested feature columns and JSON numeric vectors", async () => {
  const directory = await mkdtemp(join(tmpdir(), "two-towers-feature-csv-"));
  const path = join(directory, "events.csv");
  try {
    await writeFile(path, "userId,itemId,region,genres,vector\nu1,m1,north,drama|comedy,\"[0.2,0.8]\"\n");
    const rows = [];
    for await (const row of readInteractionsCsv(path, {
      featureColumns: { user: { region: "region" }, item: { genres: "genres", vector: "vector" } },
    })()) rows.push(row);
    assert.deepEqual(rows, [{
      userId: "u1", itemId: "m1",
      userFeatures: { region: "north" },
      itemFeatures: { genres: "drama|comedy", vector: [0.2, 0.8] },
    }]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test("ranking evaluation filters seen events and scores the held-out positive", () => {
  const model = new TwoTowerRecommender({ embeddingDimension: 2, epochs: 1, batchSize: 2 });
  const train = [{ userId: "u", itemId: "seen" }, { userId: "v", itemId: "target" }];
  model.fit(train);
  model.userEmbeddings.set([1, 0], model.users.lookup.get("u") * 2);
  model.itemEmbeddings.set([1, 0], model.items.lookup.get("target") * 2);
  model.itemEmbeddings.set([0, 1], model.items.lookup.get("seen") * 2);
  const metrics = evaluateRanking(model, [{ userId: "u", itemId: "target" }], {
    trainInteractions: [{ userId: "u", itemId: "seen" }],
    k: 1,
  });
  assert.equal(metrics.recall, 1);
  assert.equal(metrics.ndcg, 1);
});

test("saves and reloads a portable model file", async () => {
  const directory = await mkdtemp(join(tmpdir(), "two-towers-model-"));
  const path = join(directory, "model.ttr");
  try {
    const model = new TwoTowerRecommender({
      embeddingDimension: 4, epochs: 2, batchSize: 2, seed: 7,
      trainingPopularityWeight: 0.03, popularityWeight: 0.15,
    });
    model.fit([
      { userId: "u1", itemId: "a" }, { userId: "u1", itemId: "b" },
      { userId: "u2", itemId: "b" }, { userId: "u2", itemId: "c" },
    ]);
    const expectedScore = model.score("u1", "a");
    const expectedRecommendations = model.recommend("u1", { k: 3 });
    await model.save(path);

    const loaded = await TwoTowerRecommender.load(path);
    assert.equal(loaded.score("u1", "a"), expectedScore);
    assert.deepEqual(loaded.recommend("u1", { k: 3 }), expectedRecommendations);
    assert.equal(loaded.options.trainingPopularityWeight, 0.03);
    assert.equal(loaded.options.popularityWeight, 0.15);
    assert.equal(loaded.trainingSummary.trainingBackend, "cpu");
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
