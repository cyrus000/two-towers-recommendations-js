function randomGenerator(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

/** Deterministically split interactions, retaining at least one training event per user. */
export function splitInteractions(interactions, { testFraction = 0.2, seed = 42 } = {}) {
  if (!Array.isArray(interactions) || interactions.length < 2) {
    throw new Error("at least two interactions are required");
  }
  if (!(testFraction > 0 && testFraction < 1)) throw new RangeError("testFraction must be between 0 and 1");
  const byUser = new Map();
  for (const interaction of interactions) {
    if (interaction?.userId === undefined || interaction?.itemId === undefined) {
      throw new Error("every interaction must have userId and itemId");
    }
    const key = String(interaction.userId);
    if (!byUser.has(key)) byUser.set(key, []);
    byUser.get(key).push(interaction);
  }
  const random = randomGenerator(seed);
  const train = [];
  const test = [];
  for (const rows of byUser.values()) {
    for (let i = rows.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [rows[i], rows[j]] = [rows[j], rows[i]];
    }
    if (rows.length < 2) train.push(...rows);
    else {
      const testSize = Math.min(rows.length - 1, Math.max(1, Math.floor(rows.length * testFraction)));
      test.push(...rows.slice(0, testSize));
      train.push(...rows.slice(testSize));
    }
  }
  return { train, test };
}

/**
 * Exact full-catalog Recall@K and NDCG@K. Seen training items are filtered.
 * Reports macro-averages over users that have at least one eligible test item.
 */
export function evaluateRanking(model, testInteractions, { k = 10, trainInteractions = [] } = {}) {
  if (!Number.isInteger(k) || k <= 0) throw new RangeError("k must be a positive integer");
  if (!Array.isArray(testInteractions) || testInteractions.length === 0) {
    throw new Error("testInteractions must be a non-empty array");
  }
  const relevantByUser = new Map();
  for (const { userId, itemId } of testInteractions) {
    const user = String(userId);
    if (!relevantByUser.has(user)) relevantByUser.set(user, new Set());
    relevantByUser.get(user).add(String(itemId));
  }
  const seenByUser = new Map();
  for (const { userId, itemId } of trainInteractions) {
    const user = String(userId);
    if (!seenByUser.has(user)) seenByUser.set(user, []);
    seenByUser.get(user).push(String(itemId));
  }

  let recallSum = 0;
  let ndcgSum = 0;
  let evaluatedUsers = 0;
  for (const [userId, relevant] of relevantByUser) {
    const eligible = new Set([...relevant].filter((item) => model.items.lookup.has(item)));
    if (eligible.size === 0 || !model.users.lookup.has(userId)) continue;
    const recommendations = model.recommend(userId, { k, excludeItems: seenByUser.get(userId) ?? [] });
    let hits = 0;
    let dcg = 0;
    for (let rank = 0; rank < recommendations.length; rank++) {
      if (eligible.has(recommendations[rank].itemId)) {
        hits++;
        dcg += 1 / Math.log2(rank + 2);
      }
    }
    const idealHits = Math.min(k, eligible.size);
    let idcg = 0;
    for (let rank = 0; rank < idealHits; rank++) idcg += 1 / Math.log2(rank + 2);
    recallSum += hits / eligible.size;
    ndcgSum += idcg ? dcg / idcg : 0;
    evaluatedUsers++;
  }
  if (!evaluatedUsers) throw new Error("no test users/items are present in the fitted model");
  return {
    k,
    users: evaluatedUsers,
    recall: recallSum / evaluatedUsers,
    ndcg: ndcgSum / evaluatedUsers,
  };
}
