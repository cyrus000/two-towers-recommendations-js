const DEFAULT_FEATURE_WEIGHT = 0.1;
const numericProjectionCache = new Map();

export function validateFeatureSchema(schema) {
  if (schema === undefined || schema === null) return null;
  if (typeof schema !== "object" || Array.isArray(schema)) {
    throw new TypeError("featureSchema must be an object with optional user and item sections");
  }
  const normalized = {};
  for (const side of ["user", "item"]) {
    const fields = schema[side] ?? {};
    if (typeof fields !== "object" || Array.isArray(fields)) {
      throw new TypeError(`featureSchema.${side} must be an object`);
    }
    normalized[side] = {};
    for (const [name, definition] of Object.entries(fields)) {
      const spec = typeof definition === "string" ? { type: definition } : definition;
      if (!spec || typeof spec !== "object" ||
          !["categorical", "multiCategorical", "text", "numeric", "numericVector", "datetime", "boolean"].includes(spec.type)) {
        throw new TypeError(`featureSchema.${side}.${name} has an unsupported feature type`);
      }
      if (spec.type === "numeric" &&
          ((spec.mean !== undefined && !Number.isFinite(spec.mean)) ||
           (spec.scale !== undefined && (!Number.isFinite(spec.scale) || spec.scale <= 0)))) {
        throw new RangeError(`featureSchema.${side}.${name} numeric mean/scale must be finite and scale positive`);
      }
      if (spec.weight !== undefined && (!Number.isFinite(spec.weight) || spec.weight < 0)) {
        throw new RangeError(`featureSchema.${side}.${name} weight must be a finite non-negative number`);
      }
      normalized[side][name] = { ...spec, weight: spec.weight ?? DEFAULT_FEATURE_WEIGHT };
    }
  }
  return normalized;
}

function hash32(value, seed) {
  let hash = (2166136261 ^ seed) >>> 0;
  for (let i = 0; i < value.length; i++) {
    hash ^= value.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  hash ^= hash >>> 16;
  hash = Math.imul(hash, 0x7feb352d);
  hash ^= hash >>> 15;
  hash = Math.imul(hash, 0x846ca68b);
  return (hash ^ (hash >>> 16)) >>> 0;
}

function addHashed(vector, token, amount, seed) {
  const hash = hash32(token, seed);
  const index = hash % vector.length;
  const sign = (hash & 0x80000000) === 0 ? 1 : -1;
  vector[index] += sign * amount;
}

function textTokens(value) {
  const words = String(value).toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
  const tokens = words.map((word) => `w:${word}`);
  for (let i = 0; i + 1 < words.length; i++) tokens.push(`b:${words[i]}_${words[i + 1]}`);
  return tokens;
}

function featureValues(value, type) {
  if (value === undefined || value === null || value === "") return [];
  if (type === "text") return textTokens(value);
  if (type === "multiCategorical") {
    const values = Array.isArray(value) || value instanceof Set ? [...value] :
      String(value).split(/[|;,]/);
    return values.map((entry) => String(entry).trim()).filter(Boolean);
  }
  if (type === "categorical") return [String(value)];
  if (type === "boolean") return [value === true || value === 1 || value === "true" ? "true" : "false"];
  if (type === "numericVector") {
    if (!Array.isArray(value) && !ArrayBuffer.isView(value)) {
      throw new TypeError("numericVector features must be arrays or typed arrays");
    }
    return ArrayBuffer.isView(value) ? value : Array.from(value, Number);
  }
  if (type === "datetime") {
    const date = typeof value === "number"
      ? new Date(value < 10_000_000_000 ? value * 1000 : value)
      : new Date(value);
    if (!Number.isFinite(date.getTime())) return [];
    const hour = date.getUTCHours() + date.getUTCMinutes() / 60;
    const weekday = date.getUTCDay() + hour / 24;
    const month = date.getUTCMonth() + date.getUTCDate() / 31;
    return [
      ["hour-sin", Math.sin(2 * Math.PI * hour / 24)],
      ["hour-cos", Math.cos(2 * Math.PI * hour / 24)],
      ["week-sin", Math.sin(2 * Math.PI * weekday / 7)],
      ["week-cos", Math.cos(2 * Math.PI * weekday / 7)],
      ["year-sin", Math.sin(2 * Math.PI * month / 12)],
      ["year-cos", Math.cos(2 * Math.PI * month / 12)],
    ];
  }
  if (type === "numeric") {
    const numeric = Number(value);
    return Number.isFinite(numeric) ? [numeric] : [];
  }
  return [];
}

/**
 * Convert typed side features to a deterministic signed-hash projection. This
 * is deliberately fixed (no learned vocabulary); the ID embeddings learn
 * against these content vectors on both CPU and WebGPU.
 */
export function encodeFeatureVector(values, schema, dimension, seed) {
  if (!schema || Object.keys(schema).length === 0 || !values) return null;
  const result = new Float32Array(dimension);
  let present = false;
  for (const [name, spec] of Object.entries(schema)) {
    const raw = values[name];
    if (raw === undefined || raw === null || raw === "") continue;
    const encoded = featureValues(raw, spec.type);
    if (!encoded.length) continue;
    const scratch = new Float64Array(dimension);
    let count = 0;
    if (spec.type === "numeric") {
      const normalized = (encoded[0] - (spec.mean ?? 0)) / (spec.scale ?? 1);
      for (let d = 0; d < dimension; d++) {
        addHashed(scratch, `${name}\0dimension:${d}`, normalized / Math.sqrt(dimension), seed);
      }
      count = 1;
    } else if (spec.type === "numericVector") {
      const projectionKey = `${dimension}\0${seed}\0${name}\0${encoded.length}`;
      let projection = numericProjectionCache.get(projectionKey);
      if (!projection) {
        const indexes = new Uint32Array(encoded.length);
        const signs = new Int8Array(encoded.length);
        for (let index = 0; index < encoded.length; index++) {
          const hash = hash32(`${name}\0${index}`, seed);
          indexes[index] = hash % dimension;
          signs[index] = (hash & 0x80000000) === 0 ? 1 : -1;
        }
        projection = { indexes, signs };
        numericProjectionCache.set(projectionKey, projection);
      }
      const projectionScale = 1 / Math.sqrt(encoded.length);
      for (let index = 0; index < encoded.length; index++) {
        const numeric = Number(encoded[index]);
        if (!Number.isFinite(numeric)) continue;
        scratch[projection.indexes[index]] += projection.signs[index] * numeric * projectionScale;
        count++;
      }
    } else if (spec.type === "datetime") {
      for (const [component, numeric] of encoded) {
        addHashed(scratch, `${name}\0${component}`, numeric, seed);
      }
      count = encoded.length;
    } else {
      for (const token of encoded) {
        addHashed(scratch, `${name}\0${token}`, 1, seed);
      }
      count = encoded.length;
    }
    if (!count) continue;
    const normalization = spec.type === "numeric" || spec.type === "numericVector" ? 1 : 1 / Math.sqrt(count);
    const scale = spec.weight * normalization;
    for (let d = 0; d < dimension; d++) result[d] += scratch[d] * scale;
    present = true;
  }
  return present ? result : null;
}

export function packFeatureVectors(vectors, count, dimension) {
  if (!vectors.some(Boolean)) return null;
  const packed = new Float32Array(count * dimension);
  for (let index = 0; index < count; index++) {
    const vector = vectors[index];
    if (vector) packed.set(vector, index * dimension);
  }
  return packed;
}
