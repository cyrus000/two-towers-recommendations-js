const WORKGROUP_SIZE = 64;

const SCORE_SHADER = /* wgsl */`
struct Params {
  itemCount: u32,
  dimension: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> query: array<f32>;
@group(0) @binding(2) var<storage, read> items: array<f32>;
@group(0) @binding(3) var<storage, read_write> scores: array<f32>;

@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let item = id.x;
  if (item >= params.itemCount) { return; }
  var affinity = 0.0;
  for (var d = 0u; d < params.dimension; d++) {
    affinity += query[d] * items[item * params.dimension + d];
  }
  scores[item] = affinity;
}`;

export async function createWebGPUInferenceScorer(model) {
  let gpu = globalThis.navigator?.gpu;
  let runtime;
  if (!gpu) {
    let webgpu;
    try {
      webgpu = await import("webgpu");
    } catch (error) {
      throw new Error('WebGPU inference requires the optional "webgpu" runtime; install it with `npm install webgpu`', { cause: error });
    }
    runtime = webgpu.create([]);
    gpu = runtime;
  }

  let device;
  try {
    const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("No WebGPU adapter is available");
    device = await adapter.requestDevice({
      requiredLimits: {
        maxBufferSize: adapter.limits.maxBufferSize,
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      },
    });
    const globals = runtime ? (await import("webgpu")).globals : globalThis;
    const usage = globals.GPUBufferUsage;
    const mapMode = globals.GPUMapMode;
    const dimension = model.options.embeddingDimension;
    const itemCount = model.items.ids.length;
    const itemVectorsData = new Float32Array(itemCount * dimension);
    for (let index = 0; index < itemCount; index++) {
      itemVectorsData.set(model.getItemEmbedding(model.items.ids[index]), index * dimension);
    }

    const makeBuffer = (size, flags) => device.createBuffer({ size: Math.max(size, 4), usage: flags });
    const params = makeBuffer(8, usage.UNIFORM | usage.COPY_DST);
    const query = makeBuffer(dimension * 4, usage.STORAGE | usage.COPY_DST);
    const items = makeBuffer(itemVectorsData.byteLength, usage.STORAGE | usage.COPY_DST);
    const scores = makeBuffer(itemCount * 4, usage.STORAGE | usage.COPY_SRC);
    const readback = makeBuffer(itemCount * 4, usage.MAP_READ | usage.COPY_DST);
    const paramsBytes = new ArrayBuffer(8);
    const paramsView = new DataView(paramsBytes);
    paramsView.setUint32(0, itemCount, true);
    paramsView.setUint32(4, dimension, true);
    device.queue.writeBuffer(params, 0, paramsBytes);
    device.queue.writeBuffer(items, 0, itemVectorsData);

    const module = device.createShaderModule({ code: SCORE_SHADER });
    const pipeline = device.createComputePipeline({
      layout: "auto",
      compute: { module, entryPoint: "main" },
    });
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [params, query, items, scores].map((buffer, binding) => ({
        binding,
        resource: { buffer },
      })),
    });

    return {
      adapterName: adapter.info?.device || adapter.info?.description || "WebGPU adapter",
      itemCount,
      async recommend(userId, { k = 10, excludeItems = [] } = {}) {
        const userIndex = model.users.lookup.get(String(userId));
        if (userIndex === undefined || k === 0) return [];
        const queryVector = model.getUserEmbedding(userId);
        if (!queryVector) return [];
        device.queue.writeBuffer(query, 0, queryVector);
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(Math.ceil(itemCount / WORKGROUP_SIZE));
        pass.end();
        encoder.copyBufferToBuffer(scores, 0, readback, 0, itemCount * 4);
        device.queue.submit([encoder.finish()]);
        await readback.mapAsync(mapMode.READ);
        const affinities = new Float32Array(readback.getMappedRange()).slice();
        readback.unmap();

        const excluded = new Set(excludeItems
          .map((itemId) => model.items.lookup.get(String(itemId)))
          .filter((item) => item !== undefined));
        const top = [];
        for (let item = 0; item < itemCount; item++) {
          if (excluded.has(item)) continue;
          const score = affinities[item] + model.options.temperature * model.itemBias[item] +
            model.options.popularityWeight * Math.log1p(model.itemCounts[item]);
          const entry = { itemId: model.items.ids[item], score };
          if (top.length < k) {
            top.push(entry);
            top.sort((left, right) => right.score - left.score);
          } else if (score > top[top.length - 1].score) {
            top[top.length - 1] = entry;
            top.sort((left, right) => right.score - left.score);
          }
        }
        return top;
      },
      close() {
        for (const buffer of [params, query, items, scores, readback]) buffer.destroy();
        device.destroy();
        runtime?.destroy?.();
      },
    };
  } catch (error) {
    device?.destroy();
    runtime?.destroy?.();
    throw error;
  }
}
