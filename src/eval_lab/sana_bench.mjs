import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";

const LATENT_SIZE = 4 * 32 * 32;
const LATENT_SHAPE = [1, 4, 32, 32];
const HISTORY_SHAPE = [1, 12, 32, 32];
const RGB_SHAPE = [1, 3, 256, 256];
const FRAME_BYTES = LATENT_SIZE * Float32Array.BYTES_PER_ELEMENT;
const PIXELS = 256 * 256;
const RGBA_BYTES = PIXELS * 4;
const ACTION_COUNT = 5;
const PACK_RGBA_WGSL = `
@group(0) @binding(0) var<storage, read> rgb: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  let r = u32(clamp(rgb[i] * 255.0 + 0.5, 0.0, 255.0));
  let g = u32(clamp(rgb[i + 65536u] * 255.0 + 0.5, 0.0, 255.0));
  let b = u32(clamp(rgb[i + 131072u] * 255.0 + 0.5, 0.0, 255.0));
  out[i] = r | (g << 8u) | (b << 16u) | 0xff000000u;
}`;
const ONE_HOT = Array.from({ length: ACTION_COUNT }, (_, idx) => {
  const arr = new Float32Array(ACTION_COUNT);
  arr[idx] = 1;
  return arr;
});

function readF32(path, expectedLength) {
  const buf = readFileSync(path);
  assert.equal(buf.byteLength, expectedLength * 4, `Unexpected size: ${path}`);
  return new Float32Array(buf.buffer, buf.byteOffset, expectedLength);
}

function makeRng(seed) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

function fillGaussian(out, nextRand) {
  for (let i = 0; i < out.length; i += 2) {
    const u1 = Math.max(1 - nextRand(), 1e-12);
    const radius = Math.sqrt(-2 * Math.log(u1));
    const angle = 2 * Math.PI * nextRand();
    out[i] = radius * Math.cos(angle);
    out[i + 1] = radius * Math.sin(angle);
  }
  return out;
}

function rgbaBaseline(rgbData) {
  assert.equal(rgbData.length, 3 * PIXELS, "Invalid decoder output");
  const pixels = new Uint8ClampedArray(PIXELS * 4);
  for (let i = 0; i < PIXELS; i++) {
    pixels[4 * i] = rgbData[i] * 255;
    pixels[4 * i + 1] = rgbData[i + PIXELS] * 255;
    pixels[4 * i + 2] = rgbData[i + 2 * PIXELS] * 255;
    pixels[4 * i + 3] = 255;
  }
  return pixels;
}

function rgbaPacked(rgbData, pixels, packed) {
  assert.equal(rgbData.length, 3 * PIXELS, "Invalid decoder output");
  const gOff = PIXELS;
  const bOff = 2 * PIXELS;
  for (let i = 0; i < PIXELS; i++) {
    const r = Math.min(255, Math.max(0, (rgbData[i] * 255 + 0.5) | 0));
    const g = Math.min(255, Math.max(0, (rgbData[i + gOff] * 255 + 0.5) | 0));
    const b = Math.min(255, Math.max(0, (rgbData[i + bOff] * 255 + 0.5) | 0));
    packed[i] = 0xff000000 | (b << 16) | (g << 8) | r;
  }
  return pixels;
}

function compareArrays(actual, expected) {
  assert.equal(actual.length, expected.length);
  let maxErr = 0;
  let sumAbs = 0;
  let sumSq = 0;
  for (let i = 0; i < actual.length; i++) {
    const v = actual[i];
    assert(Number.isFinite(v), `Non-finite value at index ${i}`);
    const diff = Math.abs(v - expected[i]);
    if (diff > maxErr) maxErr = diff;
    sumAbs += diff;
    sumSq += diff * diff;
  }
  const mae = sumAbs / actual.length;
  const mse = sumSq / actual.length;
  const psnr = -10 * Math.log10(Math.max(mse, 1e-12));
  return { maxErr, mae, psnr };
}

async function readGpuFloat32(device, src, floats) {
  const bytes = floats * 4;
  const staging = device.createBuffer({
    size: bytes,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const commands = device.createCommandEncoder();
  commands.copyBufferToBuffer(src, 0, staging, 0, bytes);
  device.queue.submit([commands.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(staging.getMappedRange()).slice();
  staging.unmap();
  staging.destroy();
  return out;
}

function percentile(sorted, p) {
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil(sorted.length * p) - 1));
  return sorted[idx];
}

async function loadRuntime(backend, variant, nodeModules) {
  const dist = join(nodeModules, "onnxruntime-web/dist");
  assert(existsSync(dist), `Missing onnxruntime-web under ${nodeModules}`);

  const usePureWasm = backend === "wasm" && variant === "v1-opt";
  const bundle = usePureWasm ? "ort.wasm.bundle.min.mjs" : "ort.webgpu.bundle.min.mjs";
  const wasmFile = usePureWasm
    ? "ort-wasm-simd-threaded.wasm"
    : "ort-wasm-simd-threaded.asyncify.wasm";

  if (backend === "webgpu-metal" || backend === "webgpu-vulkan") {
    const require = createRequire(join(nodeModules, "webgpu/package.json"));
    const { create, globals } = require("webgpu");
    Object.assign(globalThis, globals);
    const flag = backend === "webgpu-metal" ? "backend=metal" : "backend=vulkan";
    Object.defineProperty(globalThis, "navigator", {
      value: { gpu: create([flag]) },
      configurable: true,
    });
    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: "high-performance",
    });
    assert(adapter, `WebGPU adapter unavailable for ${backend}`);
    const info = adapter.info || {};
    console.error(
      `[sana_bench] WebGPU adapter: vendor=${info.vendor || "?"} device=${info.device || "?"} desc=${info.description || "?"} fallback=${Boolean(adapter.isFallbackAdapter)}`,
    );
    assert(
      !adapter.isFallbackAdapter &&
        !`${info.device || ""} ${info.description || ""}`
          .toLowerCase()
          .includes("llvmpipe"),
      `Refusing software WebGPU adapter: ${JSON.stringify(info)}`,
    );
    Object.getPrototypeOf(adapter.features).forEach ??= function (cb) {
      new Set(this).forEach(cb);
    };
    const origWriteBuffer = GPUQueue.prototype.writeBuffer;
    GPUQueue.prototype.writeBuffer = function (
      buffer,
      bufferOffset,
      data,
      dataOffset = 0,
      size,
    ) {
      if (ArrayBuffer.isView(data) && data.buffer instanceof SharedArrayBuffer) {
        const bpe = data.BYTES_PER_ELEMENT ?? 1;
        const start = dataOffset * bpe;
        const len = size === undefined ? data.byteLength - start : size * bpe;
        const copy = new Uint8Array(len);
        copy.set(new Uint8Array(data.buffer, data.byteOffset + start, len));
        return origWriteBuffer.call(this, buffer, bufferOffset, copy, 0, len);
      }
      return origWriteBuffer.call(this, buffer, bufferOffset, data, dataOffset, size);
    };
  } else if (backend !== "wasm") {
    throw new Error(`Unknown backend: ${backend}`);
  }

  const ort = await import(join(dist, bundle));
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmBinary = readFileSync(join(dist, wasmFile));
  return ort;
}

async function createPipeline(ort, backend, variant, assetsDir) {
  const stepBytes = readFileSync(join(assetsDir, "step.onnx"));
  const decBytes = readFileSync(join(assetsDir, "decoder_ps.onnx"));
  const seed = readF32(join(assetsDir, "seed.bin"), 3 * LATENT_SIZE);

  const isWebGpu = backend !== "wasm";
  const baseOptions = isWebGpu
    ? { executionProviders: [{ name: "webgpu", preferredLayout: "NHWC" }] }
    : { executionProviders: ["wasm"] };

  if (variant === "v0-baseline") {
    const step = await ort.InferenceSession.create(stepBytes, baseOptions);
    const decoder = await ort.InferenceSession.create(decBytes, baseOptions);
    const historyBuf = seed.slice();
    const historyTensor = new ort.Tensor("float32", historyBuf, HISTORY_SHAPE);
    return {
      reset() {
        historyBuf.set(seed);
      },
      async runStep(actionIdx, noiseBuf) {
        const action = new ort.Tensor("float32", ONE_HOT[actionIdx], [1, 5]);
        const noise = new ort.Tensor("float32", noiseBuf.slice(), LATENT_SHAPE);
        const t0 = performance.now();
        const { latent } = await step.run({ history: historyTensor, action, noise });
        const t1 = performance.now();
        const latData = await latent.getData();
        historyBuf.copyWithin(0, LATENT_SIZE);
        historyBuf.set(latData, 2 * LATENT_SIZE);
        const { rgb } = await decoder.run({ latent });
        const rgbData = await rgb.getData();
        const t2 = performance.now();
        const pixels = rgbaBaseline(rgbData);
        const t3 = performance.now();
        if (isWebGpu) {
          latent.dispose();
          rgb.dispose();
        }
        return {
          latent: latData,
          rgb: rgbData,
          pixels,
          stepMs: t1 - t0,
          decoderMs: t2 - t1,
          rgbaMs: t3 - t2,
          e2eMs: t3 - t0,
        };
      },
      async release() {
        await step.release();
        await decoder.release();
      },
    };
  }

  if (variant === "v1-opt") {
    const optBase = {
      ...baseOptions,
      graphOptimizationLevel: "all",
      enableMemPattern: true,
      enableCpuMemArena: true,
    };
    const pixels = new Uint8ClampedArray(PIXELS * 4);
    const packed = new Uint32Array(pixels.buffer);

    if (!isWebGpu) {
      const step = await ort.InferenceSession.create(stepBytes, optBase);
      const decoder = await ort.InferenceSession.create(decBytes, optBase);
      const historyBuf = seed.slice();
      const historyTensor = new ort.Tensor("float32", historyBuf, HISTORY_SHAPE);
      const actionTensors = ONE_HOT.map((a) => new ort.Tensor("float32", a, [1, 5]));
      const noiseBuf = new Float32Array(LATENT_SIZE);
      const noiseTensor = new ort.Tensor("float32", noiseBuf, LATENT_SHAPE);
      return {
        reset() {
          historyBuf.set(seed);
        },
        async runStep(actionIdx, noiseIn) {
          noiseBuf.set(noiseIn);
          const t0 = performance.now();
          const { latent } = await step.run({
            history: historyTensor,
            action: actionTensors[actionIdx],
            noise: noiseTensor,
          });
          const t1 = performance.now();
          historyBuf.copyWithin(0, LATENT_SIZE);
          historyBuf.set(latent.data, 2 * LATENT_SIZE);
          const { rgb } = await decoder.run({ latent });
          const t2 = performance.now();
          rgbaPacked(rgb.data, pixels, packed);
          const t3 = performance.now();
          return {
            latent: latent.data,
            rgb: rgb.data,
            pixels,
            stepMs: t1 - t0,
            decoderMs: t2 - t1,
            rgbaMs: t3 - t2,
            e2eMs: t3 - t0,
          };
        },
        async release() {
          await step.release();
          await decoder.release();
        },
      };
    }

    const step = await ort.InferenceSession.create(stepBytes, {
      ...optBase,
      preferredOutputLocation: "gpu-buffer",
    });
    const device = await ort.env.webgpu.device;
    const usage =
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const gpuTensor = (dims) => {
      const floats = dims.reduce((a, b) => a * b);
      const buffer = device.createBuffer({ size: Math.ceil(floats / 4) * 16, usage });
      return ort.Tensor.fromGpuBuffer(buffer, { dataType: "float32", dims });
    };
    const inputs = {
      history: gpuTensor(HISTORY_SHAPE),
      action: gpuTensor([1, 5]),
      noise: gpuTensor(LATENT_SHAPE),
    };
    const latent = gpuTensor(LATENT_SHAPE);
    const scratch = device.createBuffer({ size: 2 * FRAME_BYTES, usage });
    const decoder = await ort.InferenceSession.create(decBytes, optBase);
    return {
      reset() {
        device.queue.writeBuffer(inputs.history.gpuBuffer, 0, seed);
      },
      async runStep(actionIdx, noiseIn, needLatent = false) {
        const t0 = performance.now();
        device.queue.writeBuffer(inputs.action.gpuBuffer, 0, ONE_HOT[actionIdx]);
        device.queue.writeBuffer(inputs.noise.gpuBuffer, 0, noiseIn);
        await step.run(inputs, { latent });
        const commands = device.createCommandEncoder();
        commands.copyBufferToBuffer(
          inputs.history.gpuBuffer,
          FRAME_BYTES,
          scratch,
          0,
          2 * FRAME_BYTES,
        );
        commands.copyBufferToBuffer(
          scratch,
          0,
          inputs.history.gpuBuffer,
          0,
          2 * FRAME_BYTES,
        );
        commands.copyBufferToBuffer(
          latent.gpuBuffer,
          0,
          inputs.history.gpuBuffer,
          2 * FRAME_BYTES,
          FRAME_BYTES,
        );
        device.queue.submit([commands.finish()]);
        const t1 = performance.now();
        const { rgb } = await decoder.run({ latent });
        const rgbData = await rgb.getData();
        const t2 = performance.now();
        rgbaPacked(rgbData, pixels, packed);
        const t3 = performance.now();
        const latData = needLatent
          ? await readGpuFloat32(device, latent.gpuBuffer, LATENT_SIZE)
          : null;
        rgb.dispose();
        return {
          latent: latData,
          rgb: rgbData,
          pixels,
          stepMs: t1 - t0,
          decoderMs: t2 - t1,
          rgbaMs: t3 - t2,
          e2eMs: t3 - t0,
        };
      },
      async release() {
        inputs.history.dispose();
        inputs.action.dispose();
        inputs.noise.dispose();
        latent.dispose();
        scratch.destroy();
        await step.release();
        await decoder.release();
      },
    };
  }

  if (variant === "v2-capture" || variant === "v3-fp16-capture") {
    assert(isWebGpu, `${variant} requires a WebGPU backend`);
    const useFp16 = variant === "v3-fp16-capture";
    const sBytes = useFp16
      ? readFileSync(join(assetsDir, "step-fp16.onnx"))
      : stepBytes;
    const dBytes = useFp16
      ? readFileSync(join(assetsDir, "decoder_ps_fp16.onnx"))
      : decBytes;
    const capOpts = {
      executionProviders: [
        { name: "webgpu", preferredLayout: "NHWC", storageBufferCacheMode: "simple" },
      ],
      graphOptimizationLevel: "all",
      enableGraphCapture: true,
    };
    const step = await ort.InferenceSession.create(sBytes, capOpts);
    const decoder = await ort.InferenceSession.create(dBytes, capOpts);
    const device = await ort.env.webgpu.device;
    if (useFp16) {
      assert(device.features.has("shader-f16"), "WebGPU device lacks shader-f16");
    }
    const usage =
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const buffers = [];
    const gpuTensor = (dims) => {
      const floats = dims.reduce((a, b) => a * b);
      const buffer = device.createBuffer({ size: Math.ceil(floats / 4) * 16, usage });
      buffers.push(buffer);
      return ort.Tensor.fromGpuBuffer(buffer, { dataType: "float32", dims });
    };
    const inputs = {
      history: gpuTensor(HISTORY_SHAPE),
      action: gpuTensor([1, 5]),
      noise: gpuTensor(LATENT_SHAPE),
    };
    const latent = gpuTensor(LATENT_SHAPE);
    const rgb = gpuTensor(RGB_SHAPE);
    const scratch = device.createBuffer({ size: 2 * FRAME_BYTES, usage });
    const rgbaBuf = device.createBuffer({
      size: RGBA_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const staging = device.createBuffer({
      size: RGBA_BYTES,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    buffers.push(scratch, rgbaBuf, staging);
    const packPipe = device.createComputePipeline({
      layout: "auto",
      compute: {
        module: device.createShaderModule({ code: PACK_RGBA_WGSL }),
        entryPoint: "main",
      },
    });
    const packBind = device.createBindGroup({
      layout: packPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: rgb.gpuBuffer } },
        { binding: 1, resource: { buffer: rgbaBuf } },
      ],
    });
    return {
      reset() {
        device.queue.writeBuffer(inputs.history.gpuBuffer, 0, seed);
      },
      async runStep(actionIdx, noiseIn, needLatent = false) {
        const t0 = performance.now();
        device.queue.writeBuffer(inputs.action.gpuBuffer, 0, ONE_HOT[actionIdx]);
        device.queue.writeBuffer(inputs.noise.gpuBuffer, 0, noiseIn);
        await step.run(inputs, { latent });
        const t1 = performance.now();
        await decoder.run({ latent }, { rgb });
        const t2 = performance.now();
        const commands = device.createCommandEncoder();
        commands.copyBufferToBuffer(
          inputs.history.gpuBuffer,
          FRAME_BYTES,
          scratch,
          0,
          2 * FRAME_BYTES,
        );
        commands.copyBufferToBuffer(
          scratch,
          0,
          inputs.history.gpuBuffer,
          0,
          2 * FRAME_BYTES,
        );
        commands.copyBufferToBuffer(
          latent.gpuBuffer,
          0,
          inputs.history.gpuBuffer,
          2 * FRAME_BYTES,
          FRAME_BYTES,
        );
        const pass = commands.beginComputePass();
        pass.setPipeline(packPipe);
        pass.setBindGroup(0, packBind);
        pass.dispatchWorkgroups(PIXELS / 256);
        pass.end();
        commands.copyBufferToBuffer(rgbaBuf, 0, staging, 0, RGBA_BYTES);
        device.queue.submit([commands.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        const outPixels = new Uint8ClampedArray(staging.getMappedRange().slice(0));
        staging.unmap();
        const t3 = performance.now();
        const latData = needLatent
          ? await readGpuFloat32(device, latent.gpuBuffer, LATENT_SIZE)
          : null;
        const rgbData = needLatent
          ? await readGpuFloat32(device, rgb.gpuBuffer, 3 * PIXELS)
          : null;
        return {
          latent: latData,
          rgb: rgbData,
          pixels: outPixels,
          stepMs: t1 - t0,
          decoderMs: t2 - t1,
          rgbaMs: t3 - t2,
          e2eMs: t3 - t0,
        };
      },
      async release() {
        await step.release();
        await decoder.release();
        for (const buf of buffers) buf.destroy();
      },
    };
  }

  throw new Error(`Unknown variant: ${variant}`);
}

async function runParity(pipeline, assetsDir) {
  const noise = readF32(join(assetsDir, "noise.bin"), LATENT_SIZE);
  const refLatent = readF32(join(assetsDir, "ref_latent.bin"), LATENT_SIZE);
  const refViewer = readF32(join(assetsDir, "ref_viewer_rgb.bin"), 3 * PIXELS);
  const refPs = readF32(join(assetsDir, "ref_ps_rgb.bin"), 3 * PIXELS);

  pipeline.reset();
  const left = await pipeline.runStep(0, noise, true);
  const latCmp = compareArrays(left.latent, refLatent);
  const psCmp = compareArrays(left.rgb, refPs);
  const viewerCmp = compareArrays(left.rgb, refViewer);

  const signatures = new Set();
  for (let action = 0; action < ACTION_COUNT; action++) {
    pipeline.reset();
    const out = await pipeline.runStep(action, noise, true);
    let checksum = 0;
    for (let i = 0; i < out.latent.length; i += 37) checksum += out.latent[i];
    signatures.add(checksum.toFixed(4));
  }
  assert.equal(signatures.size, ACTION_COUNT, "Expected 5 distinct action outputs");

  const pass =
    latCmp.mae < 0.02 && psCmp.psnr >= 35.0 && viewerCmp.psnr >= 30.0 ? 1.0 : 0.0;
  return {
    latent_max_err: Number(latCmp.maxErr.toFixed(6)),
    latent_mae: Number(latCmp.mae.toFixed(6)),
    rgb_max_err_vs_baseline: Number(psCmp.maxErr.toFixed(6)),
    rgb_psnr_vs_baseline_db: Number(psCmp.psnr.toFixed(3)),
    rgb_psnr_vs_viewer_db: Number(viewerCmp.psnr.toFixed(3)),
    rgb_mae_vs_viewer: Number(viewerCmp.mae.toFixed(6)),
    distinct_actions: signatures.size,
    quality_pass: pass,
  };
}

async function runFps(pipeline, warmup, frames) {
  const nextRand = makeRng(42);
  const noiseBuf = new Float32Array(LATENT_SIZE);
  pipeline.reset();
  const firstNoise = fillGaussian(new Float32Array(LATENT_SIZE), makeRng(7));
  const seedFrame = (await pipeline.runStep(0, firstNoise, false)).pixels.slice();

  pipeline.reset();
  const stepTimes = [];
  const decTimes = [];
  const rgbaTimes = [];
  const e2eTimes = [];
  let lastFrame = null;

  for (let i = 0; i < warmup + frames; i++) {
    fillGaussian(noiseBuf, nextRand);
    const out = await pipeline.runStep(i % ACTION_COUNT, noiseBuf, false);
    assert.equal(out.pixels.length, PIXELS * 4);
    if (i >= warmup) {
      stepTimes.push(out.stepMs);
      decTimes.push(out.decoderMs);
      rgbaTimes.push(out.rgbaMs);
      e2eTimes.push(out.e2eMs);
      lastFrame = out.pixels.slice();
    }
  }

  let changed = false;
  for (let i = 0; i < seedFrame.length; i++) {
    if (seedFrame[i] !== lastFrame[i]) {
      changed = true;
      break;
    }
  }
  assert(changed, "Rollout produced identical pixels");

  pipeline.reset();
  const resetFrame = (await pipeline.runStep(0, firstNoise, false)).pixels;
  assert.deepEqual(resetFrame, seedFrame, "Reset did not reproduce initial frame");

  const totalMs = e2eTimes.reduce((a, b) => a + b, 0);
  stepTimes.sort((a, b) => a - b);
  decTimes.sort((a, b) => a - b);
  rgbaTimes.sort((a, b) => a - b);
  e2eTimes.sort((a, b) => a - b);

  const e2eMed = percentile(e2eTimes, 0.5);
  return {
    e2e_fps: Number(((frames * 1000) / totalMs).toFixed(3)),
    e2e_median_fps: Number((1000 / e2eMed).toFixed(3)),
    e2e_median_ms: Number(e2eMed.toFixed(2)),
    e2e_p95_ms: Number(percentile(e2eTimes, 0.95).toFixed(2)),
    step_median_ms: Number(percentile(stepTimes, 0.5).toFixed(2)),
    decoder_median_ms: Number(percentile(decTimes, 0.5).toFixed(2)),
    rgba_median_ms: Number(percentile(rgbaTimes, 0.5).toFixed(2)),
    warmup_frames: warmup,
    timed_frames: frames,
  };
}

async function main() {
  const [caseName, backend, variant, assetsDir, warmupStr, framesStr] =
    process.argv.slice(2);
  assert(
    caseName && backend && variant && assetsDir && warmupStr && framesStr,
    "Usage: node sana_bench.mjs <parity|fps> <backend> <variant> <assets_dir> <warmup> <frames>",
  );
  const nodeModules = process.env.EVAL_LAB_NODE_MODULES;
  assert(nodeModules, "Missing EVAL_LAB_NODE_MODULES");
  const warmup = Number.parseInt(warmupStr, 10);
  const frames = Number.parseInt(framesStr, 10);
  assert(Number.isInteger(warmup) && warmup >= 0 && warmup <= 50, "Invalid warmup");
  assert(Number.isInteger(frames) && frames >= 1 && frames <= 200, "Invalid frames");

  const ort = await loadRuntime(backend, variant, nodeModules);
  const pipeline = await createPipeline(ort, backend, variant, assetsDir);
  try {
    let result;
    if (caseName === "parity") {
      result = await runParity(pipeline, assetsDir);
    } else if (caseName === "fps") {
      result = await runFps(pipeline, warmup, frames);
    } else {
      throw new Error(`Unknown case: ${caseName}`);
    }
    console.log(JSON.stringify(result));
  } finally {
    await pipeline.release();
  }
}

await main();
