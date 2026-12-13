import { readFileSync } from "node:fs";
import { createRequire } from "node:module";

const require = createRequire("/Users/taha/Repos/sana-fork/web/package.json");
const { create, globals } = require("webgpu");
const ort = await import(
  "/Users/taha/Repos/sana-fork/web/node_modules/onnxruntime-web/dist/ort.webgpu.bundle.min.mjs"
);

Object.assign(globalThis, globals);
Object.defineProperty(globalThis, "navigator", {
  value: { gpu: create([]) },
  configurable: true,
});

const psPath = process.argv[2];
if (!psPath) {
  throw new Error("Usage: node bench_webgpu.mjs <decoder_ps.onnx>");
}

const taesdPath = "/Users/taha/Repos/sana-fork/web/dist/decoder.onnx";
const stepPath = "/Users/taha/Repos/sana-fork/web/dist/step.onnx";

const latent = new ort.Tensor("float32", new Float32Array(4 * 32 * 32), [1, 4, 32, 32]);
const history = new ort.Tensor("float32", new Float32Array(12 * 32 * 32), [1, 12, 32, 32]);
const action = new ort.Tensor("float32", new Float32Array([1, 0, 0, 0, 0]), [1, 5]);
const noise = new ort.Tensor("float32", new Float32Array(4 * 32 * 32), [1, 4, 32, 32]);

async function bench(label, path, feeds, outName) {
  const bytes = new Uint8Array(readFileSync(path));
  const sess = await ort.InferenceSession.create(bytes, {
    executionProviders: ["webgpu"],
  });
  for (let i = 0; i < 10; i++) {
    const out = await sess.run(feeds);
    await out[outName].getData();
    out[outName].dispose();
  }
  const times = [];
  for (let i = 0; i < 30; i++) {
    const t0 = performance.now();
    const out = await sess.run(feeds);
    await out[outName].getData();
    times.push(performance.now() - t0);
    out[outName].dispose();
  }
  times.sort((a, b) => a - b);
  await sess.release();
  return {
    label,
    median_ms: Number(times[15].toFixed(2)),
    p10_ms: Number(times[3].toFixed(2)),
    p90_ms: Number(times[27].toFixed(2)),
  };
}

const stepRes = await bench("step.onnx", stepPath, { history, action, noise }, "latent");
const taesdRes = await bench("ft_taesd", taesdPath, { latent }, "rgb");
const psRes = await bench("tiny_ps", psPath, { latent }, "rgb");

const totalTaesd = Number((stepRes.median_ms + taesdRes.median_ms).toFixed(2));
const totalPs = Number((stepRes.median_ms + psRes.median_ms).toFixed(2));

console.log(
  JSON.stringify(
    {
      step: stepRes,
      ft_taesd: taesdRes,
      tiny_ps: psRes,
      decoder_speedup_x: Number((taesdRes.median_ms / psRes.median_ms).toFixed(2)),
      e2e_taesd_ms: totalTaesd,
      e2e_taesd_fps: Number((1000 / totalTaesd).toFixed(1)),
      e2e_tiny_ps_ms: totalPs,
      e2e_tiny_ps_fps: Number((1000 / totalPs).toFixed(1)),
    },
    null,
    2,
  ),
);
