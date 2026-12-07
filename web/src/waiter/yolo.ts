// YOLOv8n-pose running fully in the browser with ONNX Runtime Web (WASM).
// Nothing is uploaded: frames are processed on the visitor's device.
import * as ort from 'onnxruntime-web/wasm';
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';

ort.env.wasm.wasmPaths = { wasm: wasmUrl };
ort.env.wasm.numThreads = 1; // threads need cross-origin isolation, which a static site does not have

export const INPUT = 640;

import type { Person, Keypoint } from './pose';
import { loadHandModel } from './handModel';
export type { Person, Keypoint } from './pose';

let session: ort.InferenceSession | null = null;
const canvas = document.createElement('canvas');
canvas.width = INPUT;
canvas.height = INPUT;
const ctx = canvas.getContext('2d', { willReadFrequently: true })!;

export async function loadModel(url = '/models/yolov8n-pose.onnx') {
  if (!session) {
    const [s] = await Promise.all([
      ort.InferenceSession.create(url, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' }),
      loadHandModel(), // learned hand-raise classifier; falls back to the rule if it can't load
    ]);
    session = s;
  }
  return session;
}

/** Letterbox the frame into 640x640 and return a CHW float tensor + the scale/pad used. */
function preprocess(src: CanvasImageSource, w: number, h: number) {
  const scale = Math.min(INPUT / w, INPUT / h);
  const nw = Math.round(w * scale);
  const nh = Math.round(h * scale);
  const px = (INPUT - nw) / 2;
  const py = (INPUT - nh) / 2;
  ctx.fillStyle = 'rgb(114,114,114)';
  ctx.fillRect(0, 0, INPUT, INPUT);
  ctx.drawImage(src, px, py, nw, nh);
  const { data } = ctx.getImageData(0, 0, INPUT, INPUT);
  const area = INPUT * INPUT;
  const f = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    f[i] = data[i * 4] / 255;
    f[i + area] = data[i * 4 + 1] / 255;
    f[i + 2 * area] = data[i * 4 + 2] / 255;
  }
  return { tensor: new ort.Tensor('float32', f, [1, 3, INPUT, INPUT]), scale, px, py };
}

const iou = (a: Person['box'], b: Person['box']) => {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return ua > 0 ? inter / ua : 0;
};

export async function detect(src: CanvasImageSource, w: number, h: number, conf = 0.35): Promise<Person[]> {
  const s = await loadModel();
  const { tensor, scale, px, py } = preprocess(src, w, h);
  const out = await s.run({ [s.inputNames[0]]: tensor });
  const o = out[s.outputNames[0]];
  const d = o.data as Float32Array;
  const n = o.dims[2]; // 8400 candidates, 56 values each (4 box, 1 score, 17*3 keypoints)
  const people: Person[] = [];
  for (let i = 0; i < n; i++) {
    const score = d[4 * n + i];
    if (score < conf) continue;
    const cx = d[i], cy = d[n + i], bw = d[2 * n + i], bh = d[3 * n + i];
    const un = (x: number, pad: number) => (x - pad) / scale;
    const kp: Keypoint[] = [];
    for (let k = 0; k < 17; k++) {
      kp.push({ x: un(d[(5 + k * 3) * n + i], px), y: un(d[(6 + k * 3) * n + i], py), c: d[(7 + k * 3) * n + i] });
    }
    people.push({ box: [un(cx - bw / 2, px), un(cy - bh / 2, py), un(cx + bw / 2, px), un(cy + bh / 2, py)], score, kp });
  }
  // non-maximum suppression
  people.sort((a, b) => b.score - a.score);
  const kept: Person[] = [];
  for (const p of people) if (kept.every((k) => iou(k.box, p.box) < 0.45)) kept.push(p);
  return kept;
}

export { KP, handRaised, handRaisedRule, SKELETON } from './pose';
export { handRaiseProb, handModelReady } from './handModel';
