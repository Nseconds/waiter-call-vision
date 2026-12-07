// Learned hand-raise classifier (gradient-boosted trees), trained on 6,881 labeled people
// from real classroom CCTV images. Same features and trees as the Python CCTV app.
import type { Person } from './pose';

interface GbmModel {
  baseline: number;
  threshold: number;
  trees: [number, number, number, number, number, number, number][][]; // feature, threshold, left, right, isLeaf, value, missingLeft
}

let model: GbmModel | null = null;

export async function loadHandModel(url = '/models/hand_raise_gbm.json'): Promise<boolean> {
  try {
    const r = await fetch(url);
    if (!r.ok) return false;
    model = await r.json();
    return true;
  } catch {
    return false;
  }
}

export const handModelReady = () => model !== null;

const UPPER = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];

/** Position-free pose features: keypoints relative to the shoulders, scaled by shoulder width. Mirrors cctv/hand_model.py. */
export function handFeatures(p: Person): number[] {
  const k = p.kp;
  const boxH = Math.max(p.box[3] - p.box[1], 1);
  const ls = k[5], rs = k[6];
  let cx: number, cy: number, scale: number;
  if (ls.c > 0.3 && rs.c > 0.3) {
    cx = (ls.x + rs.x) / 2; cy = (ls.y + rs.y) / 2;
    scale = Math.max(Math.hypot(ls.x - rs.x, ls.y - rs.y), 0.15 * boxH);
  } else {
    const g = ls.c >= rs.c ? ls : rs;
    cx = g.x; cy = g.y; scale = 0.25 * boxH;
  }
  const f: number[] = [];
  for (const i of UPPER) f.push((k[i].x - cx) / scale, (cy - k[i].y) / scale, k[i].c);
  const up: number[] = [], overNose: number[] = [], elbowUp: number[] = [], vert: number[] = [];
  for (const [wr, el, sh] of [[9, 7, 5], [10, 8, 6]]) {
    up.push(Math.min(k[wr].c, k[sh].c) > 0.2 ? (k[sh].y - k[wr].y) / scale : -3);
    overNose.push(Math.min(k[wr].c, k[0].c) > 0.2 ? (k[0].y - k[wr].y) / scale : -3);
    elbowUp.push(Math.min(k[el].c, k[sh].c) > 0.2 ? (k[sh].y - k[el].y) / scale : -3);
    const dx = k[el].x - k[wr].x, dy = k[el].y - k[wr].y;
    vert.push(Math.min(k[el].c, k[wr].c) > 0.2 ? dy / (Math.hypot(dx, dy) + 1e-6) : -1);
  }
  const top = Math.min(k[9].c > 0.2 ? k[9].y : p.box[3], k[10].c > 0.2 ? k[10].y : p.box[3]);
  f.push(Math.max(...up), Math.min(...up), Math.max(...overNose), Math.max(...elbowUp), Math.max(...vert), (p.box[3] - top) / boxH, Math.max(k[9].c, k[10].c));
  return f;
}

/** Probability (0-1) that this person is raising a hand, or null if the model is not loaded. */
export function handRaiseProb(p: Person): number | null {
  if (!model) return null;
  const f = handFeatures(p);
  let s = model.baseline;
  for (const t of model.trees) {
    let i = 0;
    while (!t[i][4]) i = f[t[i][0]] <= t[i][1] ? t[i][2] : t[i][3];
    s += t[i][5];
  }
  return 1 / (1 + Math.exp(-s));
}

export const handModelThreshold = () => model?.threshold ?? 0.6;
