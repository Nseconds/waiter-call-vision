// Pure pose helpers (no ONNX code), so they can be unit-tested.
import { handModelThreshold, handRaiseProb } from './handModel';
export interface Keypoint { x: number; y: number; c: number }
export interface Person {
  box: [number, number, number, number]; // x1, y1, x2, y2 in source pixels
  score: number;
  kp: Keypoint[]; // 17 COCO keypoints
}

// COCO keypoint ids
export const KP = { nose: 0, lShoulder: 5, rShoulder: 6, lElbow: 7, rElbow: 8, lWrist: 9, rWrist: 10, lHip: 11, rHip: 12 };

/** Old hand-written rule: a wrist clearly above its shoulder and near/above the head.
 *  Measured on real CCTV images it caught only 9% of raised hands, so it is now only a fallback. */
export function handRaisedRule(p: Person): boolean {
  const boxH = p.box[3] - p.box[1];
  const check = (w: number, s: number) => {
    const wr = p.kp[w], sh = p.kp[s], nose = p.kp[KP.nose];
    if (wr.c < 0.35 || sh.c < 0.35) return false;
    const aboveShoulder = sh.y - wr.y > 0.12 * boxH;
    const nearHead = nose.c < 0.35 || wr.y < nose.y + 0.05 * boxH;
    return aboveShoulder && nearHead;
  };
  return check(KP.lWrist, KP.lShoulder) || check(KP.rWrist, KP.rShoulder);
}

/** Learned classifier when its model file is loaded (F1 0.66 on real CCTV images), else the old rule. */
export function handRaised(p: Person): boolean {
  const prob = handRaiseProb(p);
  return prob === null ? handRaisedRule(p) : prob >= handModelThreshold();
}

export const SKELETON: [number, number][] = [
  [5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [0, 5], [0, 6],
];
