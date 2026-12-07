// Pure pose helpers (no model code), so they can be unit-tested.
export interface Keypoint { x: number; y: number; c: number }
export interface Person {
  box: [number, number, number, number]; // x1, y1, x2, y2 in source pixels
  score: number;
  kp: Keypoint[]; // 17 COCO keypoints
}

// COCO keypoint ids
export const KP = { nose: 0, lShoulder: 5, rShoulder: 6, lElbow: 7, rElbow: 8, lWrist: 9, rWrist: 10, lHip: 11, rHip: 12 };

/** A hand counts as raised when a wrist is clearly above its shoulder (and near/above the head). */
export function handRaised(p: Person): boolean {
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

export const SKELETON: [number, number][] = [
  [5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [0, 5], [0, 6],
];
