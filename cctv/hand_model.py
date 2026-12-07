"""Learned hand-raise classifier (gradient-boosted trees) - same model and features as web/src/waiter/handModel.ts.

Trained on 6,881 labeled people from real classroom CCTV images (see ../evaluation/).
No scikit-learn needed at run time: the trees are plain JSON.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

UPPER = range(11)  # nose, eyes, ears, shoulders, elbows, wrists


def features(kp, box) -> list[float]:
    """kp: 17 x (x, y, conf); box: x1, y1, x2, y2. Keypoints relative to the shoulders, scaled by shoulder width."""
    k = [list(map(float, p)) for p in kp]
    box_h = max(float(box[3]) - float(box[1]), 1.0)
    ls, rs = k[5], k[6]
    if ls[2] > 0.3 and rs[2] > 0.3:
        cx, cy = (ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2
        scale = max(math.hypot(ls[0] - rs[0], ls[1] - rs[1]), 0.15 * box_h)
    else:
        g = ls if ls[2] >= rs[2] else rs
        cx, cy, scale = g[0], g[1], 0.25 * box_h
    f: list[float] = []
    for i in UPPER:
        x, y, c = k[i]
        f += [(x - cx) / scale, (cy - y) / scale, c]
    up, over_nose, elbow_up, vert = [], [], [], []
    for wr, el, sh in ((9, 7, 5), (10, 8, 6)):
        up.append((k[sh][1] - k[wr][1]) / scale if min(k[wr][2], k[sh][2]) > 0.2 else -3.0)
        over_nose.append((k[0][1] - k[wr][1]) / scale if min(k[wr][2], k[0][2]) > 0.2 else -3.0)
        elbow_up.append((k[sh][1] - k[el][1]) / scale if min(k[el][2], k[sh][2]) > 0.2 else -3.0)
        dx, dy = k[el][0] - k[wr][0], k[el][1] - k[wr][1]
        vert.append(dy / (math.hypot(dx, dy) + 1e-6) if min(k[el][2], k[wr][2]) > 0.2 else -1.0)
    top = min(k[9][1] if k[9][2] > 0.2 else float(box[3]), k[10][1] if k[10][2] > 0.2 else float(box[3]))
    f += [max(up), min(up), max(over_nose), max(elbow_up), max(vert), (float(box[3]) - top) / box_h, max(k[9][2], k[10][2])]
    return f


class HandRaiseModel:
    def __init__(self, path: str | Path = Path(__file__).with_name("hand_raise_gbm.json")):
        m = json.loads(Path(path).read_text())
        self.baseline, self.trees, self.threshold = m["baseline"], m["trees"], m["threshold"]

    def prob(self, kp, box) -> float:
        f = features(kp, box)
        s = self.baseline
        for t in self.trees:
            i = 0
            while not t[i][4]:
                i = t[i][2] if f[t[i][0]] <= t[i][1] else t[i][3]
            s += t[i][5]
        return 1 / (1 + math.exp(-s))

    def raised(self, kp, box) -> bool:
        return self.prob(kp, box) >= self.threshold
