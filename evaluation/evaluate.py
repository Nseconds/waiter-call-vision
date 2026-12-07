"""Score hand-raise detectors on the labeled CCTV images.

Protocol (images are only partly labeled, so unlabeled people are ignored):
  - positives  = detected people matched (IoU>=0.3) to a 'raise_hand' label
  - negatives  = detected people matched to any other label (read, write, lookup, ...)
  - coverage   = share of 'raise_hand' labels the pose model detects at all
"""
import json
import sys

import numpy as np

KP_CONF = 0.35
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 0, 5, 6, 7, 8, 9, 10


def rule(kp, box):
    """The rule currently used in the app (wrist clearly above its shoulder and near/above the head)."""
    kp = np.asarray(kp); box_h = box[3] - box[1]
    for wr, sh in ((L_WR, L_SH), (R_WR, R_SH)):
        if kp[wr, 2] < KP_CONF or kp[sh, 2] < KP_CONF:
            continue
        if kp[sh, 1] - kp[wr, 1] > 0.12 * box_h and (kp[NOSE, 2] < KP_CONF or kp[wr, 1] < kp[NOSE, 1] + 0.05 * box_h):
            return True
    return False


def dataset(path):
    rows = []
    data = json.load(open(path))
    for im in data:
        for p in im["persons"]:
            if p["label"] is None:
                continue
            rows.append({"split": im["split"], "file": im["file"], "kps": p["kps"], "box": p["box"], "y": int(p["label"] == "raise_hand")})
    total_pos = sum(g["label"] == "raise_hand" for im in data for g in im["gt"])
    return rows, total_pos


def prf(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    tp = int(((y == 1) & (yhat == 1)).sum()); fp = int(((y == 0) & (yhat == 1)).sum()); fn = int(((y == 1) & (yhat == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0, "tp": tp, "fp": fp, "fn": fn}


if __name__ == "__main__":
    for path in sys.argv[1:]:
        rows, total_pos = dataset(path)
        for split in ("val", "train", None):
            rs = [r for r in rows if split is None or r["split"] == split]
            if not rs:
                continue
            pos_detected = sum(r["y"] for r in rs)
            tp_all = sum(r["y"] for r in rows)
            m = prf([r["y"] for r in rs], [rule(r["kps"], r["box"]) for r in rs])
            print(f"{path} [{split or 'all'}] people={len(rs)} raise_hand={pos_detected} rule: {m}")
        print(f"  coverage: pose model found {tp_all}/{total_pos} labeled raise_hand people ({tp_all / total_pos:.0%})")
