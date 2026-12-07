"""Learn 'is this person raising a hand?' from 17 pose keypoints, using the labeled CCTV images.

Features are position-free: keypoints are measured relative to the shoulders and scaled by
shoulder width, so the same model works for big or small people anywhere in the frame.
"""
import json
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate import dataset, prf, rule

UPPER = list(range(11))  # nose, eyes, ears, shoulders, elbows, wrists
FEATURE_NAMES = [f"{a}{k}" for k in UPPER for a in ("dx", "dy", "c")] + [
    "wrist_up_max", "wrist_up_min", "wrist_over_nose_max", "elbow_up_max", "forearm_vertical_max", "hand_height_box", "wrist_conf_max"]


def features(kp, box):
    k = np.asarray(kp, dtype=float)
    box_h = max(box[3] - box[1], 1.0)
    ls, rs = k[5], k[6]
    if ls[2] > 0.3 and rs[2] > 0.3:
        cx, cy = (ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2
        scale = max(np.hypot(ls[0] - rs[0], ls[1] - rs[1]), 0.15 * box_h)
    else:
        good = ls if ls[2] >= rs[2] else rs
        cx, cy, scale = good[0], good[1], 0.25 * box_h
    f = []
    for i in UPPER:
        x, y, c = k[i]
        f += [(x - cx) / scale, (cy - y) / scale, c]  # dy > 0 means above the shoulders
    up, over_nose, elbow_up, vert = [], [], [], []
    for wr, el, sh in ((9, 7, 5), (10, 8, 6)):
        w = (k[sh, 1] - k[wr, 1]) / scale if min(k[wr, 2], k[sh, 2]) > 0.2 else -3.0
        up.append(w)
        over_nose.append((k[0, 1] - k[wr, 1]) / scale if min(k[wr, 2], k[0, 2]) > 0.2 else -3.0)
        elbow_up.append((k[sh, 1] - k[el, 1]) / scale if min(k[el, 2], k[sh, 2]) > 0.2 else -3.0)
        d = k[el, :2] - k[wr, :2]
        vert.append(d[1] / (np.hypot(*d) + 1e-6) if min(k[el, 2], k[wr, 2]) > 0.2 else -1.0)  # 1 = forearm pointing straight up
    top = min(k[9, 1] if k[9, 2] > 0.2 else box[3], k[10, 1] if k[10, 2] > 0.2 else box[3])
    f += [max(up), min(up), max(over_nose), max(elbow_up), max(vert), (box[3] - top) / box_h, max(k[9, 2], k[10, 2])]
    return f


def load(path):
    rows, total_pos = dataset(path)
    X = np.array([features(r["kps"], r["box"]) for r in rows])
    y = np.array([r["y"] for r in rows])
    groups = np.array([r["file"] for r in rows])
    split = np.array([r["split"] for r in rows])
    rule_pred = np.array([rule(r["kps"], r["box"]) for r in rows]).astype(int)
    return X, y, groups, split, rule_pred, total_pos


def models():
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced")),
        "gboost": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, class_weight="balanced", random_state=0),
    }


def best_threshold(y, p):
    ts = np.linspace(0.05, 0.95, 91)
    f1 = [prf(y, (p >= t).astype(int))["f1"] for t in ts]
    return float(ts[int(np.argmax(f1))])


if __name__ == "__main__":
    path = sys.argv[1]
    X, y, groups, split, rule_pred, total_pos = load(path)
    print(f"{path}: {len(y)} labeled people, {y.sum()} raising a hand ({y.mean():.1%}); labels total {total_pos}")
    print("rule (current app):", prf(y, rule_pred))
    report = {"data": path, "people": int(len(y)), "positives": int(y.sum()), "rule": prf(y, rule_pred)}
    for name, m in models().items():
        # 5-fold cross-validation grouped by image (no image in both train and test)
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(X, y, groups):
            m.fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
        t = best_threshold(y, oof)
        cv = prf(y, (oof >= t).astype(int)) | {"roc_auc": round(roc_auc_score(y, oof), 3), "avg_precision": round(average_precision_score(y, oof), 3), "threshold": round(t, 2)}
        # official split: train on train images, test on the 40 val images, threshold chosen on train CV
        tr, te = split == "train", split == "val"
        oof_tr = np.zeros(tr.sum()); Xt, yt, gt = X[tr], y[tr], groups[tr]
        for a, b in GroupKFold(5).split(Xt, yt, gt):
            m.fit(Xt[a], yt[a]); oof_tr[b] = m.predict_proba(Xt[b])[:, 1]
        t_tr = best_threshold(yt, oof_tr)
        m.fit(Xt, yt); pv = m.predict_proba(X[te])[:, 1]
        val = prf(y[te], (pv >= t_tr).astype(int)) | {"roc_auc": round(roc_auc_score(y[te], pv), 3), "threshold": round(t_tr, 2)}
        print(f"{name:9} CV(all 400 images): {cv}")
        print(f"{name:9} val (40 held-out images): {val}")
        report[name] = {"cv": cv, "val": val}
    json.dump(report, open(path.replace("persons_", "report_"), "w"), indent=2)
