"""Train the final hand-raise classifier on all 400 labeled images and export it as plain JSON
(trees + threshold) so the Python CCTV app and the browser demo run the exact same model."""
import json
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from train import load, FEATURE_NAMES

X, y, groups, split, rule_pred, total = load("persons_yolov8n-pose_1280.json")
m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                   class_weight="balanced", random_state=0).fit(X, y)
trees = []
for (pred,) in m._predictors:
    n = pred.nodes
    trees.append([[int(r["feature_idx"]), float(r["num_threshold"]), int(r["left"]), int(r["right"]), int(r["is_leaf"]),
                   float(r["value"]), int(r["missing_go_to_left"])] for r in n])
base = float(np.ravel(m._baseline_prediction)[0])
out = {"name": "hand-raise-gbm", "version": 1, "pose_model": "yolov8n-pose", "features": FEATURE_NAMES, "baseline": base,
       "threshold": 0.6, "node_format": ["feature", "threshold", "left", "right", "is_leaf", "value", "missing_left"], "trees": trees,
       "trained_on": "CCNUZFW Student-behavior-detection-system classroom CCTV images (400 images, 6,881 labeled people)",
       "metrics": json.load(open("report_yolov8n-pose_1280.json"))}
json.dump(out, open("hand_raise_gbm.json", "w"), separators=(",", ":"))

# self-check: our tiny predictor must match sklearn exactly
def predict(f):
    s = base
    for t in trees:
        i = 0
        while not t[i][4]:
            i = t[i][2] if f[t[i][0]] <= t[i][1] else t[i][3]
        s += t[i][5]
    return 1 / (1 + np.exp(-s))
mine = np.array([predict(f) for f in X[:500]]); ref = m.predict_proba(X[:500])[:, 1]
print("trees", len(trees), "max diff vs sklearn", float(np.abs(mine - ref).max()), "size KB", round(len(json.dumps(out, separators=(',', ':'))) / 1024))
np.save("check_X.npy", X[:50]); np.save("check_p.npy", ref[:50])
