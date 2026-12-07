"""Run a YOLO pose model over the labeled CCTV images and cache every detected person
(box + 17 keypoints) matched to the human labels. Output: persons_<model>_<imgsz>.json"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

MODEL, IMGSZ = sys.argv[1], int(sys.argv[2])
SPLITS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["val", "train"]
D = Path("data")


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


model = YOLO(MODEL)
out = []
t0 = time.time()
for split in SPLITS:
    ann = json.load(open(D / f"annotations/instances_{split}2017.json"))
    names = {c["id"]: c["name"] for c in ann["categories"]}
    by_img = {}
    for a in ann["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    for k, img in enumerate(ann["images"]):
        gts = [(lambda b: [b[0], b[1], b[0] + b[2], b[1] + b[3]])(a["bbox"]) for a in by_img.get(img["id"], [])]
        glab = [names[a["category_id"]] for a in by_img.get(img["id"], [])]
        r = model(str(D / f"{split}2017" / img["file_name"]), imgsz=IMGSZ, conf=0.25, verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
        confs = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros(0)
        kps = r.keypoints.data.cpu().numpy() if r.keypoints is not None else np.zeros((0, 17, 3))
        # greedy IoU matching: each label to at most one detected person
        pairs = sorted(((iou(b, g), i, j) for i, b in enumerate(boxes) for j, g in enumerate(gts)), reverse=True)
        used_p, used_g, match = set(), set(), {}
        for v, i, j in pairs:
            if v < 0.3:
                break
            if i in used_p or j in used_g:
                continue
            used_p.add(i); used_g.add(j); match[i] = j
        persons = []
        for i, b in enumerate(boxes):
            j = match.get(i)
            persons.append({"box": [round(float(x), 1) for x in b], "conf": round(float(confs[i]), 3),
                            "kps": np.round(kps[i], 2).tolist(), "label": glab[j] if j is not None else None})
        out.append({"split": split, "file": img["file_name"], "w": img["width"], "h": img["height"],
                    "gt": [{"box": g, "label": l} for g, l in zip(gts, glab)], "persons": persons})
        if k % 20 == 0:
            print(f"{split} {k}/{len(ann['images'])} {time.time() - t0:.0f}s", flush=True)
name = f"persons_{Path(MODEL).stem}_{IMGSZ}.json"
json.dump(out, open(name, "w"))
print("saved", name, f"{time.time() - t0:.0f}s")
