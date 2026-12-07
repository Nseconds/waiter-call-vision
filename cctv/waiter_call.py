#!/usr/bin/env python3
"""
Waiter Call Vision (CCTV edition)
---------------------------------
Watches a restaurant camera, finds guests with a YOLOv8 pose model, and alerts staff
when a guest at a table raises a hand or has waited longer than a set time.

  python waiter_call.py --source 0                         # laptop webcam
  python waiter_call.py --source rtsp://user:pass@ip/stream --zones zones.json --show
  python waiter_call.py --source dining.mp4 --tables 4 --save out.mp4 --headless

Alerts go to: the on-screen kitchen board (--show, good for a TV in the kitchen),
the console, and optionally a webhook (--webhook URL), e.g. an n8n/Zapier flow
that pings a smartwatch, a speaker, or a table light.

Runs fully on the local machine; no video leaves the restaurant.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

# COCO keypoint ids
NOSE, L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP = 0, 5, 6, 9, 10, 11, 12
KP_CONF = 0.35


@dataclass
class Zone:
    id: int
    x: float
    y: float
    w: float
    h: float

    def contains(self, cx: float, cy: float) -> bool:
        return self.x <= cx < self.x + self.w and self.y <= cy < self.y + self.h + 0.05


@dataclass
class Table:
    present: bool = False
    seen_since: float | None = None
    last_seen: float = 0.0
    seated_at: float | None = None
    served_at: float | None = None
    raised_since: float | None = None
    calling: bool = False
    call_at: float | None = None
    waiting_alerted: bool = False
    events: list[str] = field(default_factory=list)

    def reset(self) -> None:
        self.__init__()  # type: ignore[misc]


def grid_zones(n: int) -> list[Zone]:
    rows = 1 if n <= 3 else 2
    cols = -(-n // rows)
    return [Zone(i + 1, (i % cols) / cols, (i // cols) / rows, 1 / cols, 1 / rows) for i in range(n)]


def load_zones(path: str | None, n: int) -> list[Zone]:
    if not path:
        return grid_zones(n)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return [Zone(int(t["id"]), float(t["x"]), float(t["y"]), float(t["w"]), float(t["h"])) for t in data["tables"]]


def hand_raised_rule(kp: np.ndarray, box: np.ndarray) -> bool:
    """Old hand-written rule (wrist clearly above shoulder, near/above the head).
    On real CCTV images it caught only 9% of raised hands, so it is only a fallback (--rule)."""
    box_h = float(box[3] - box[1])
    for wr, sh in ((L_WR, L_SH), (R_WR, R_SH)):
        if kp[wr, 2] < KP_CONF or kp[sh, 2] < KP_CONF:
            continue
        above_shoulder = kp[sh, 1] - kp[wr, 1] > 0.12 * box_h
        near_head = kp[NOSE, 2] < KP_CONF or kp[wr, 1] < kp[NOSE, 1] + 0.05 * box_h
        if above_shoulder and near_head:
            return True
    return False


HAND_MODEL = None  # set in main(): learned classifier (hand_model.py), F1 0.66 vs 0.16 for the rule


def hand_prob(kp: np.ndarray, box: np.ndarray) -> float | None:
    return HAND_MODEL.prob(kp, box) if HAND_MODEL else None


def hand_raised(kp: np.ndarray, box: np.ndarray) -> bool:
    p = hand_prob(kp, box)
    return hand_raised_rule(kp, box) if p is None else p >= HAND_MODEL.threshold


class WaiterCall:
    def __init__(self, zones: list[Zone], threshold_s: float, webhook: str | None):
        self.zones = zones
        self.tables = {z.id: Table() for z in zones}
        self.threshold = threshold_s
        self.webhook = webhook
        self.log: list[str] = []

    def emit(self, table_id: int, kind: str, msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')}  Table {table_id}: {msg}"
        print(line, flush=True)
        self.log = [line, *self.log][:12]
        if self.webhook and kind in ("call", "waiting"):
            try:
                import requests

                requests.post(self.webhook, json={"table": table_id, "event": kind, "message": msg, "time": time.time()}, timeout=3)
            except Exception as e:  # never crash the camera loop because of a webhook
                print(f"webhook failed: {e}", flush=True)

    def update(self, boxes: np.ndarray, kps: np.ndarray, w: int, h: int, now: float) -> None:
        for z in self.zones:
            t = self.tables[z.id]
            idx = []
            for i, b in enumerate(boxes):
                cx = (b[0] + b[2]) / 2 / w
                hips = kps[i][[L_HIP, R_HIP]]
                hip_y = hips[:, 1].mean() if (hips[:, 2] > KP_CONF).all() else b[3]
                if z.contains(cx, min(b[3], hip_y) / h):
                    idx.append(i)
            if idx:
                t.last_seen = now
                t.seen_since = t.seen_since or now
                if not t.present and now - t.seen_since > 1.5:
                    t.present, t.seated_at = True, now
                    self.emit(z.id, "seated", "guests seated")
            else:
                t.seen_since = None
                if t.present and now - t.last_seen > 5:
                    t.reset()
                    self.emit(z.id, "free", "table free")
            if any(hand_raised(kps[i], boxes[i]) for i in idx):
                t.raised_since = t.raised_since or now
                if not t.calling and now - t.raised_since > 0.8:
                    t.calling, t.call_at = True, now
                    if not t.present:
                        t.present, t.seated_at = True, now
                    self.emit(z.id, "call", "CALLING a waiter (hand raised)")
            else:
                t.raised_since = None
            since = t.served_at or t.seated_at
            if t.present and not t.calling and since and now - since > self.threshold and not t.waiting_alerted:
                t.waiting_alerted = True
                self.emit(z.id, "waiting", f"waiting {int(now - since)}s without service")

    def serve(self, table_id: int, now: float) -> None:
        t = self.tables.get(table_id)
        if t:
            t.calling, t.call_at, t.raised_since, t.served_at, t.waiting_alerted = False, None, None, now, False
            self.emit(table_id, "served", "served")

    def state(self, table_id: int, now: float) -> tuple[str, float]:
        t = self.tables[table_id]
        since = t.served_at or t.seated_at
        wait = now - since if (t.present and since) else 0
        if t.calling:
            return "CALLING", wait
        if t.present and wait > self.threshold:
            return "WAITING", wait
        return ("SEATED", wait) if t.present else ("FREE", 0)


COLOURS = {"CALLING": (102, 51, 255), "WAITING": (11, 158, 245), "SEATED": (94, 197, 34), "FREE": (220, 220, 220)}


def draw(frame: np.ndarray, app: WaiterCall, boxes: np.ndarray, kps: np.ndarray, now: float) -> np.ndarray:
    h, w = frame.shape[:2]
    for z in app.zones:
        st, wait = app.state(z.id, now)
        col = COLOURS[st]
        p1, p2 = (int(z.x * w), int(z.y * h)), (int((z.x + z.w) * w) - 1, int((z.y + z.h) * h) - 1)
        if st == "CALLING" and int(now * 2.5) % 2 == 0:
            overlay = frame.copy()
            cv2.rectangle(overlay, p1, p2, col, -1)
            frame = cv2.addWeighted(overlay, 0.18, frame, 0.82, 0)
        cv2.rectangle(frame, p1, p2, col, 3 if st == "CALLING" else 2)
        label = f"T{z.id} {st}" + (f" {int(wait // 60)}:{int(wait % 60):02d}" if st in ("SEATED", "WAITING") else "")
        cv2.rectangle(frame, p1, (p1[0] + 11 * len(label) + 10, p1[1] + 26), col, -1)
        cv2.putText(frame, label, (p1[0] + 5, p1[1] + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (17, 21, 24), 2)
    for b, kp in zip(boxes, kps):
        up = hand_raised(kp, b)
        pr = hand_prob(kp, b)
        if pr is not None and pr > 0.3:
            cv2.putText(frame, f"hand {pr:.0%}", (int(b[0]) + 4, int(b[1]) + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (102, 51, 255) if up else (60, 60, 60), 2)
        col = (102, 51, 255) if up else (193, 229, 157)
        cv2.rectangle(frame, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2)
        for x, y, c in kp:
            if c > KP_CONF:
                cv2.circle(frame, (int(x), int(y)), 3, col, -1)
    # kitchen board panel on the right
    panel = np.full((h, 300, 3), (237, 243, 245), np.uint8)
    cv2.putText(panel, "KITCHEN BOARD", (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (17, 21, 24), 2)
    y = 60
    order = {"CALLING": 0, "WAITING": 1, "SEATED": 2, "FREE": 3}
    for z in sorted(app.zones, key=lambda z: order[app.state(z.id, now)[0]]):
        st, wait = app.state(z.id, now)
        cv2.rectangle(panel, (10, y), (290, y + 46), COLOURS[st], -1)
        cv2.rectangle(panel, (10, y), (290, y + 46), (17, 21, 24), 2)
        cv2.putText(panel, f"TABLE {z.id}  {st}", (20, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (17, 21, 24), 2)
        if st in ("SEATED", "WAITING"):
            cv2.putText(panel, f"waiting {int(wait // 60)}:{int(wait % 60):02d}", (20, y + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (17, 21, 24), 1)
        y += 56
    cv2.putText(panel, "keys 1-9: served | q: quit", (14, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60), 1)
    return np.hstack([frame, panel])


def main() -> None:
    ap = argparse.ArgumentParser(description="Alert staff when restaurant guests raise a hand or wait too long.")
    ap.add_argument("--source", default="0", help="camera index, video file or RTSP/HTTP stream URL")
    ap.add_argument("--zones", help="JSON file with table zones (see zones.example.json)")
    ap.add_argument("--tables", type=int, default=3, help="number of tables when --zones is not given (auto grid)")
    ap.add_argument("--threshold", type=float, default=300, help="seconds before a table counts as waiting too long")
    ap.add_argument("--model", default="yolov8n-pose.pt", help="Ultralytics pose model (n is fastest; s/m are more accurate)")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=1280, help="pose model input size; 1280 finds far-away guests (tested), 640 is faster")
    ap.add_argument("--rule", action="store_true", help="use the old hand-written rule instead of the learned model")
    ap.add_argument("--no-track", action="store_true", help="disable ByteTrack person tracking")
    ap.add_argument("--webhook", help="POST alerts as JSON to this URL")
    ap.add_argument("--show", action="store_true", help="show the camera + kitchen board window")
    ap.add_argument("--headless", action="store_true", help="no window (servers)")
    ap.add_argument("--save", help="write the annotated video to this file")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (testing)")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    global HAND_MODEL
    if not args.rule:
        from hand_model import HandRaiseModel
        HAND_MODEL = HandRaiseModel()
        print(f"Hand-raise model loaded (threshold {HAND_MODEL.threshold}).", flush=True)
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {args.source}")
    app = WaiterCall(load_zones(args.zones, args.tables), args.threshold, args.webhook)
    writer = None
    frames = 0
    print(f"Watching {args.source} with {len(app.zones)} tables. Alert after {args.threshold:.0f}s.", flush=True)

    while True:
        ok, frame = cap.read()
        if not ok:
            if isinstance(src, str) and not src.startswith(("rtsp", "http")):
                break  # end of file
            time.sleep(0.5)  # stream hiccup: retry
            continue
        now = time.time()
        if args.no_track:
            res = model(frame, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        else:  # ByteTrack keeps the same ID on each guest between frames (more stable calls)
            res = model.track(frame, conf=args.conf, imgsz=args.imgsz, persist=True, tracker="bytetrack.yaml", verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
        kps = res.keypoints.data.cpu().numpy() if res.keypoints is not None else np.zeros((0, 17, 3))
        h, w = frame.shape[:2]
        app.update(boxes, kps, w, h, now)
        out = draw(frame, app, boxes, kps, now)
        if args.save:
            if writer is None:
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS) or 15, (out.shape[1], out.shape[0]))
            writer.write(out)
        if args.show and not args.headless:
            cv2.imshow("Waiter Call Vision", out)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if ord("1") <= key <= ord("9"):
                app.serve(key - ord("0"), now)
        frames += 1
        if args.max_frames and frames >= args.max_frames:
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"Done. {frames} frames processed.", flush=True)


if __name__ == "__main__":
    main()
