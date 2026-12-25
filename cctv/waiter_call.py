#!/usr/bin/env python3
"""
Waiter Call Vision (CCTV edition)
---------------------------------
Watches a restaurant camera, finds people with a YOLOv8 pose model, tells guests from staff,
and alerts staff when a guest raises a hand or a table has gone too long without a staff visit.
A waiter standing at the table marks it served automatically (or press the table's number key).

  python waiter_call.py --source 0                         # laptop webcam
  python waiter_call.py --source rtsp://user:pass@ip/stream --zones zones.json --show
  python waiter_call.py --source dining.mp4 --tables 4 --save out.mp4 --headless

Alerts go to: the on-screen kitchen board (--show, good for a TV in the kitchen), the console,
output/events.jsonl, and optionally a webhook (--webhook URL, e.g. n8n) and Telegram with a
snapshot (--telegram). A per-table summary (visits, calls, longest wait) is saved at the end.

Runs fully on the local machine; no video leaves the restaurant.
"""
from __future__ import annotations

import argparse
import json
import time

import cv2
import numpy as np

from alerts import Notifier, message
from dispatch import ConsoleTransport, Dispatcher, TelegramTransport, Waiter
from service import Observation, People, Role, Rules, Service, StaffRules, Zone

# COCO keypoint ids
NOSE, L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP = 0, 5, 6, 9, 10, 11, 12
KP_CONF = 0.35


def load_config(path: str | None, n: int, w: int, h: int, args) -> tuple:
    """Zones file (JSON): tables as rectangles {x,y,w,h} or polygons {points:[[x,y],..]} in frame
    fractions, optional staff_areas, and optional "staff" / "rules" overrides."""
    data = {}
    if path:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    rules = Rules(**{**data.get("rules", {}), "unattended_minutes": args.threshold / 60,
                     "revisit_minutes": getattr(args, "revisit_minutes", 15)})
    staff = StaffRules(**data.get("staff", {}))

    def zones(items, margin):
        out = {}
        for t in items:
            pts = t.get("points") or Zone.rect(t["x"], t["y"], t["w"], t["h"])
            out[t["id"]] = Zone(t["id"], str(t.get("name", t["id"])), pts, w, h, margin)
        return out

    rows = 1 if n <= 3 else 2
    cols = -(-n // rows)
    tables = data.get("tables") or [{"id": i + 1, "x": (i % cols) / cols, "y": (i // cols) / rows,
                                     "w": 1 / cols, "h": 1 / rows} for i in range(n)]
    return zones(tables, rules.service_margin), zones(data.get("staff_areas", []), 0), rules, staff, data, tables


def make_dispatcher(data: dict, tables: list, args) -> Dispatcher | None:
    """Waiters and sections from the zones file. --demo-waiters: dummy waiters on local phone pages.
    Otherwise Telegram if TELEGRAM_BOT_TOKEN is set, else console."""
    import os
    sections = {str(t["id"]): str(t.get("section", "")) for t in tables}
    manager = str(data["manager_chat_id"]) if data.get("manager_chat_id") else None
    waiter_cfg = data.get("waiters")
    if args.demo_waiters:
        from demo_phones import DUMMY_WAITERS, MANAGER, DemoPhones
        waiter_cfg = DUMMY_WAITERS
        if not any(sections.values()):   # no sections in the zones file: alternate A / B
            sections = {k: "AB"[i % 2] for i, k in enumerate(sections)}
        tx = DemoPhones({w["chat_id"]: w["name"] for w in waiter_cfg}, args.phones_port, args.auto_accept)
        manager = MANAGER
    elif not waiter_cfg:
        return None
    else:
        token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
        tx = TelegramTransport(token) if token else ConsoleTransport()
    waiters = [Waiter(w["name"], str(w["chat_id"]), [str(x) for x in w.get("sections", [])], w.get("on_shift", True))
               for w in waiter_cfg]
    return Dispatcher(waiters, sections, tx, manager, float(data.get("rules", {}).get("escalate_seconds", 60)))


TASK_START = {"call", "unattended"}
TASK_REPEAT = {"call_reminder", "reminder"}
TASK_END = {"resolved", "served", "empty"}


def route(dispatcher: Dispatcher | None, events, notify: Notifier, t: float) -> None:
    if dispatcher is None:
        return
    photos = {(s["table"], s["kind"], s["t"]): s.get("snapshot") for s in notify.sent}
    for e in events:
        k = e.kind.value
        if k in TASK_START | TASK_REPEAT:
            dispatcher.alert(e.table_id, message(e, notify.branch), t, photos.get((e.table_id, k, round(e.t, 1))))
        elif k in TASK_END:
            dispatcher.resolved(e.table_id, t)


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


COLOURS = {"CALLING": (102, 51, 255), "WAITING": (11, 158, 245), "SEATED": (94, 197, 34), "FREE": (220, 220, 220)}
STAFF_COL = (235, 160, 40)


def observations(frame: np.ndarray, boxes: np.ndarray, kps: np.ndarray, ids, rules: Rules, staff: StaffRules) -> list[Observation]:
    out = []
    for i, b in enumerate(boxes):
        bw, bh = max(b[2] - b[0], 1.0), max(b[3] - b[1], 1.0)
        anchor = ((b[0] + b[2]) / 2, b[1] + bh * rules.anchor_y)
        out.append(Observation(int(ids[i]), anchor, float(bh), float(bh / bw), hand_raised(kps[i], b)))
    return out


def draw(frame: np.ndarray, svc: Service, people: dict, boxes, kps, ids, log: list[str], t: float) -> np.ndarray:
    h, w = frame.shape[:2]
    unatt, revisit = svc.r.unattended_minutes * 60, svc.r.revisit_minutes * 60
    for tb in svc.tables.values():
        st = tb.status(t, unatt, revisit)
        col = COLOURS[st]
        pts = tb.zone.poly.astype(np.int32)
        if st == "CALLING" and int(t * 2.5) % 2 == 0:
            overlay = frame.copy()
            cv2.fillPoly(overlay, [pts], col)
            frame = cv2.addWeighted(overlay, 0.18, frame, 0.82, 0)
        cv2.polylines(frame, [pts], True, col, 3 if st == "CALLING" else 2)
        wait = tb.wait(t)
        label = f"T{tb.zone.name} {st}" + (f" {int(wait // 60)}:{int(wait % 60):02d}" if st in ("SEATED", "WAITING") else "")
        x0, y0 = int(pts[:, 0].min()), int(pts[:, 1].min())
        cv2.rectangle(frame, (x0, y0), (x0 + 11 * len(label) + 10, y0 + 26), col, -1)
        cv2.putText(frame, label, (x0 + 5, y0 + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (17, 21, 24), 2)
    for b, kp, tid in zip(boxes, kps, ids):
        p = people.get(int(tid))
        is_staff = p is not None and p.role is Role.STAFF
        up = p is not None and p.hand_up and not is_staff
        col = STAFF_COL if is_staff else (102, 51, 255) if up else (193, 229, 157)
        cv2.rectangle(frame, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2)
        tag = "STAFF" if is_staff else ("GUEST" if p is not None and p.role is Role.CUSTOMER else "")
        pr = hand_prob(kp, b)
        if pr is not None and pr > 0.3 and not is_staff:
            tag += f" hand {pr:.0%}"
        if tag:
            cv2.putText(frame, tag.strip(), (int(b[0]) + 4, int(b[1]) + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        for x, y, c in kp:
            if c > KP_CONF:
                cv2.circle(frame, (int(x), int(y)), 3, col, -1)
    panel = np.full((h, 300, 3), (237, 243, 245), np.uint8)
    cv2.putText(panel, "KITCHEN BOARD", (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (17, 21, 24), 2)
    y = 60
    order = {"CALLING": 0, "WAITING": 1, "SEATED": 2, "FREE": 3}
    for tb in sorted(svc.tables.values(), key=lambda tb: order[tb.status(t, unatt, revisit)]):
        st, wait = tb.status(t, unatt, revisit), tb.wait(t)
        cv2.rectangle(panel, (10, y), (290, y + 46), COLOURS[st], -1)
        cv2.rectangle(panel, (10, y), (290, y + 46), (17, 21, 24), 2)
        cv2.putText(panel, f"TABLE {tb.zone.name}  {st}", (20, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (17, 21, 24), 2)
        if st != "FREE":
            note = "order taken" if tb.order_taken else "ORDER NOT TAKEN"
            cv2.putText(panel, f"{tb.guests} guest(s) {int(wait // 60)}:{int(wait % 60):02d}  {note}", (20, y + 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (17, 21, 24), 1)
        y += 56
    for line in log[:6]:
        line = line.encode("ascii", "ignore").decode().replace("  ", " ")  # OpenCV fonts cannot draw emoji
        cv2.putText(panel, line[:42], (14, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (60, 60, 60), 1)
        y += 16
    cv2.putText(panel, "keys 1-9: served | q: quit", (14, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60), 1)
    return np.hstack([frame, panel])


def main() -> None:
    ap = argparse.ArgumentParser(description="Alert staff when restaurant guests raise a hand or wait too long.")
    ap.add_argument("--source", default="0", help="camera index, video file or RTSP/HTTP stream URL")
    ap.add_argument("--zones", help="JSON file with table zones, staff areas and rules (see zones.example.json)")
    ap.add_argument("--tables", type=int, default=3, help="number of tables when --zones is not given (auto grid)")
    ap.add_argument("--wait-minutes", type=float, default=5, help="alert when seated customers wait this long with no waiter visit")
    ap.add_argument("--threshold", type=float, help="same as --wait-minutes, in seconds (older option)")
    ap.add_argument("--revisit-minutes", type=float, default=15, help="after the order is taken: alert if no waiter checks back for this long")
    ap.add_argument("--model", default="yolov8n-pose.pt", help="Ultralytics pose model (n is fastest; s/m are more accurate)")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=1280, help="pose model input size; 1280 finds far-away guests, 640 is faster")
    ap.add_argument("--process-fps", type=float, default=5.0, help="analyse this many frames per second (sitting and serving take seconds)")
    ap.add_argument("--rule", action="store_true", help="use the old hand-written rule instead of the learned model")
    ap.add_argument("--webhook", help="POST alerts as JSON to this URL (e.g. an n8n webhook)")
    ap.add_argument("--telegram", action="store_true", help="send alerts with a snapshot to Telegram (TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID)")
    ap.add_argument("--demo-waiters", action="store_true", help="3 dummy waiters with phone screens at http://localhost:8765 (no Telegram)")
    ap.add_argument("--auto-accept", type=float, help="with --demo-waiters: dummy waiters tap 'I'm going' after about N seconds")
    ap.add_argument("--phones-port", type=int, default=8765)
    ap.add_argument("--branch", default="", help="restaurant/branch name shown in alerts")
    ap.add_argument("--out", default="output", help="folder for events.jsonl, summary.json and alert snapshots")
    ap.add_argument("--show", action="store_true", help="show the camera + kitchen board window")
    ap.add_argument("--headless", action="store_true", help="no window (servers)")
    ap.add_argument("--save", help="write the annotated video to this file")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (testing)")
    args = ap.parse_args()
    if args.threshold is None:
        args.threshold = args.wait_minutes * 60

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
    is_file = isinstance(src, str) and not src.startswith(("rtsp", "http"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15
    step = max(1, round(fps / args.process_fps)) if is_file else 1
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tables, staff_areas, rules, staff, data, table_cfg = load_config(args.zones, args.tables, w, h, args)
    dispatcher = make_dispatcher(data, table_cfg, args)
    if dispatcher:
        print(f"Dispatching alerts to {len(dispatcher.waiters)} waiters by section.", flush=True)
    people_state = People(rules, staff, tables, staff_areas)
    svc = Service(tables, rules)
    notify = Notifier(args.webhook, args.telegram and dispatcher is None, args.branch, args.out)
    writer, frames, t0, t = None, 0, time.time(), 0.0
    people, boxes, kps, ids = {}, np.zeros((0, 4)), np.zeros((0, 17, 3)), np.zeros(0)
    print(f"Watching {args.source}: {len(tables)} tables, {len(staff_areas)} staff areas, unattended alert after {args.threshold:.0f}s.", flush=True)

    while True:
        ok, frame = cap.read()
        if not ok:
            if is_file:
                break
            time.sleep(0.5)  # stream hiccup: retry
            continue
        frames += 1
        t = frames / fps if is_file else time.time() - t0   # video time for files, wall time for live
        if frames % step == 0 or not is_file:
            res = model.track(frame, conf=args.conf, imgsz=args.imgsz, persist=True, tracker="bytetrack.yaml", verbose=False)[0]
            boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
            kps = res.keypoints.data.cpu().numpy() if res.keypoints is not None else np.zeros((0, 17, 3))
            tid = res.boxes.id if res.boxes is not None else None
            ids = tid.cpu().numpy().astype(int) if tid is not None else -(np.arange(len(boxes)) + 1 + frames * 100)
            people = people_state.update(observations(frame, boxes, kps, ids, rules, staff), t)
            events = svc.update(people, t)
            if events:
                notify.handle(events, frame)
                route(dispatcher, events, notify, t)
        if dispatcher:
            dispatcher.tick(t)
        out = draw(frame, svc, people, boxes, kps, ids, (dispatcher.status() if dispatcher else []) + notify.log, t)
        if args.save:
            if writer is None:
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out.shape[1], out.shape[0]))
            writer.write(out)
        if args.show and not args.headless:
            cv2.imshow("Waiter Call Vision", out)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if ord("1") <= key <= ord("9"):
                ev = svc.serve(key - ord("0"), t)
                notify.handle(ev)
                route(dispatcher, ev, notify, t)
        if args.max_frames and frames >= args.max_frames:
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"Done. {frames} frames. Summary: {notify.write_summary(svc.summary(t))}", flush=True)
    notify.close()


if __name__ == "__main__":
    main()
