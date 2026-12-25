# Waiter Call Vision

[![CI](https://github.com/Nseconds/waiter-call-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/Nseconds/waiter-call-vision/actions/workflows/ci.yml)

Uses a restaurant's existing CCTV to spot **customers waiting at a table with no waiter**. When guests have been seated for a set time (default 5 minutes) and no waiter has come, staff get an alert such as:

> ⚠️ Table 3: 4 customers waiting 6 min 10 s. Order not taken yet, no waiter has visited.

Guests who raise a hand are flagged straight away, and the alert clears by itself when a waiter reaches the table.

Two versions:

| Version | Where | Runs on |
|---|---|---|
| **Browser demo** | [mhdferos.vercel.app/waiter/](https://mhdferos.vercel.app/waiter/) | Your browser (camera, video or photo). Nothing is uploaded. |
| **CCTV app** | `cctv/waiter_call.py` | Any PC next to the restaurant's camera (webcam, video file or RTSP stream) |

## Service Copilot (AI assistant for the manager)
Ask in plain English about tonight's service or the restaurant's rules: a **LangGraph** agent routes the question, searches the rule book in **Pinecone** (RAG with relevance grading and query rewriting), calls **LangChain tools** that compute numbers from the CCTV events, and answers with citations, token usage and cost. **FastAPI** + **Docker**. See [copilot/README.md](copilot/README.md).

## How it works
Full explanation of every algorithm, the settings and the results: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

1. **YOLOv8n-pose** finds every person and 17 body keypoints; **ByteTrack** keeps each person's ID between frames (CCTV app).
2. A **learned hand-raise classifier** (gradient-boosted trees on 40 pose features) decides who is raising a hand. It was trained on real CCTV images (see *Accuracy* below) and runs in Python and in the browser from the same JSON file.
3. **Customers or staff?** (CCTV app) A person counts as a **customer** only after sitting: inside a table zone, nearly still, with a sitting body shape, for 20 s. A person counts as **staff** after spending time in a staff-only area (bar, kitchen door, POS) or stopping at 3 tables without sitting.
4. **Per-table timer** (main feature): from the moment customers sit, the table counts how long it has gone **without a waiter visit**.
   - After `--wait-minutes` (default 5) with no visit: **alert** with the table, the number of customers and the wait, saying whether their **order has not been taken yet** (no waiter at all since they sat) or they are waiting again after a visit. Then a reminder every 5 minutes.
   - A waiter standing at the table for 3 s counts as a **visit**: it marks the order as taken, clears the alert ("resolved") and restarts the timer. Pressing the table's number key does the same.
   - **Hand raised** by a customer (never by a waiter) for 0.8 s: the table shows *CALLING* at once, with a reminder every 60 s.
5. **Alerts** go to the kitchen board, the console, `output/events.jsonl`, an optional **webhook** (n8n), and optional **Telegram with a photo** of the table. `output/summary.json` lists per table: occupied time, staff visits, calls, longest wait.

## Run the CCTV app
```bash
cd cctv
pip install -r requirements.txt
python waiter_call.py --source 0 --show                                  # webcam
python waiter_call.py --source rtsp://user:pass@CAMERA_IP/stream --zones zones.json --show --branch "Kochi" --wait-minutes 5
python waiter_call.py --source dining.mp4 --tables 4 --headless --save out.mp4
python waiter_call.py --source 0 --show --webhook https://your-n8n/webhook/waiter --telegram
```
In the window: press **1–9** to mark a table served, **q** to quit. Options: `--imgsz 640` (faster, but misses far-away hands), `--process-fps 5`, `--rule` (old rule).

`zones.example.json` shows table rectangles or polygons, staff-only areas and every timing rule. For Telegram set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` (never in a committed file).

An n8n workflow that logs every alert to Google Sheets, escalates long waits to the manager and sends a nightly report is in [`n8n/`](n8n/README.md).

Webhook payload: `{"kind": "call" | "call_reminder" | "unattended" | "reminder" | "resolved", "table": 2, "name": "2", "wait_seconds": 374.2, "guests": 3, "order_taken": false, "message": "...", "time": 1733500000.0}`

## Which waiter gets the alert
Register the waiters once in `zones.json`: name, their Telegram chat id (each waiter sends `/start` to the restaurant's bot once) and the **sections** they cover. Every table gets a section.

- An alert goes to a **free** waiter of that table's section. If they are all busy, it goes to any free waiter. If nobody is free, it goes to the whole section and the manager. Among free waiters, the one with the fewest tables today gets it.
- The waiter taps **"🏃 I'm going"** on the message and becomes **busy**. A second waiter who taps is told someone is already going.
- If nobody taps within `escalate_seconds` (default 60), the alert moves to the next free waiter and the manager is told.
- When the camera sees staff reach the table (or the board key is pressed), the task closes, the waiter gets "✅ done, you're free" and can receive the next alert.

The camera cannot tell which waiter is which (no faces, no uniforms), so busy/free comes from the waiters' own taps, and "someone reached the table" from the camera. Without `TELEGRAM_BOT_TOKEN` the messages are printed to the console for testing.

**Try it with dummy waiters (no Telegram needed):**
```bash
python waiter_call.py --source dining.mp4 --show --demo-waiters                  # open http://localhost:8765
python waiter_call.py --source dining.mp4 --headless --demo-waiters --auto-accept 5   # waiters tap by themselves
```
Three dummy waiters (Arun: section A, Fathima: section B, Rahul: both) and a manager each get a phone screen on a local web page, with the same messages and "I'm going" button as Telegram. Tables without a section are split A/B automatically.

## Run the browser demo
```bash
cd web
npm install
npm run dev      # http://localhost:5173 (camera needs localhost or https)
```
The YOLOv8n-pose model (`web/public/models/yolov8n-pose.onnx`, 13.5 MB) runs in the browser with onnxruntime-web. Deploy `web/` to Vercel or any static host.

## Tested
- CCTV app on a real classroom CCTV frame (21 raised hands, 4 table zones): all 4 tables switched to CALLING, the standing teacher was not flagged, and tracking plus the annotated video worked.
- Python and browser versions of the classifier give the same answer (299 of 300 test people identical; 1 tiny rounding difference).
- Browser demo: builds, loads both models, processes photos and video with no errors.

- Guest/staff and table rules: 20 automated tests (11 table rules with synthetic people, 9 waiter dispatch including the dummy phones) (`pytest tests`): seating, walking past, the "order not taken" alert and the later "waiting again" alert, reminders and resolved, hand-raise calls, a waiter waving is not a call, staff detection, events and webhook.
- Full pipeline on a 36 s third-party office CCTV clip (not included in this repo) (2 zones, 1280 px): both zones became occupied, both raised hands became calls with reminders and photo snapshots. The clip has no waiter, so the auto-served step was tested only by the rule tests.
- Real restaurant CCTV, 59 s, 5 table zones, wait limit 30 s (25 Dec 2026): tables 1, 2 and 4 got "order not taken yet" alerts at 30 s; staff at the bar were recognised as staff; alerts went to the right section's dummy waiter and one escalated to the next waiter and the manager. Problems: tables 3 and 5 (one guest, and a far table) were missed, customers were undercounted (about 6 at table 2, counted 3–4), and one hand-raise call was a false alarm (a hand holding a phone near the face). No waiter visited a table in the clip, so the auto-clear was not tested on video.

## Accuracy on real CCTV images

The first version used a hand-written rule ("wrist well above the shoulder"). I measured it on real footage, and it missed most real raised hands: people often raise a hand only to head height, elbow on the table. So I trained a classifier instead.

**Data:** 400 classroom CCTV images (2560×1440 to 3840×2160) from [CCNUZFW/Student-behavior-detection-system](https://github.com/CCNUZFW/Student-behavior-detection-system), with **6,881 labeled people, 581 of them raising a hand**. Seated people seen from a ceiling camera, like diners at tables.
**Protocol:** YOLOv8n-pose finds people; each detected person is matched to a label (IoU ≥ 0.3). Images are only partly labeled, so unlabeled people are ignored. Scores are per person per frame.

| Detector | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Hand-written rule (v1) | 0.79 | **0.09** | 0.16 | – |
| **Learned classifier**, 5-fold CV grouped by image | 0.66 | **0.65** | **0.66** | 0.94 |
| Learned classifier, 40 held-out images | 0.69 | 0.65 | 0.67 | 0.94 |
| Learned classifier, browser input size (640 px), held-out | 0.55 | 0.31 | 0.40 | 0.85 |

- The CCTV app runs the pose model at **1280 px** (default `--imgsz 1280`), where it finds 85% of the labeled raised-hand people. In the browser demo (640 px) far-away people are often missed. That's fine for a close camera over 4–6 tables, weaker for a wide room.
- A call needs the hand held for 0.8 s (several frames), so per-call detection is higher than the per-frame numbers above.
- Bigger pose models (YOLO11s/m-pose) were tested too and found *fewer* raised hands in these crowded scenes, so the fast nano model stays.
- Limits: classroom images, mostly children, one region. A restaurant-specific dataset would improve it further.

Reproduce: `cd evaluation && ./get_data.sh && python extract.py yolov8n-pose.pt 1280 && python train.py persons_yolov8n-pose_1280.json && python export_model.py`
The dataset images show students and are used **only for evaluation**: they are not included in this repo or on the demo site.

## Limits (honest)
- Pose detection needs a camera angle where arms are visible; heavy occlusion lowers accuracy.
- `yolov8n-pose` is the fastest model; use `--model yolov8s-pose.pt` for better accuracy on a GPU.
- No faces are stored or recognised. Only boxes and keypoints are used, and video never leaves the machine.

## Credits
The customer/staff rules, the unattended-table timer, the Telegram sender and the rule-test style are adapted from [ashfaknawshad/restaurant-table-monitor](https://github.com/ashfaknawshad/restaurant-table-monitor) (MIT licence, © 2026 ashfaknawshad). Added here: the learned hand-raise classifier and calls, staff hand-raises ignored, call reminders, frame-fraction zones and the browser version.

## License
YOLOv8 by Ultralytics is **AGPL-3.0**. Commercial closed-source use needs an Ultralytics Enterprise license.
