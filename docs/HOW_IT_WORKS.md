# Waiter Call Vision: how it works and algorithms

Muhammad Feros Fazaludeen · December 2026

## Overview

Waiter Call Vision watches a restaurant’s existing CCTV and alerts a free waiter when customers have sat at a table too long without anyone taking their order. A typical alert reads: *“Table 3: 4 customers waiting 6 min 10 s. Order not taken yet, no waiter has visited.”*

**The problem:** in a busy dining room a seated table is easy to forget. Slow service is one of the most common complaints, and managers cannot watch every table.

**What it does, in short:**

- Finds every person on camera and decides who is a **customer** (sitting at a table) and who is **staff**.
- Times each occupied table from the moment the customers sit down, until a waiter reaches it.
- After a set time (default 5 minutes) with no waiter, sends an **alert** with the table, the number of customers and the wait.
- Flags a customer who **raises a hand** straight away.
- Sends each alert to a **free waiter of that table’s section**, who accepts it with one tap; nobody accepting means it moves on to the next waiter and the manager.
- Clears the alert by itself when the camera sees a waiter at the table.

It runs on one PC next to the camera. No video leaves the restaurant, no faces are stored or recognised: only body boxes and keypoints are used.

Code: [github.com/Nseconds/waiter-call-vision](https://github.com/Nseconds/waiter-call-vision)

## How it works

```mermaid
flowchart TD
    cam["CCTV camera<br/>webcam, video file or RTSP, 5 frames/s"] --> yolo["YOLOv8 Pose<br/>person boxes + 17 keypoints"]
    yolo --> track["ByteTrack<br/>same ID frame to frame"]
    track --> hand["Hand-raise classifier<br/>gradient-boosted trees, 40 pose features"]
    track --> roles["Customer or staff?<br/>seated 20 s / staff area or 3 tables"]
    hand --> timer["Table timer (state machine per table)<br/>alert after 5 min with no waiter visit; raised hand alerts now"]
    roles --> timer
    timer --> alerts["Alerts<br/>kitchen board, event log, n8n webhook, photo"]
    timer --> dispatch["Waiter dispatch<br/>free waiter of the section, fewest tables first"]
    dispatch --> phone["Waiter's phone<br/>Telegram or dummy phone, taps I'm going"]
    phone -. "waiter reaches the table: camera sees staff, alert clears, waiter free" .-> timer
```

CCTV camera · Webcam, video file or RTSP · 5 frames a second analysed\
YOLOv8 Pose · Finds each person and · 17 body keypoints\
ByteTrack · Keeps the same ID on a · person from frame to frame\
Hand-raise classifier · Gradient-boosted trees · on 40 pose features\
Customer or staff? · Customer: seated for 20 s · Staff: staff area or 3 tables\
Table timer (state machine per table) · Counts time since the customers sat or a waiter last came · Alert after 5 min with reminders; a raised hand alerts now\
Alerts · Kitchen board, event log, · n8n webhook, table photo\
Waiter dispatch · Free waiter of the section, · fewest tables today first\
Waiter's phone · Telegram or dummy phone · Taps I'm going: now busy\
Waiter reaches the table: the camera sees staff there, the alert clears and the waiter is free again

Every analysed frame runs top to bottom: detect people, follow them, decide who is a customer, update each table’s timer, and alert when a table has waited too long. The dashed line closes the loop: when a waiter reaches the table, the camera sees it and the alert and the waiter’s task end.

1. **Camera in.** A webcam, a video file or an RTSP CCTV stream. About 5 frames a second are analysed, because sitting down and serving take seconds, not milliseconds.
2. **People and keypoints.** YOLOv8 Pose returns a box and 17 body points (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles) for every person.
3. **Tracking.** ByteTrack gives each person an ID that stays the same between frames, so the system can measure how long someone has sat still.
4. **Hand raised?** A trained classifier reads each person’s pose and says whether a hand is up.
5. **Customer or staff?** Rules turn each tracked person into a customer, staff or unknown (details below).
6. **Table timer.** Each table runs a small state machine: empty, occupied, calling, waiting too long.
7. **Alerts and dispatch.** Events go to the kitchen board, a log and n8n; alerts go to a free waiter’s phone, who accepts with one tap.

## Algorithms

Seven steps work together: a pose model and a tracker from open source, one model trained for this project, three rule-based steps written for it, and the alert integration.

| Step | Algorithm | Type | File |
| --- | --- | --- | --- |
| Find people | YOLOv8 Pose (nano) | Deep learning, pretrained | Ultralytics |
| Follow people | ByteTrack | Kalman filter + matching | Ultralytics |
| Hand raised? | Gradient-boosted trees, 300 trees, 40 features | Machine learning, trained here | `cctv/hand_model.py` |
| Customer or staff? | Dwell, speed and shape rules | Rules | `cctv/service.py` |
| Table timer | Finite state machine per table | Rules | `cctv/service.py` |
| Who gets the alert | Section + free/busy + fewest-tasks routing, timed escalation | Rules | `cctv/dispatch.py` |
| Kitchen board and alerts | Event log, webhook, Telegram | Integration | `cctv/alerts.py` |

### 1. YOLOv8 Pose: finding people

A single-stage convolutional neural network looks at the whole frame once and returns, for each person, a box, a confidence score and 17 keypoints in the COCO format (x, y and a confidence for each). The nano model is the smallest and runs on a normal CPU. Images go in at **1280 px**: in testing, 640 px missed people far from the camera and their raised hands.

### 2. ByteTrack: following people between frames

A Kalman filter predicts where each person’s box will be in the next frame. New detections are matched to those predictions by box overlap (IoU). ByteTrack’s idea is to match in two passes: confident detections first, then low-confidence ones, so a person who is half hidden behind a pillar keeps the same ID instead of becoming a new person. Stable IDs are what make “sat still for 20 seconds” measurable.

### 3. Hand-raise classifier (trained for this project)

**Features (40 per person).** All points are measured relative to the middle of the shoulders and divided by the shoulder width, so a person near the camera and one far away give the same numbers.

- 33 raw values: x, y and confidence of the 11 upper-body keypoints (nose, eyes, ears, shoulders, elbows, wrists).
- 7 built features: how far each wrist is above its shoulder (highest and lowest), how far a wrist is above the nose, how far an elbow is above its shoulder, how vertical the forearm is, how high the top wrist reaches in the box, and the best wrist confidence.

**Model.** scikit-learn `HistGradientBoostingClassifier`: 300 small decision trees, each correcting the errors of the ones before it (learning rate 0.05, up to 15 leaves per tree, balanced class weights because only about 8% of people raise a hand). The trees are exported to JSON, so the same model runs in Python and in the browser with no machine-learning library at run time.

**Decision.** The trees’ scores are added up and passed through a sigmoid to give a probability; a hand counts as raised at **0.6 or more**, and must stay up for **0.8 s** to count as a call.

**Training data.** 400 classroom CCTV images with 6,881 labelled people, 581 of them raising a hand (the public CCNUZFW student-behaviour dataset). Results are in the last section.

### 4. Customer or staff?

Every tracked person starts as **unknown** and is promoted by evidence (rules adapted from restaurant-table-monitor, MIT licence):

- **Customer**: inside a table zone for 20 s, moving less than 0.25 box-heights a second, with a squat box (height under 2.4 × width, which is how a seated person looks). Walking past or standing at a table never counts.
- **Staff**: 4 s inside a staff-only area (bar, kitchen door, billing counter), or stopping for 2 s or more at 3 different tables within 5 minutes without sitting down. Staff stays staff for as long as the track lives.
- Short gaps are forgiven: stepping out of a zone for under 2 s, or out of a seat for under 8 s, does not reset the timers.

### 5. Table timer: a state machine per table

| State | Enters when | Leaves when |
| --- | --- | --- |
| Free | no customer seated for 60 s | a customer is seated, or a hand is raised in the zone |
| Seated | customers seated; the timer starts | a waiter visits (timer restarts) or 5 min pass |
| Calling | a customer keeps a hand up for 0.8 s | a waiter visits |
| Waiting too long | 5 min with no waiter visit | a waiter visits (alert resolved) |

A **waiter visit** = a staff member standing in the table’s service area (the zone grown by a small margin) for 3 s. The first visit marks the order as taken. Everything is decided per table, not per person, so a customer whose tracking ID changes mid-meal does not reset the table.

Each change produces an event: occupied, call, call reminder (every 60 s), unattended (with “order not taken yet” until the first visit), reminder (every 5 min), served, resolved, empty.

### 6. Waiter dispatch

The camera cannot tell which waiter is which (no faces, no uniforms), so dispatch combines the camera with the waiters’ own taps:

1. An alert becomes a task for that table.
2. Choose a waiter: free waiters of the table’s section first, then any free waiter; ties go to whoever has taken the fewest tables today.
3. Nobody free: send to the whole section and tell the manager.
4. The waiter taps **I’m going** and becomes busy; a second waiter who taps is told someone is already going.
5. No tap within 60 s: offer it to the next free waiter and tell the manager.
6. The camera sees staff at the table: the task closes and the waiter is free again.

## Alerts and integrations

Every event is written to `output/events.jsonl`; alerts also go to the kitchen board, an optional n8n webhook and the waiters’ phones. Sending happens in a background thread, so a slow network never stalls the camera.

| Channel | What it shows | How to turn it on |
| --- | --- | --- |
| Kitchen board | Tables sorted CALLING, WAITING, SEATED, FREE, with customers, wait time and ORDER NOT TAKEN; waiter status; latest events | `--show` (a TV in the kitchen) |
| Event log and summary | Every event as one JSON line; per table at the end: occupied time, waiter visits, calls, alerts, longest wait | always on, `--out` folder |
| Table photo | A snapshot of the frame for each alert | always on, `output/alerts/` |
| n8n webhook | The alert as JSON, for any n8n flow (WhatsApp, Google Sheets, a speaker, a table light) | `--webhook <n8n URL>` |
| Telegram | The alert, the photo and an **I’m going** button, to the chosen waiter | `TELEGRAM_BOT_TOKEN` + waiters in `zones.json` |
| Dummy phones | The same messages and button on a local web page, for demos | `--demo-waiters` (+ `--auto-accept 5`) |

**What n8n receives** (one POST per alert):

```json
{"kind": "unattended", "table": 3, "name": "3", "wait_seconds": 370.0,
 "guests": 4, "order_taken": false,
 "message": "Table 3: 4 customers waiting 6 min 10 s. Order not taken yet, no waiter has visited.",
 "time": 1798190000.0}
```

A typical n8n flow: **Webhook** node → **IF** `kind` is `unattended` → **WhatsApp** or **Telegram** message to the manager, plus **Google Sheets** append for a daily service report.

**Telegram setup (once):** create a bot with @BotFather and copy its token; each waiter sends `/start` to the bot and their chat id goes into `zones.json` with their sections. The token stays in an environment variable, never in a file that is committed.

## n8n workflow

The n8n workflow ([`n8n/waiter-alerts.workflow.json`](../n8n/waiter-alerts.workflow.json), 14 nodes) keeps a log of every alert in Google Sheets, escalates to the manager when customers have waited 10 minutes or more, and sends the manager a service report every night. Waiters still get their own alerts straight from the app.

```mermaid
flowchart LR
    subgraph F1["1. Every alert the CCTV app sends"]
      wh(["Waiter alert webhook"]) --> st["Settings"] --> pr["Prepare event (Code)"]
      pr --> log[("Log to Google Sheets")]
      pr --> cw{"Customers waiting?"}
      cw -- true --> tl{"Waiting too long? 10 min"}
      tl -- true --> esc["Escalate to manager (Telegram)"]
      tl -- false --> no["No escalation needed"]
    end
    subgraph F2["2. Every night at 23:00"]
      sc(["Schedule trigger"]) --> rs["Report settings"] --> rd[("Read today's events")] --> bd["Build service report (Code)"] --> sd["Send daily report (Telegram)"]
    end
```

**Flow 1, every alert:** the webhook receives the alert; Settings holds the manager chat id, sheet URL and 10-minute limit; Prepare event makes one clean row (time, table, kind, customers, wait in minutes, order taken); the row is appended to the *Events* sheet; only *unattended* and *reminder* alerts go on; at 10 minutes or more the manager gets "🚨 Escalation: ... Their order has still not been taken."

**Flow 2, every night:** today's rows are read back and counted per table (waiting alerts, alerts before the order was taken, hand calls, resolved, longest wait), longest waits first, and sent to the manager on Telegram.

Set-up steps: [n8n/README.md](../n8n/README.md). Both code nodes were run on sample alerts; the workflow has not yet been run inside n8n.

## Settings, results and limits

### Main settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `--wait-minutes` | 5 | Alert when seated customers wait this long with no waiter visit |
| `seat_seconds` | 20 s | Time sitting still in a table zone before someone counts as a customer |
| `service_seconds` | 3 s | Time a waiter must stand at the table to count as a visit |
| `raise_seconds` | 0.8 s | Time a hand must stay up to count as a call |
| `reminder_minutes` | 5 | Repeat the waiting alert this often |
| `escalate_seconds` | 60 s | Move an alert to the next waiter if nobody taps |
| `--imgsz` | 1280 px | Pose model input size; 640 is faster but misses far-away hands |
| `--process-fps` | 5 | Frames analysed per second |

Table zones (rectangles or polygons), sections, staff-only areas and waiters are set once per camera in `zones.json`.

### Results

**Hand-raise classifier**, 5-fold cross-validation grouped by image (no image in both training and testing):

| Method | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Learned model, 1280 px | 0.66 | 0.65 | **0.66** |
| Learned model, held-out images | 0.69 | 0.65 | 0.67 |
| Hand-written rule (wrist above shoulder) | 0.79 | 0.09 | 0.16 |

The model also has a ROC AUC of 0.94. The pose model finds 85% of the people who raise a hand at 1280 px; the browser demo runs at 640 px and scores F1 0.40 on the same held-out images.

**Service rules:** 20 automated tests pass with simulated people: seating, walking past, the order-not-taken alert and the later waiting-again alert, reminders, resolution by a waiter visit, a waiter waving not counting as a call, staff detection, waiter routing, escalation and the dummy phones.

**Full run:** on a 36-second CCTV clip at 1280 px, both table zones were occupied, both raised hands became calls with reminders and photos, and each alert reached the right section’s dummy waiter.

**Real restaurant CCTV test:** Real restaurant CCTV, 59 s, 5 table zones, wait limit 30 s (25 Dec 2026): tables 1, 2 and 4 got "order not taken yet" alerts at 30 s; staff at the bar were recognised as staff; alerts went to the right section's dummy waiter and one escalated to the next waiter and the manager. Problems: tables 3 and 5 (one guest, and a far table) were missed, customers were undercounted (about 6 at table 2, counted 3–4), and one hand-raise call was a false alarm (a hand holding a phone near the face). No waiter visited a table in the clip, so the auto-clear was not tested on video.

### Limits

- The hand-raise model was trained on **classroom** CCTV, not restaurant footage; accuracy in a restaurant is not measured yet.
- The waiter-visit and waiting alerts are proven by the rule tests only; no test video with a real waiter has been run yet.
- Pose detection needs arms to be visible; heavy occlusion and very wide shots lower accuracy.
- The camera cannot say which waiter is which; busy and free come from the waiters’ taps.
- Staff detection without staff-only areas relies on a waiter stopping at 3 tables, so a new waiter counts as staff only after their first few stops.
- YOLOv8 is AGPL-3.0: commercial closed-source use needs an Ultralytics licence.

### Credits

The customer/staff rules, the unattended-table timer, the Telegram sender and the test style are adapted from [ashfaknawshad/restaurant-table-monitor](https://github.com/ashfaknawshad/restaurant-table-monitor) (MIT licence). YOLOv8 Pose and ByteTrack come from [Ultralytics](https://github.com/ultralytics/ultralytics). The hand-raise classifier, its training and evaluation, the order-not-taken alerts and waiter dispatch were written for this project.
