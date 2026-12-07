# Waiter Call Vision

Guests raise a hand → the kitchen screen flashes the table number. Tables waiting too long get flagged before anyone complains.

Two versions:

| Version | Where | Runs on |
|---|---|---|
| **Browser demo** | [mhdferos.vercel.app/waiter/](https://mhdferos.vercel.app/waiter/) | Your browser (camera, video or photo). Nothing is uploaded. |
| **CCTV app** | `cctv/waiter_call.py` | Any PC next to the restaurant's camera (webcam, video file or RTSP stream) |

## How it works
1. **YOLOv8n-pose** finds every person and 17 body keypoints per frame.
2. Each person is assigned to a **table zone** (from `zones.json` or an auto grid).
3. A **learned hand-raise classifier** (gradient-boosted trees on 40 pose features) decides who is raising a hand. It was trained on real CCTV images (see *Accuracy* below) and runs in Python and in the browser from the same JSON file.
4. **ByteTrack** keeps the same ID on each guest between frames (CCTV app).
5. A **per-table state machine**: seated after 1.5 s, *calling* when a raised hand is held for 0.8 s, *waiting* after `--threshold` seconds without service, *free* after 5 s empty.
6. Alerts go to the **kitchen board** window, the console, and an optional **webhook** (n8n / Zapier / your own server → smartwatch, speaker, table light).

## Run the CCTV app
```bash
cd cctv
pip install -r requirements.txt
python waiter_call.py --source 0 --show                                  # webcam (learned model + tracking)
python waiter_call.py --source rtsp://user:pass@CAMERA_IP/stream --zones zones.json --show
python waiter_call.py --source dining.mp4 --tables 4 --headless --save out.mp4
python waiter_call.py --source 0 --show --webhook https://your-n8n/webhook/waiter
```
In the window: press **1–9** to mark a table served, **q** to quit. Options: `--imgsz 640` (faster), `--rule` (old rule), `--no-track`.

Webhook payload: `{"table": 2, "event": "call" | "waiting", "message": "...", "time": 1733500000.0}`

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

## License
YOLOv8 by Ultralytics is **AGPL-3.0**. Commercial closed-source use needs an Ultralytics Enterprise license.
