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
3. A **per-table state machine**: seated after 1.5 s, *calling* when a wrist stays above the shoulder and near the head for 0.8 s, *waiting* after `--threshold` seconds without service, *free* after 5 s empty.
4. Alerts go to the **kitchen board** window, the console, and an optional **webhook** (n8n / Zapier / your own server → smartwatch, speaker, table light).

## Run the CCTV app
```bash
cd cctv
pip install -r requirements.txt
python waiter_call.py --source 0 --show                                  # webcam
python waiter_call.py --source rtsp://user:pass@CAMERA_IP/stream --zones zones.json --show
python waiter_call.py --source dining.mp4 --tables 4 --headless --save out.mp4
python waiter_call.py --source 0 --show --webhook https://your-n8n/webhook/waiter
```
In the window: press **1–9** to mark a table served, **q** to quit.

Webhook payload: `{"table": 2, "event": "call" | "waiting", "message": "...", "time": 1733500000.0}`

## Run the browser demo
```bash
cd web
npm install
npm run dev      # http://localhost:5173 (camera needs localhost or https)
```
The YOLOv8n-pose model (`web/public/models/yolov8n-pose.onnx`, 13.5 MB) runs in the browser with onnxruntime-web. Deploy `web/` to Vercel or any static host.

## Tested
- Sample image looped as video: 3 tables detected as seated, waiting alerts fired, webhook failure handled without stopping the camera loop, annotated video written (1110×1080).
- Hand-raise rule unit-tested: hand down → no, hand at chest → no, hand above head → yes.

## Limits (honest)
- Pose detection needs a camera angle where arms are visible; heavy occlusion lowers accuracy.
- `yolov8n-pose` is the fastest model; use `--model yolov8s-pose.pt` for better accuracy on a GPU.
- No faces are stored or recognised. Only boxes and keypoints are used, and video never leaves the machine.

## License
YOLOv8 by Ultralytics is **AGPL-3.0**. Commercial closed-source use needs an Ultralytics Enterprise license.
