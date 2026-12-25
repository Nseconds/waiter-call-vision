"""
Alerts: console, kitchen board log, optional webhook (n8n/Zapier) and optional Telegram with a snapshot.

Telegram sending in a background thread and the message style are adapted from
ashfaknawshad/restaurant-table-monitor (MIT licence), tablemonitor/alerts.py.

Telegram setup: message @BotFather -> /newbot -> copy the token; add the bot to the staff
group, send a message there, open https://api.telegram.org/bot<TOKEN>/getUpdates and copy
the chat id. Then set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID (never put them in a file
you commit).
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

from service import ALERT_KINDS, Event, Kind


def message(e: Event, branch: str = "") -> str:
    m, s = divmod(int(e.wait_seconds), 60)
    where = f"{branch + ' · ' if branch else ''}Table {e.table_name}"
    people = f"{e.guests} customer{'s' if e.guests != 1 else ''}"
    waited = f"{m} min {s:02d} s"
    if e.kind in (Kind.UNATTENDED, Kind.REMINDER):
        head = "⚠️" if e.kind is Kind.UNATTENDED else "⏰ Still waiting:"
        if not e.order_taken:
            return f"{head} {where}: {people} waiting {waited}. Order not taken yet, no waiter has visited."
        return f"{head} {where}: {people} waiting {waited} since a waiter last visited."
    return {
        Kind.CALL: f"🙋 {where} is calling a waiter (hand raised), {people}" + ("" if e.order_taken else ", order not taken yet"),
        Kind.CALL_REMINDER: f"🙋 {where} still calling, {waited}",
        Kind.RESOLVED: f"✅ {where} attended after {waited}",
        Kind.SERVED: f"{where}: waiter visited" + ("" if e.order_taken else " (order taken)"),
    }.get(e.kind, f"{where}: {e.kind.value}")


class Notifier:
    def __init__(self, webhook: str | None = None, telegram: bool = False, branch: str = "",
                 out_dir: str = "output", session=None):
        self.webhook, self.branch = webhook, branch
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.events_file = (self.out / "events.jsonl").open("a", encoding="utf-8")
        self.log: list[str] = []
        self.sent: list[dict] = []
        self.token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
        self.chat = os.environ.get("TELEGRAM_CHAT_ID", "")
        self.telegram = telegram and bool(self.token and self.chat)
        if telegram and not self.telegram:
            print("Telegram requested but TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID are not set; alerts stay local.", flush=True)
        self._s = session
        self._q: queue.Queue = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def handle(self, events: list[Event], snapshot=None) -> None:
        for e in events:
            self.events_file.write(json.dumps(e.to_dict()) + "\n")
            self.events_file.flush()
            text = message(e, self.branch)
            line = f"{time.strftime('%H:%M:%S')}  {text}"
            self.log = [line, *self.log][:12]
            print(line, flush=True)
            if e.kind not in ALERT_KINDS:
                continue
            img = None
            if snapshot is not None and e.kind is not Kind.RESOLVED:
                (self.out / "alerts").mkdir(exist_ok=True)
                img = self.out / "alerts" / f"{datetime.now():%Y%m%d-%H%M%S}_T{e.table_id}_{e.kind.value}.jpg"
                cv2.imwrite(str(img), snapshot)
            self.sent.append({**e.to_dict(), "message": text, "snapshot": str(img) if img else None})
            self._q.put((e, text, img))

    def write_summary(self, summary: dict) -> Path:
        p = self.out / "summary.json"
        p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return p

    def close(self, timeout: float = 15.0) -> None:
        end = time.time() + timeout
        while not self._q.empty() and time.time() < end:
            time.sleep(0.1)
        self.events_file.close()

    def _run(self) -> None:  # background sender: a slow network never stalls the camera loop
        import requests
        s = self._s or requests.Session()
        base = f"https://api.telegram.org/bot{self.token}"
        while True:
            e, text, img = self._q.get()
            if self.webhook:
                try:
                    s.post(self.webhook, json={**e.to_dict(), "message": text, "time": time.time()}, timeout=5)
                except Exception as ex:
                    print(f"webhook failed: {ex}", flush=True)
            if self.telegram:
                for attempt in range(3):
                    try:
                        if img:
                            with open(img, "rb") as f:
                                r = s.post(f"{base}/sendPhoto", data={"chat_id": self.chat, "caption": text}, files={"photo": f}, timeout=20)
                        else:
                            r = s.post(f"{base}/sendMessage", data={"chat_id": self.chat, "text": text}, timeout=20)
                        if r.ok:
                            break
                        print(f"Telegram error {r.status_code}", flush=True)
                    except Exception as ex:
                        print(f"Telegram failed: {ex}", flush=True)
                    time.sleep(2 * (attempt + 1))
            self._q.task_done()
