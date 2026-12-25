"""
Dummy waiter phones: a stand-in for Telegram, for demos and testing.

Each dummy waiter gets a "phone" on a local web page (http://localhost:8765). Alerts appear
there with an "I'm going" button, exactly like the Telegram message; tapping it is passed
to the dispatcher the same way a Telegram tap is. --auto-accept makes the dummy waiters
tap by themselves after a few seconds, for unattended demos and recorded videos.

Uses only the Python standard library.
"""
from __future__ import annotations

import html
import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

DUMMY_WAITERS = [
    {"name": "Arun", "chat_id": "demo-arun", "sections": ["A"]},
    {"name": "Fathima", "chat_id": "demo-fathima", "sections": ["B"]},
    {"name": "Rahul", "chat_id": "demo-rahul", "sections": ["A", "B"]},
]
MANAGER = "demo-manager"


class DemoPhones:
    def __init__(self, names: dict[str, str], port: int = 8765, auto_accept: float | None = None, serve: bool = True):
        self.names = {**names, MANAGER: "Manager"}             # chat id -> display name
        self.inbox: dict[str, list[dict]] = {c: [] for c in self.names}
        self.taps: list[tuple[str, str]] = []
        self.auto_accept = auto_accept
        self._pending: list[tuple[float, str, str]] = []       # (time, chat, task) for auto-accept
        self.lock = threading.Lock()
        self.port = port
        if serve:
            self._serve()

    # transport interface -------------------------------------------------
    def send(self, chat_id, text, task_id=None, photo=None):
        chat = str(chat_id)
        with self.lock:
            self.inbox.setdefault(chat, []).insert(0, {"t": time.strftime("%H:%M:%S"), "text": text, "task": task_id, "tapped": False})
            del self.inbox[chat][30:]
            if task_id and self.auto_accept is not None and chat != MANAGER:
                self._pending.append((time.time() + self.auto_accept * random.uniform(0.7, 1.3), chat, task_id))
        print(f"  📱 {self.names.get(chat, chat)}: {text.replace(chr(10), ' | ')}", flush=True)

    def updates(self):
        now = time.time()
        with self.lock:
            due = [(c, t) for when, c, t in self._pending if when <= now]
            self._pending = [p for p in self._pending if p[0] > now]
            taps, self.taps = self.taps + due, []
            for c, task in taps:
                for m in self.inbox.get(c, []):
                    if m["task"] == task:
                        m["tapped"] = True
        return taps

    def tap(self, chat_id: str, task_id: str) -> None:
        with self.lock:
            self.taps.append((str(chat_id), task_id))

    # web page --------------------------------------------------------------
    def page(self) -> str:
        with self.lock:
            phones = []
            for chat, name in self.names.items():
                msgs = "".join(
                    f'<div class="msg"><small>{m["t"]}</small><p>{html.escape(m["text"]).replace(chr(10), "<br>")}</p>'
                    + (f'<form method="post"><input type="hidden" name="chat" value="{chat}"><input type="hidden" name="task" value="{m["task"]}">'
                       f'<button {"disabled" if m["tapped"] else ""}>{"✓ tapped" if m["tapped"] else "🏃 I&#39;m going"}</button></form>'
                       if m["task"] else "") + "</div>"
                    for m in self.inbox.get(chat, []))
                phones.append(f'<div class="phone"><h2>{html.escape(name)}</h2>{msgs or "<p class=empty>No messages</p>"}</div>')
        return ("<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=2><title>Dummy waiter phones</title><style>"
                "body{font-family:system-ui,sans-serif;background:#eef2f4;margin:0;padding:16px}h1{font-size:18px}"
                ".row{display:flex;gap:16px;flex-wrap:wrap}.phone{width:270px;height:520px;overflow:auto;background:#fff;"
                "border:8px solid #222;border-radius:28px;padding:12px}.phone h2{font-size:16px;margin:4px 0 10px}"
                ".msg{background:#e7f3ff;border-radius:10px;padding:8px;margin-bottom:8px;font-size:13px}.msg p{margin:4px 0}"
                "button{width:100%;padding:6px;border:0;border-radius:8px;background:#2a9d4b;color:#fff;font-weight:600}"
                "button:disabled{background:#999}.empty{color:#888}</style><h1>Dummy waiter phones (demo, no Telegram)</h1>"
                f'<div class="row">{"".join(phones)}</div>')

    def _serve(self) -> None:
        phones = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _ok(self, body: str, ctype="text/html; charset=utf-8"):
                b = body.encode()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                if self.path.startswith("/api"):
                    with phones.lock:
                        self._ok(json.dumps(phones.inbox), "application/json")
                else:
                    self._ok(phones.page())

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                q = parse_qs(self.rfile.read(n).decode())
                if q.get("chat") and q.get("task"):
                    phones.tap(q["chat"][0], q["task"][0])
                self.send_response(303)
                self.send_header("Location", "/")
                self.end_headers()

        srv = ThreadingHTTPServer(("127.0.0.1", self.port), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print(f"Dummy waiter phones: http://localhost:{self.port}", flush=True)
