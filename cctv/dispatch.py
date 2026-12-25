"""
Waiter dispatch: send each table alert to the right waiter, track who is busy, escalate.

The restaurant registers its waiters once (zones.json, "waiters"): name, Telegram chat id,
and the sections they cover. Every table has a section. The camera cannot tell which
waiter is which (no faces, no uniforms), so busy/free comes from the waiters themselves:

  * An alert (customers waiting / hand raised) becomes a TASK for that table.
  * It goes to a FREE waiter of the table's section; if all of them are busy, to any free
    waiter; if nobody is free, to the section's waiters and the manager.
    Among free waiters, the one with the fewest tasks today gets it (fair load).
  * The waiter taps "I'm going" (Telegram button): the task is theirs and they are BUSY.
  * Nobody accepts within escalate_seconds -> offered to the next free waiter, the manager
    is told, and so on.
  * The camera sees staff reach the table (or the board key is pressed) -> task done,
    the waiter is FREE again and gets a short "done" message.

The transport is any object with send(chat_id, text, task_id=None, photo=None) and
updates() -> list of (chat_id, task_id) button taps, so the logic is tested without Telegram.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Waiter:
    name: str
    chat_id: str
    sections: list[str] = field(default_factory=list)
    on_shift: bool = True
    task: str | None = None          # task id they accepted -> busy
    tasks_today: int = 0

    @property
    def free(self) -> bool:
        return self.on_shift and self.task is None


@dataclass
class Task:
    id: str
    table: str
    section: str
    text: str
    created: float
    offered_to: list[str] = field(default_factory=list)   # waiter names, in order
    offered_at: float = 0.0
    accepted_by: str | None = None
    done: bool = False
    photo: object = None


class Dispatcher:
    def __init__(self, waiters: list[Waiter], table_sections: dict, transport, manager_chat: str | None = None,
                 escalate_seconds: float = 60.0):
        self.waiters = {w.name: w for w in waiters}
        self.by_chat = {str(w.chat_id): w for w in waiters}
        self.sections = {str(k): str(v) for k, v in table_sections.items()}
        self.tx, self.manager = transport, manager_chat
        self.escalate_s = escalate_seconds
        self.tasks: dict[str, Task] = {}          # open tasks by table
        self.log: list[str] = []
        self._n = 0

    # ---------------------------------------------------------------- choosing
    def _candidates(self, task: Task) -> list[Waiter]:
        tried = set(task.offered_to)
        free = [w for w in self.waiters.values() if w.free and w.name not in tried]
        mine = [w for w in free if task.section in w.sections]
        pool = mine or free
        return sorted(pool, key=lambda w: (w.tasks_today, w.name))

    def _offer(self, task: Task, t: float) -> None:
        cands = self._candidates(task)
        task.offered_at = t
        if cands:
            w = cands[0]
            task.offered_to.append(w.name)
            self.tx.send(w.chat_id, f"{task.text}\nTap if you're going.", task.id, task.photo)
            self._note(f"Table {task.table} -> {w.name}")
        else:  # nobody free: everyone in the section (or everyone) plus the manager
            sect = [w for w in self.waiters.values() if w.on_shift and task.section in w.sections] or \
                   [w for w in self.waiters.values() if w.on_shift]
            for w in sect:
                if w.name not in task.offered_to:
                    task.offered_to.append(w.name)
                self.tx.send(w.chat_id, f"{task.text}\nAll waiters are busy. Tap if you can go.", task.id, task.photo)
            self._tell_manager(f"No free waiter for Table {task.table}. {task.text}")
            self._note(f"Table {task.table}: nobody free, sent to all + manager")

    def _tell_manager(self, text: str) -> None:
        if self.manager:
            self.tx.send(self.manager, text)

    def _note(self, line: str) -> None:
        self.log = [line, *self.log][:12]

    # ---------------------------------------------------------------- events
    def alert(self, table, text: str, t: float, photo=None) -> Task:
        """New or repeated alert for a table. A repeat while a task is open only re-sends it."""
        key = str(table)
        task = self.tasks.get(key)
        if task and not task.done:
            if task.accepted_by:
                self.tx.send(self.waiters[task.accepted_by].chat_id, f"Reminder: {text}", task.id, photo)
            return task
        self._n += 1
        task = Task(f"T{key}-{self._n}", key, self.sections.get(key, ""), text, t, photo=photo)
        self.tasks[key] = task
        self._offer(task, t)
        return task

    def accept(self, chat_id, task_id: str, t: float) -> str:
        w = self.by_chat.get(str(chat_id))
        task = next((x for x in self.tasks.values() if x.id == task_id), None)
        if w is None or task is None or task.done:
            return "This table is already handled."
        if task.accepted_by == w.name:
            return f"Table {task.table} is already yours."
        if task.accepted_by and task.accepted_by != w.name:
            return f"{task.accepted_by} is already going to Table {task.table}."
        if w.task and w.task != task.id:
            return "Finish your current table first."
        task.accepted_by, w.task = w.name, task.id
        w.tasks_today += 1
        self._note(f"{w.name} going to Table {task.table}")
        return f"Thanks {w.name}, Table {task.table} is yours."

    def resolved(self, table, t: float) -> None:
        """Camera saw staff at the table (or board key pressed): close the task, free the waiter."""
        task = self.tasks.pop(str(table), None)
        if not task:
            return
        task.done = True
        if task.accepted_by:
            w = self.waiters[task.accepted_by]
            w.task = None
            self.tx.send(w.chat_id, f"✅ Table {task.table} done. You're free.")
        self._note(f"Table {task.table} attended")

    def tick(self, t: float) -> None:
        """Handle button taps and escalate unaccepted tasks. Call every frame."""
        for chat_id, task_id in self.tx.updates():
            reply = self.accept(chat_id, task_id, t)
            self.tx.send(chat_id, reply)
        for task in list(self.tasks.values()):
            if not task.done and not task.accepted_by and t - task.offered_at >= self.escalate_s:
                waited = int(t - task.created)
                self._tell_manager(f"Nobody accepted Table {task.table} for {waited} s ({', '.join(task.offered_to)}).")
                self._offer(task, t)

    def status(self) -> list[str]:
        return [f"{w.name}: {'off' if not w.on_shift else 'BUSY T' + self.tasks_table(w.task) if w.task else 'free'}"
                for w in self.waiters.values()]

    def tasks_table(self, task_id) -> str:
        return next((t.table for t in self.tasks.values() if t.id == task_id), "?")


class TelegramTransport:
    """Telegram Bot API: messages with an "I'm going" button, and polling for taps."""

    def __init__(self, token: str, session=None):
        import requests
        self.base = f"https://api.telegram.org/bot{token}"
        self.s = session or requests.Session()
        self.offset = 0

    def send(self, chat_id, text: str, task_id: str | None = None, photo=None) -> None:
        markup = {"inline_keyboard": [[{"text": "🏃 I'm going", "callback_data": task_id}]]} if task_id else None
        try:
            import json
            data = {"chat_id": chat_id}
            if markup:
                data["reply_markup"] = json.dumps(markup)
            if photo:
                with open(photo, "rb") as f:
                    self.s.post(f"{self.base}/sendPhoto", data={**data, "caption": text}, files={"photo": f}, timeout=20)
            else:
                self.s.post(f"{self.base}/sendMessage", data={**data, "text": text}, timeout=20)
        except Exception as e:
            print(f"Telegram send failed: {e}", flush=True)

    def updates(self) -> list[tuple[str, str]]:
        try:
            r = self.s.get(f"{self.base}/getUpdates", params={"offset": self.offset, "timeout": 0,
                                                             "allowed_updates": '["callback_query"]'}, timeout=5)
            out = []
            for u in r.json().get("result", []):
                self.offset = u["update_id"] + 1
                cq = u.get("callback_query")
                if cq:
                    self.s.post(f"{self.base}/answerCallbackQuery", data={"callback_query_id": cq["id"]}, timeout=5)
                    out.append((str(cq["from"]["id"]), cq.get("data", "")))
            return out
        except Exception:
            return []


class ConsoleTransport:
    """Prints instead of sending (no Telegram configured)."""

    def send(self, chat_id, text, task_id=None, photo=None):
        print(f"  -> [{chat_id}] {text.replace(chr(10), ' | ')}", flush=True)

    def updates(self):
        return []
