import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cctv"))

from dispatch import Dispatcher, Waiter  # noqa: E402


class FakeTx:
    def __init__(self):
        self.sent, self.taps = [], []

    def send(self, chat_id, text, task_id=None, photo=None):
        self.sent.append((str(chat_id), text, task_id))

    def updates(self):
        taps, self.taps = self.taps, []
        return taps

    def to(self, chat):
        return [s for s in self.sent if s[0] == chat]


def make():
    tx = FakeTx()
    ws = [Waiter("Arun", "1", ["A"]), Waiter("Fathima", "2", ["B"]), Waiter("Rahul", "3", ["A", "B"])]
    d = Dispatcher(ws, {"1": "A", "2": "A", "3": "B"}, tx, manager_chat="9", escalate_seconds=60)
    return d, tx


def test_alert_goes_to_a_free_waiter_of_that_section():
    d, tx = make()
    task = d.alert(3, "Table 3: 4 customers waiting", 0)
    assert task.offered_to == ["Fathima"] and tx.to("2")[0][2] == task.id   # alphabetical tie: Fathima before Rahul


def test_accept_makes_waiter_busy_and_next_alert_goes_to_someone_else():
    d, tx = make()
    t1 = d.alert(1, "Table 1 waiting", 0)                 # Arun (A, 0 tasks)
    tx.taps.append(("1", t1.id)); d.tick(1)
    assert d.waiters["Arun"].task == t1.id and not d.waiters["Arun"].free
    t2 = d.alert(2, "Table 2 waiting", 2)                 # section A, Arun busy -> Rahul
    assert t2.offered_to == ["Rahul"]


def test_nobody_accepts_escalates_to_next_waiter_and_manager():
    d, tx = make()
    t = d.alert(1, "Table 1 waiting", 0)
    d.tick(30)
    assert t.offered_to == ["Arun"]
    d.tick(61)
    assert t.offered_to == ["Arun", "Rahul"] and any("Nobody accepted" in s[1] for s in tx.to("9"))


def test_all_busy_sends_to_section_and_manager():
    d, tx = make()
    for name in d.waiters:
        d.waiters[name].task = "x"
    d.alert(3, "Table 3 waiting", 0)
    assert {s[0] for s in tx.sent} >= {"2", "3", "9"}
    assert any("All waiters are busy" in s[1] for s in tx.to("2"))


def test_second_tap_is_refused_and_resolution_frees_waiter():
    d, tx = make()
    t = d.alert(1, "Table 1 waiting", 0)
    assert "yours" in d.accept("1", t.id, 1)
    assert "already going" in d.accept("3", t.id, 2)
    d.resolved(1, 30)
    assert d.waiters["Arun"].free and "done" in tx.to("1")[-1][1] and "1" not in d.tasks


def test_repeat_alert_reminds_the_waiter_instead_of_new_task():
    d, tx = make()
    t = d.alert(1, "Table 1 waiting", 0)
    d.accept("1", t.id, 1)
    again = d.alert(1, "Table 1 still waiting", 300)
    assert again is t and tx.to("1")[-1][1].startswith("Reminder")


def test_fair_load_prefers_waiter_with_fewer_tasks():
    d, tx = make()
    d.waiters["Fathima"].tasks_today = 5
    t = d.alert(3, "Table 3 waiting", 0)
    assert t.offered_to == ["Rahul"]


def test_demo_phones_show_alerts_and_pass_taps_to_dispatcher():
    import urllib.parse
    import urllib.request
    from demo_phones import DUMMY_WAITERS, MANAGER, DemoPhones
    phones = DemoPhones({w["chat_id"]: w["name"] for w in DUMMY_WAITERS}, port=8799)
    ws = [Waiter(w["name"], w["chat_id"], w["sections"]) for w in DUMMY_WAITERS]
    d = Dispatcher(ws, {"1": "A"}, phones, MANAGER)
    task = d.alert(1, "Table 1: 3 customers waiting", 0)
    page = urllib.request.urlopen("http://127.0.0.1:8799/").read().decode()
    assert "Table 1: 3 customers waiting" in page and "going" in page
    data = urllib.parse.urlencode({"chat": "demo-arun", "task": task.id}).encode()
    urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8799/", data=data))
    d.tick(1)
    assert d.waiters["Arun"].task == task.id


def test_demo_auto_accept():
    import time as _t
    from demo_phones import DUMMY_WAITERS, MANAGER, DemoPhones
    phones = DemoPhones({w["chat_id"]: w["name"] for w in DUMMY_WAITERS}, auto_accept=0.05, serve=False)
    d = Dispatcher([Waiter(w["name"], w["chat_id"], w["sections"]) for w in DUMMY_WAITERS], {"1": "A"}, phones, MANAGER)
    task = d.alert(1, "Table 1 waiting", 0)
    _t.sleep(0.1)
    d.tick(1)
    assert d.waiters["Arun"].task == task.id


def test_tapping_twice_does_not_count_twice():
    d, tx = make()
    t = d.alert(1, "Table 1 waiting", 0)
    d.accept("1", t.id, 1)
    assert d.accept("1", t.id, 2) == "Table 1 is already yours."
    assert d.waiters["Arun"].tasks_today == 1
