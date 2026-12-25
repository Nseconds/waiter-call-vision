"""Rule tests with synthetic people (no model or video needed). Scenario style adapted from
ashfaknawshad/restaurant-table-monitor tests (MIT)."""
import sys
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cctv"))

from alerts import Notifier  # noqa: E402
from service import Kind, Observation, People, Role, Rules, Service, StaffRules, Zone  # noqa: E402

W, H, DT = 1000, 500, 0.2
TABLES = {i: Zone(i, str(i), Zone.rect(0.2 * (i - 1) * 2, 0.0, 0.2, 0.4), W, H, 0.03) for i in (1, 2, 3)}
BAR = {"bar": Zone("bar", "Bar", Zone.rect(0.0, 0.8, 0.2, 0.2), W, H)}
# table 1: x 0-200, table 2: x 400-600, table 3: x 800-1000 (all y 0-200 px)


def seated(tid, x, y, hand=False):
    return Observation(tid, (x, y), box_height=80, aspect=1.5, hand_up=hand)


def standing(tid, x, y, hand=False):
    return Observation(tid, (x, y), box_height=160, aspect=3.0, hand_up=hand)


class Sim:
    def __init__(self, staff=None, **rules):
        self.r = Rules(**{"unattended_minutes": 1.0, "revisit_minutes": 1.0, "reminder_minutes": 1.0, "call_reminder_seconds": 30, **rules})
        self.people = People(self.r, staff or StaffRules(), TABLES, BAR)
        self.svc = Service(TABLES, self.r)
        self.t, self.events = 0.0, []

    def run(self, seconds, observe):
        end = self.t + seconds
        while self.t < end - 1e-9:
            self.t = round(self.t + DT, 6)
            self.events += self.svc.update(self.people.update(observe(self.t), self.t), self.t)
        return self

    def kinds(self, table=None):
        return [e.kind for e in self.events if table is None or e.table_id == table]


def test_sitting_guest_occupies_table():
    s = Sim().run(25, lambda t: [seated(1, 100, 100)])
    assert s.svc.tables[1].occupied and s.people.people[1].role is Role.CUSTOMER
    assert Kind.OCCUPIED in s.kinds(1)


def test_walking_past_does_not_occupy():
    s = Sim().run(30, lambda t: [standing(1, -50 + t * 30, 100)])
    assert not any(tb.occupied for tb in s.svc.tables.values())


def test_guest_hand_raise_calls_and_staff_visit_resolves_it():
    s = Sim().run(25, lambda t: [seated(1, 100, 100)])
    s.run(2, lambda t: [seated(1, 100, 100, hand=True)])
    assert s.svc.tables[1].calling and Kind.CALL in s.kinds(1)
    s.people.s.track_ids.append(7)  # track 7 is a known waiter
    s.run(5, lambda t: [seated(1, 100, 100), standing(7, 210, 100)])  # stands beside table 1
    assert not s.svc.tables[1].calling
    assert Kind.RESOLVED in s.kinds(1) and Kind.SERVED in s.kinds(1)


def test_hand_must_stay_up_briefly():
    s = Sim().run(25, lambda t: [seated(1, 100, 100)])
    s.run(0.4, lambda t: [seated(1, 100, 100, hand=True)])
    assert Kind.CALL not in s.kinds(1)


def test_waiter_waving_is_not_a_call():
    s = Sim().run(25, lambda t: [seated(1, 100, 100)])
    s.people.s.track_ids.append(7)
    s.run(3, lambda t: [seated(1, 100, 100), standing(7, 100, 100, hand=True)])
    assert Kind.CALL not in s.kinds(1)


def test_unattended_alert_then_reminder_then_resolved():
    s = Sim().run(25 + 61, lambda t: [seated(1, 100, 100)])
    assert Kind.UNATTENDED in s.kinds(1)
    s.run(60, lambda t: [seated(1, 100, 100)])
    assert Kind.REMINDER in s.kinds(1)
    s.people.s.track_ids.append(7)
    s.run(5, lambda t: [seated(1, 100, 100), standing(7, 205, 100)])
    assert Kind.RESOLVED in s.kinds(1) and s.svc.tables[1].wait(s.t) < 5


def test_staff_detected_by_visiting_tables_and_by_staff_area():
    path = [(100, 210), (500, 210), (900, 210)]  # stops beside each table for 3 s
    s = Sim().run(9.2, lambda t: [standing(5, *path[min(int(t // 3), 2)])])
    assert s.people.people[5].role is Role.STAFF
    s2 = Sim().run(5, lambda t: [standing(6, 100, 450)])
    assert s2.people.people[6].role is Role.STAFF and s2.people.people[6].staff_reason == "staff area"


def test_call_reminder_and_table_empties():
    s = Sim().run(25, lambda t: [seated(1, 100, 100)])
    s.run(31, lambda t: [seated(1, 100, 100, hand=True)])
    assert Kind.CALL_REMINDER in s.kinds(1)
    s.run(70, lambda t: [])
    assert not s.svc.tables[1].occupied and Kind.EMPTY in s.kinds(1)


def test_notifier_writes_events_and_sends_webhook(tmp_path, monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    sess = MagicMock()
    n = Notifier(webhook="http://hook", telegram=True, out_dir=str(tmp_path), session=sess)
    s = Sim().run(25, lambda t: [seated(1, 100, 100)])
    s.run(2, lambda t: [seated(1, 100, 100, hand=True)])
    n.handle(s.events)
    n.close()
    assert (tmp_path / "events.jsonl").read_text().count("\n") == len(s.events)
    assert n.telegram is False and sess.post.call_args.args[0] == "http://hook"
    assert "calling a waiter" in n.sent[0]["message"]


def test_alert_says_order_not_taken_until_a_waiter_visits():
    from alerts import message
    guests = lambda t: [seated(1, 100, 100), seated(2, 150, 120)]
    s = Sim().run(25 + 61, guests)                       # 2 guests, nobody visits for over a minute
    first = [e for e in s.events if e.kind is Kind.UNATTENDED][0]
    assert first.guests == 2 and first.order_taken is False
    assert "2 customers waiting" in message(first) and "Order not taken yet" in message(first)
    s.people.s.track_ids.append(7)
    s.run(5, lambda t: guests(t) + [standing(7, 205, 100)])   # waiter takes the order
    assert s.svc.tables[1].order_taken
    s.run(65, guests)                                    # then nobody comes back
    later = [e for e in s.events if e.kind is Kind.UNATTENDED][-1]
    assert later.order_taken is True and "since a waiter last visited" in message(later)


def test_people_walking_by_never_trigger_waiting_alerts():
    s = Sim().run(120, lambda t: [standing(1, (t * 40) % 1000, 100)])
    assert Kind.UNATTENDED not in s.kinds()


def test_after_the_order_the_check_back_limit_is_longer():
    s = Sim(revisit_minutes=3.0)
    guests = lambda t: [seated(1, 100, 100)]
    s.run(25, guests)
    s.people.s.track_ids.append(7)
    s.run(5, lambda t: guests(t) + [standing(7, 205, 100)])     # order taken
    s.run(120, guests)                                          # 2 min: under the 3 min check-back limit
    assert Kind.UNATTENDED not in s.kinds(1)
    s.run(70, guests)                                           # past 3 min
    assert Kind.UNATTENDED in s.kinds(1)
