"""
Table service logic: who is a guest, who is staff, which table is calling, which is unattended.

The people/staff rules and the per-table state machine are adapted from
ashfaknawshad/restaurant-table-monitor (MIT licence, (c) 2026 ashfaknawshad),
tablemonitor/people.py and tablemonitor/tables.py. Added here: hand-raise calls from
the learned classifier, call reminders, staff hand-raises ignored, rectangle or polygon
zones in frame fractions, and no shapely dependency.

People
  CUSTOMER  sits: inside a table zone, nearly still, squat (sitting) box, for seat_seconds.
  STAFF     uniform colour, time in a staff-only area, stopping at several tables without
            sitting, or a manual track id. Sticky for the life of the track.

Tables
  EMPTY --(customer seated, or a hand raised in the zone)--> OCCUPIED --(nobody seated
  for empty_seconds)--> EMPTY
  CALL        a non-staff person in the zone raises a hand for raise_seconds
  SERVED      staff stays in the service area (zone grown by service_margin) for
              service_seconds: clears the call and restarts the wait timer
  UNATTENDED  occupied with no service for unattended_minutes, then REMINDER
  RESOLVED    staff arrived while an alert or call was open
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import cv2
import numpy as np

ZONE_GAP_SECONDS = 2.0      # brief step out / box jitter keeps the dwell timer running
APPROACH_SECONDS = 2.0      # lingering this long near a table counts as "stopping" there
SEATED_MAX_ASPECT = 2.4     # sitting boxes are squat (height / width)
FORGET_SECONDS = 60.0


@dataclass
class Rules:
    anchor_y: float = 0.7             # point tested against zones, fraction of box height
    seat_seconds: float = 20.0
    seated_max_speed: float = 0.25    # box-heights per second
    leave_seconds: float = 8.0
    empty_seconds: float = 60.0
    service_margin: float = 0.04      # service area = zone grown by this fraction of frame width
    service_seconds: float = 3.0
    raise_seconds: float = 0.8        # hand must stay up this long to count as a call
    call_reminder_seconds: float = 60.0
    unattended_minutes: float = 5.0
    reminder_minutes: float = 5.0


@dataclass
class StaffRules:
    track_ids: list[int] = field(default_factory=list)
    uniform_hsv_ranges: list = field(default_factory=list)   # e.g. black shirts [[[0,0,0],[180,255,60]]]
    uniform_min_fraction: float = 0.45
    uniform_min_samples: int = 5
    staff_area_seconds: float = 4.0
    tables_visited: int = 3
    visit_window_seconds: float = 300.0


class Zone:
    """A table or staff-area polygon in pixels (built from frame fractions)."""

    def __init__(self, zid, name: str, points_frac, w: int, h: int, margin_frac: float = 0.0):
        self.id, self.name = zid, name
        self.frac = np.asarray(points_frac, np.float32)
        self.poly = (self.frac * np.array([w, h], np.float32)).astype(np.float32)
        self.margin = margin_frac * w

    @staticmethod
    def rect(x, y, w, h):
        return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]

    def contains(self, x: float, y: float) -> bool:
        return cv2.pointPolygonTest(self.poly, (float(x), float(y)), False) >= 0

    def near(self, x: float, y: float) -> bool:
        return cv2.pointPolygonTest(self.poly, (float(x), float(y)), True) >= -self.margin


class Role(Enum):
    UNKNOWN = "unknown"
    CUSTOMER = "customer"
    STAFF = "staff"


@dataclass
class Observation:
    track_id: int
    anchor: tuple[float, float]
    box_height: float
    aspect: float                         # box height / width
    hand_up: bool = False
    uniform_fraction: float | None = None


@dataclass
class Person:
    track_id: int
    last_seen: float
    anchor: tuple[float, float] = (0.0, 0.0)
    box_height: float = 1.0
    speed: float = 0.0
    role: Role = Role.UNKNOWN
    staff_reason: str = ""
    zone: object = None
    zone_since: float = 0.0
    zone_last_in: float = 0.0
    zone_speed_sum: float = 0.0
    zone_aspect_sum: float = 0.0
    zone_samples: int = 0
    seated_table: object = None
    seated_since: float = 0.0
    seated_last_in: float = 0.0
    hand_up: bool = False
    hand_since: float | None = None
    uniform_hits: int = 0
    uniform_samples: int = 0
    staff_area_time: float = 0.0
    near_table: object = None
    near_since: float = 0.0
    stopped_at: dict = field(default_factory=dict)

    @property
    def is_staff(self) -> bool:
        return self.role is Role.STAFF


def uniform_fraction(frame: np.ndarray, xyxy, hsv_ranges) -> float | None:
    """Share of the torso (middle of the box, 20-50% down) matching the uniform colour."""
    if not hsv_ranges:
        return None
    x1, y1, x2, y2 = (int(v) for v in xyxy)
    w, h = x2 - x1, y2 - y1
    H, W = frame.shape[:2]
    tx1, tx2 = max(x1 + w // 4, 0), min(x2 - w // 4, W)
    ty1, ty2 = max(y1 + int(h * 0.2), 0), min(y1 + int(h * 0.5), H)
    if tx2 - tx1 < 3 or ty2 - ty1 < 3:
        return None
    hsv = cv2.cvtColor(frame[ty1:ty2, tx1:tx2], cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], bool)
    for lo, hi in hsv_ranges:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8)) > 0
    return float(mask.mean())


class People:
    def __init__(self, rules: Rules, staff: StaffRules, tables: dict, staff_areas: dict):
        self.r, self.s = rules, staff
        self.tables, self.staff_areas = tables, staff_areas
        self.people: dict[int, Person] = {}

    def update(self, observations: list[Observation], t: float) -> dict[int, Person]:
        for obs in observations:
            p = self.people.get(obs.track_id)
            if p is None:
                p = Person(obs.track_id, last_seen=t, anchor=obs.anchor, box_height=obs.box_height)
                if obs.track_id in self.s.track_ids:
                    self._make_staff(p, "manual")
                self.people[obs.track_id] = p
            self._observe(p, obs, t)
        for tid in list(self.people):
            p = self.people[tid]
            if p.last_seen == t:
                continue
            p.hand_up, p.hand_since = False, None
            if p.seated_table is not None and t - p.seated_last_in > self.r.leave_seconds:
                p.seated_table = None
            if t - p.last_seen > FORGET_SECONDS:
                del self.people[tid]
        return self.people

    def _observe(self, p: Person, obs: Observation, t: float) -> None:
        dt = t - p.last_seen
        if dt > 0:
            dx, dy = obs.anchor[0] - p.anchor[0], obs.anchor[1] - p.anchor[1]
            p.speed = 0.6 * p.speed + 0.4 * ((dx * dx + dy * dy) ** 0.5 / max(obs.box_height, 1.0) / dt)
        p.anchor, p.box_height, p.last_seen = obs.anchor, obs.box_height, t
        x, y = obs.anchor
        step = min(dt, 1.0)

        if obs.hand_up:
            p.hand_since = p.hand_since if p.hand_since is not None else t
        else:
            p.hand_since = None
        p.hand_up = p.hand_since is not None and t - p.hand_since >= self.r.raise_seconds

        if obs.uniform_fraction is not None:
            p.uniform_samples += 1
            p.uniform_hits += obs.uniform_fraction >= self.s.uniform_min_fraction
            if p.uniform_samples >= self.s.uniform_min_samples and p.uniform_hits / p.uniform_samples >= 0.6:
                self._make_staff(p, "uniform")
        if any(a.contains(x, y) for a in self.staff_areas.values()):
            p.staff_area_time += step
            if p.staff_area_time >= self.s.staff_area_seconds:
                self._make_staff(p, "staff area")

        if p.seated_table is not None and self.tables[p.seated_table].contains(x, y):
            current = p.seated_table
        else:
            current = next((tid for tid, z in self.tables.items() if z.contains(x, y)), None)
        if current is not None and current == p.zone:
            p.zone_last_in = t
        elif current is None and p.zone is not None and t - p.zone_last_in <= ZONE_GAP_SECONDS:
            pass
        else:
            p.zone, p.zone_since, p.zone_last_in = current, t, t
            p.zone_speed_sum = p.zone_aspect_sum = 0.0
            p.zone_samples = 0
        if current is not None and current == p.zone:
            p.zone_speed_sum += p.speed
            p.zone_aspect_sum += obs.aspect
            p.zone_samples += 1

        if p.seated_table is not None:
            if current == p.seated_table:
                p.seated_last_in = t
            elif t - p.seated_last_in > self.r.leave_seconds:
                p.seated_table = None
        elif (not p.is_staff and p.zone is not None and current == p.zone
              and t - p.zone_since >= self.r.seat_seconds and p.zone_samples > 0
              and p.zone_speed_sum / p.zone_samples <= self.r.seated_max_speed
              and p.zone_aspect_sum / p.zone_samples <= SEATED_MAX_ASPECT):
            p.seated_table, p.seated_since, p.seated_last_in = p.zone, p.zone_since, t
            if p.role is Role.UNKNOWN:
                p.role = Role.CUSTOMER

        if p.role is Role.UNKNOWN and p.seated_table is None:
            near = next((tid for tid, z in self.tables.items() if z.near(x, y)), None)
            if near != p.near_table:
                p.near_table, p.near_since = near, t
            elif near is not None and t - p.near_since >= APPROACH_SECONDS:
                p.stopped_at[near] = t
            recent = [k for k, v in p.stopped_at.items() if t - v <= self.s.visit_window_seconds]
            if len(recent) >= self.s.tables_visited:
                self._make_staff(p, f"stopped at {len(recent)} tables")

    @staticmethod
    def _make_staff(p: Person, reason: str) -> None:
        if p.role is not Role.STAFF:
            p.role, p.staff_reason, p.seated_table = Role.STAFF, reason, None


class Kind(Enum):
    OCCUPIED = "occupied"
    CALL = "call"
    CALL_REMINDER = "call_reminder"
    SERVED = "served"
    UNATTENDED = "unattended"
    REMINDER = "reminder"
    RESOLVED = "resolved"
    EMPTY = "empty"


ALERT_KINDS = {Kind.CALL, Kind.CALL_REMINDER, Kind.UNATTENDED, Kind.REMINDER, Kind.RESOLVED}


@dataclass
class Event:
    kind: Kind
    table_id: object
    table_name: str
    t: float
    wait_seconds: float = 0.0
    guests: int = 0

    def to_dict(self) -> dict:
        return {"kind": self.kind.value, "table": self.table_id, "name": self.table_name, "t": round(self.t, 1),
                "wait_seconds": round(self.wait_seconds, 1), "guests": self.guests}


@dataclass
class Table:
    zone: Zone
    occupied: bool = False
    occupied_since: float = 0.0
    last_guest_seen: float = 0.0
    last_service: float = 0.0
    guests: int = 0
    calling: bool = False
    call_at: float = 0.0
    last_call_alert: float = 0.0
    alert_active: bool = False
    last_alert: float = 0.0
    occupied_seconds: float = 0.0
    visits: int = 0
    calls: int = 0
    alerts: int = 0
    longest_wait: float = 0.0
    longest_call_wait: float = 0.0
    staff_near: dict = field(default_factory=dict)

    def wait(self, t: float) -> float:
        return t - self.last_service if self.occupied else 0.0

    def status(self, t: float, unattended_s: float) -> str:
        if self.calling:
            return "CALLING"
        if self.occupied and self.wait(t) >= unattended_s:
            return "WAITING"
        return "SEATED" if self.occupied else "FREE"


class Service:
    def __init__(self, tables: dict, rules: Rules):
        self.r = rules
        self.tables = {tid: Table(z) for tid, z in tables.items()}

    def serve(self, tid, t: float) -> list[Event]:
        """Manual 'served' (kitchen board key), same effect as a staff visit."""
        tb = self.tables.get(tid)
        return self._served(tb, t) if tb else []

    def _ev(self, tb: Table, kind: Kind, t: float, wait: float = 0.0) -> Event:
        return Event(kind, tb.zone.id, tb.zone.name, t, wait, tb.guests)

    def _served(self, tb: Table, t: float) -> list[Event]:
        out = []
        tb.visits += 1
        if tb.calling:
            tb.longest_call_wait = max(tb.longest_call_wait, t - tb.call_at)
        if tb.alert_active or tb.calling:
            out.append(self._ev(tb, Kind.RESOLVED, t, max(tb.wait(t), t - tb.call_at if tb.calling else 0)))
        tb.alert_active = tb.calling = False
        out.append(self._ev(tb, Kind.SERVED, t, tb.wait(t)))
        tb.last_service = t
        return out

    def update(self, people: dict[int, Person], t: float) -> list[Event]:
        events: list[Event] = []
        r = self.r
        for tid, tb in self.tables.items():
            seated = [p for p in people.values() if p.seated_table == tid and not p.is_staff]
            tb.guests = len(seated)
            raisers = [p for p in people.values() if p.last_seen == t and p.hand_up and not p.is_staff
                       and (p.seated_table == tid or (p.seated_table is None and tb.zone.contains(*p.anchor)))]

            if seated or raisers:
                tb.last_guest_seen = t
                if not tb.occupied:
                    tb.occupied = True
                    tb.occupied_since = min([p.seated_since for p in seated] or [t])
                    tb.last_service = tb.occupied_since
                    events.append(self._ev(tb, Kind.OCCUPIED, t))
            elif tb.occupied and t - tb.last_guest_seen >= r.empty_seconds:
                tb.occupied_seconds += tb.last_guest_seen - tb.occupied_since
                tb.occupied = tb.calling = tb.alert_active = False
                tb.staff_near.clear()
                events.append(self._ev(tb, Kind.EMPTY, t))
                continue

            # hand-raise calls (guests only: a waiter waving is never a call)
            if raisers and not tb.calling:
                tb.calling, tb.call_at, tb.last_call_alert = True, t, t
                tb.calls += 1
                events.append(self._ev(tb, Kind.CALL, t, tb.wait(t)))
            elif tb.calling and t - tb.last_call_alert >= r.call_reminder_seconds:
                tb.last_call_alert = t
                events.append(self._ev(tb, Kind.CALL_REMINDER, t, t - tb.call_at))

            # staff visits mark the table served automatically
            present = set()
            for p in people.values():
                if p.is_staff and p.last_seen == t and tb.zone.near(*p.anchor):
                    present.add(p.track_id)
                    entry = tb.staff_near.setdefault(p.track_id, [t, False])
                    if tb.occupied and t - entry[0] >= r.service_seconds:
                        if not entry[1]:
                            entry[1] = True
                            events += self._served(tb, t)
                        tb.last_service = t
            for sid in list(tb.staff_near):
                if sid not in present:
                    del tb.staff_near[sid]

            if tb.occupied:
                wait = tb.wait(t)
                tb.longest_wait = max(tb.longest_wait, wait)
                if not tb.alert_active and not tb.calling and wait >= r.unattended_minutes * 60:
                    tb.alert_active, tb.last_alert = True, t
                    tb.alerts += 1
                    events.append(self._ev(tb, Kind.UNATTENDED, t, wait))
                elif tb.alert_active and t - tb.last_alert >= r.reminder_minutes * 60:
                    tb.last_alert = t
                    events.append(self._ev(tb, Kind.REMINDER, t, wait))
        return events

    def summary(self, t: float) -> dict:
        return {str(tid): {"name": tb.zone.name, "state": tb.status(t, self.r.unattended_minutes * 60).lower(),
                           "occupied_seconds": round(tb.occupied_seconds + (t - tb.occupied_since if tb.occupied else 0), 1),
                           "staff_visits": tb.visits, "hand_raise_calls": tb.calls, "unattended_alerts": tb.alerts,
                           "longest_wait_seconds": round(tb.longest_wait, 1),
                           "longest_call_wait_seconds": round(tb.longest_call_wait, 1)}
                for tid, tb in self.tables.items()}
