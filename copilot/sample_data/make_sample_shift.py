"""Simulates one dinner shift (19:00-22:00, 8 tables) through the REAL Waiter Call Vision rules
(cctv/service.py) and writes the events it produces to shift_events.jsonl.

The people are simulated (no camera): guests arrive, sit, sometimes raise a hand; a waiter visits
after a random delay, sometimes late. The events are exactly what the CCTV app would log.
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cctv"))
from service import Observation, People, Rules, Service, StaffRules, Zone  # noqa: E402

W, H, DT = 1600, 800, 1.0
START = 1798291800.0  # 2026-12-26 19:00 IST as a Unix time (label only)
rnd = random.Random(7)
tables = {i: Zone(i, str(i), Zone.rect(0.02 + 0.245 * ((i - 1) % 4), 0.05 + 0.5 * ((i - 1) // 4), 0.2, 0.35), W, H, 0.03)
          for i in range(1, 9)}
rules = Rules(unattended_minutes=5, reminder_minutes=5)
staff = StaffRules(track_ids=[900, 901, 902])
people, svc = People(rules, staff, tables, {}), Service(tables, rules)


def centre(t):
    p = tables[t].poly
    return float(p[:, 0].mean()), float(p[:, 1].mean())


# plan: each table gets 1-2 groups during 3 hours
groups, tid = [], 1
for t in tables:
    start = rnd.uniform(0, 1500)
    for _ in range(rnd.choice([1, 2])):
        size = rnd.choice([2, 2, 3, 4, 4, 5, 6])
        stay = rnd.uniform(2400, 4200)
        first_visit = rnd.choice([90, 150, 200, 260, 330, 420, 520, 640])   # seconds until the order is taken
        revisits, v = [], first_visit
        while v < stay - 400:        # waiter checks back every 6-12 minutes
            v += rnd.uniform(360, 720)
            revisits.append(v)
        hand = rnd.random() < 0.5
        groups.append(dict(table=t, start=start, end=start + stay, size=size, visits=[first_visit] + revisits,
                           hand_at=rnd.uniform(1200, stay - 600) if hand else None, ids=list(range(tid, tid + size))))
        tid += size
        start += stay + rnd.uniform(300, 900)

events, t = [], 0.0
while t < 3 * 3600:
    obs = []
    for g in groups:
        if g["start"] <= t < g["end"]:
            cx, cy = centre(g["table"])
            since = t - g["start"]
            for k, pid in enumerate(g["ids"]):
                hand = g["hand_at"] is not None and g["hand_at"] <= since < g["hand_at"] + 6 and k == 0
                obs.append(Observation(pid, (cx - 60 + 25 * k, cy), 120, 1.6, hand))
            for v in g["visits"]:   # waiter 900-902 stands at the table edge for 20 s
                if v <= since < v + 20:
                    obs.append(Observation(900 + g["table"] % 3, (cx, cy + 150), 240, 3.0))
    events += svc.update(people.update(obs, t), t)
    t += DT

out = Path(__file__).with_name("shift_events.jsonl")
with out.open("w") as f:
    for e in events:
        d = e.to_dict()
        d["time"] = START + d.pop("t")
        f.write(json.dumps(d) + "\n")
kinds = {}
for e in events:
    kinds[e.kind.value] = kinds.get(e.kind.value, 0) + 1
print(f"{len(events)} events -> {out.name}: {kinds}")
