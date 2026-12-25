"""Service data tools: answers about the shift from Waiter Call Vision's events log.

Each function is a LangChain tool, so the agent can choose one, fill in its arguments and
call it. The events file is the one the CCTV app writes (output/events.jsonl).
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pandas as pd
from langchain_core.tools import tool

IST = timezone(timedelta(hours=5, minutes=30))
DEFAULT_EVENTS = Path(__file__).resolve().parent.parent / "sample_data" / "shift_events.jsonl"


def load_events(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path or os.getenv("EVENTS_FILE") or DEFAULT_EVENTS)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["kind", "table", "wait_seconds", "guests", "order_taken", "time"])
    df["table"] = df["table"].astype(str)
    df["clock"] = df["time"].map(lambda t: datetime.fromtimestamp(t, IST).strftime("%H:%M"))
    df["wait_min"] = (df["wait_seconds"] / 60).round(1)
    return df


_DF: pd.DataFrame | None = None


def events() -> pd.DataFrame:
    global _DF
    if _DF is None:
        _DF = load_events()
    return _DF


def set_events(df: pd.DataFrame) -> None:
    global _DF
    _DF = df


@tool
def shift_summary() -> str:
    """Totals for the whole shift: tables served, waiting alerts, alerts before the order was taken, hand calls, longest wait."""
    df = events()
    un = df[df.kind == "unattended"]
    longest = df.loc[df.wait_seconds.idxmax()] if len(df) else None
    return json.dumps({
        "groups_seated": int((df.kind == "occupied").sum()),
        "waiting_alerts": int(len(un)),
        "alerts_before_order_taken": int((~un.order_taken.astype(bool)).sum()),
        "hand_raise_calls": int((df.kind == "call").sum()),
        "waiter_visits": int((df.kind == "served").sum()),
        "longest_wait_min": float(longest.wait_min) if longest is not None else 0.0,
        "longest_wait_table": str(longest.table) if longest is not None else None,
        "shift_start": df.clock.min() if len(df) else None, "shift_end": df.clock.max() if len(df) else None,
    })


@tool
def table_report(table: str) -> str:
    """Everything that happened at one table: seatings, alerts, calls, waiter visits and the longest wait. `table` is the table number, e.g. "3"."""
    df = events()
    t = df[df.table == str(table)]
    if t.empty:
        return json.dumps({"table": str(table), "error": "no events for this table"})
    return json.dumps({
        "table": str(table),
        "groups_seated": int((t.kind == "occupied").sum()),
        "max_guests": int(t.guests.max()),
        "waiting_alerts": int((t.kind == "unattended").sum()),
        "alerts_before_order_taken": int(((t.kind == "unattended") & ~t.order_taken.astype(bool)).sum()),
        "hand_raise_calls": int((t.kind == "call").sum()),
        "waiter_visits": int((t.kind == "served").sum()),
        "longest_wait_min": float(t.wait_min.max()),
        "timeline": [f"{r.clock} {r.kind} ({r.wait_min} min)" for r in t.itertuples() if r.kind in ("occupied", "unattended", "call", "resolved", "empty")][:12],
    })


@tool
def longest_waits(n: int = 3) -> str:
    """The n tables whose customers waited longest without a waiter (highest wait first)."""
    df = events()
    w = df.groupby("table").wait_min.max().sort_values(ascending=False).head(int(n))
    return json.dumps([{"table": k, "longest_wait_min": float(v)} for k, v in w.items()])


@tool
def alerts_between(start: str, end: str) -> str:
    """Waiting alerts and hand calls between two clock times (24-hour "HH:MM", India time), e.g. start="20:00", end="21:00"."""
    df = events()
    m = df[(df.clock >= start) & (df.clock <= end) & df.kind.isin(["unattended", "call"])]
    return json.dumps({"start": start, "end": end, "count": int(len(m)),
                       "alerts": [f"{r.clock} table {r.table}: {r.kind}, waited {r.wait_min} min, {r.guests} guests" for r in m.itertuples()][:15]})


TOOLS = [shift_summary, table_report, longest_waits, alerts_between]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
