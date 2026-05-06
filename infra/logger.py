"""Structured JSONL logger. One file per run plus optional console mirror.

Usage:
    log = RunLogger(run_id="abc123", run_dir=Path("data/runs/abc123"))
    log.event("run_start", component="orchestrator", payload={"ticker": "AAPL"})
    log.event("trade_executed", component="executor", agent="warren",
              sim_date="2023-01-09", payload={"side": "BUY", "qty": 10, "price": 150.2})

Every event is one JSON line in events.jsonl. Console mirror is human-readable.
The file handle is kept open and flushed per write so a crash leaves a usable log.
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_LEVEL_MAP = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
}


class RunLogger:
    def __init__(
        self,
        run_id: str,
        run_dir: Path,
        level: str = "INFO",
        console: bool = True,
    ) -> None:
        self.run_id = run_id
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.run_dir / "events.jsonl"
        self._fh = self.events_path.open("a", buffering=1)
        self._level = _LEVEL_MAP.get(level.upper(), logging.INFO)
        self._console = console
        self._counts: dict[str, int] = {}

    def event(
        self,
        event: str,
        component: str,
        level: str = "INFO",
        agent: str | None = None,
        sim_date: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        lvl = _LEVEL_MAP.get(level.upper(), logging.INFO)
        if lvl < self._level:
            return
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "level": level.upper(),
            "component": component,
            "event": event,
            "agent": agent,
            "sim_date": sim_date,
            "payload": payload or {},
        }
        self._fh.write(json.dumps(record, default=str) + "\n")
        self._counts[event] = self._counts.get(event, 0) + 1
        if self._console:
            self._console_print(record)

    def _console_print(self, record: dict[str, Any]) -> None:
        bits = [record["level"], record["component"], record["event"]]
        if record["agent"]:
            bits.append(f"agent={record['agent']}")
        if record["sim_date"]:
            bits.append(f"date={record['sim_date']}")
        line = " | ".join(bits)
        if record["payload"]:
            line += f"  {json.dumps(record['payload'], default=str)}"
        stream = sys.stderr if record["level"] in ("WARNING", "ERROR") else sys.stdout
        print(line, file=stream, flush=True)

    def counts(self) -> dict[str, int]:
        return dict(self._counts)

    def close(self) -> None:
        try:
            self._fh.flush()
            self._fh.close()
        except Exception:
            pass

    def __enter__(self) -> "RunLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc is not None:
            self.event(
                "error",
                component="logger",
                level="ERROR",
                payload={"type": str(exc_type.__name__), "msg": str(exc)},
            )
        self.close()


def new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + _short_uuid()


def _short_uuid() -> str:
    import uuid
    return uuid.uuid4().hex[:8]
