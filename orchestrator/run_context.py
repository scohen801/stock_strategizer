"""Per-run context: a unique run_id, the directory for run artifacts,
and the RunLogger handle.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from infra.config import Settings
from infra.logger import RunLogger, new_run_id


@dataclass
class RunContext:
    run_id: str
    run_dir: Path
    logger: RunLogger
    settings: Settings

    @classmethod
    def create(cls, settings: Settings) -> "RunContext":
        run_id = new_run_id()
        run_dir = settings.paths.runs_dir / run_id
        logger = RunLogger(
            run_id=run_id,
            run_dir=run_dir,
            level=settings.logging.level,
            console=settings.logging.console,
        )
        ctx = cls(run_id=run_id, run_dir=run_dir, logger=logger, settings=settings)
        logger.event("run_start", component="orchestrator", payload={"run_id": run_id})
        return ctx

    def close(self) -> None:
        self.logger.event(
            "run_end",
            component="orchestrator",
            payload={"event_counts": self.logger.counts()},
        )
        self.logger.close()
