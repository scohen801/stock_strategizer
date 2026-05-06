"""Settings loader. Reads config/settings.yaml and resolves the OpenAI API key
from `api.key` (legacy) or the OPENAI_API_KEY env var.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


REPO_ROOT = Path(__file__).resolve().parent.parent


class Paths(BaseModel):
    data_dir: Path
    cache_dir: Path
    runs_dir: Path
    prices_db: Path

    def resolve(self, root: Path) -> "Paths":
        return Paths(
            data_dir=root / self.data_dir,
            cache_dir=root / self.cache_dir,
            runs_dir=root / self.runs_dir,
            prices_db=root / self.prices_db,
        )


class Defaults(BaseModel):
    starting_capital: float
    cadence: str
    default_ticker: str
    default_start: str
    default_end: str
    trading_days_per_year: int


class Execution(BaseModel):
    fill_model: str = "next_open"
    commission_per_trade: float = 0.0
    slippage_bps: float = 0.0


class LoggingCfg(BaseModel):
    level: str = "INFO"
    console: bool = True


class Settings(BaseModel):
    paths: Paths
    defaults: Defaults
    execution: Execution
    dry_run: bool = False
    logging: LoggingCfg = Field(default_factory=LoggingCfg)
    openai_api_key: str | None = None


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f)


def _read_api_key_file(path: Path) -> str | None:
    if not path.exists():
        return None
    text = path.read_text()
    m = re.search(r'OPENAI_API_KEY\s*=\s*"([^"]+)"', text)
    if m:
        return m.group(1)
    m = re.search(r"OPENAI_API_KEY\s*=\s*([^\s\"']+)", text)
    return m.group(1) if m else None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    raw = _load_yaml(REPO_ROOT / "config" / "settings.yaml")
    raw_paths = Paths(**raw["paths"]).resolve(REPO_ROOT)
    api_key = os.environ.get("OPENAI_API_KEY") or _read_api_key_file(REPO_ROOT / "api.key")
    settings = Settings(
        paths=raw_paths,
        defaults=Defaults(**raw["defaults"]),
        execution=Execution(**raw.get("execution", {})),
        dry_run=raw.get("dry_run", False),
        logging=LoggingCfg(**raw.get("logging", {})),
        openai_api_key=api_key,
    )
    for p in (settings.paths.data_dir, settings.paths.cache_dir, settings.paths.runs_dir):
        p.mkdir(parents=True, exist_ok=True)
    return settings
