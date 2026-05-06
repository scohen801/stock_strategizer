"""The single chokepoint for all OpenAI calls.

Responsibilities
----------------
1. Map role -> model via config/models.yaml.
2. Cache responses in SQLite, keyed by sha256(model, system, user, schema_json,
   temperature, seed). Same inputs -> same response forever (within the cache).
3. Call OpenAI Structured Outputs (.parse) so responses validate against a
   Pydantic schema before returning.
4. Log every request via the run logger: cache_hit/miss, tokens, cost.
5. Honor settings.dry_run: on a cache miss, raise instead of calling the API.

There is exactly one instance per run. Every other module gets the LLM through
this client - never call openai directly anywhere else.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from infra.config import REPO_ROOT, Settings
from infra.logger import RunLogger


T = TypeVar("T", bound=BaseModel)


# Rough USD per 1M tokens. Used only for footer cost display.
_PRICING: dict[str, dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.15,  "output": 0.60},
    "gpt-4o":      {"input": 2.50,  "output": 10.00},
    "gpt-4o-2024-08-06": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini-2024-07-18": {"input": 0.15, "output": 0.60},
}


_CACHE_SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_cache (
    hash TEXT PRIMARY KEY,
    role TEXT NOT NULL,
    model TEXT NOT NULL,
    schema_name TEXT NOT NULL,
    temperature REAL,
    seed INTEGER,
    system TEXT,
    user TEXT,
    response_json TEXT NOT NULL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,
    cost_usd REAL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_llm_cache_role ON llm_cache(role);
"""


class DryRunCacheMiss(Exception):
    """Raised when dry_run=True and the request is not in cache."""


@dataclass
class _ModelsConfig:
    roles: dict[str, str]
    sampling: dict[str, dict[str, Any]]

    @classmethod
    def load(cls) -> "_ModelsConfig":
        path = REPO_ROOT / "config" / "models.yaml"
        with path.open() as f:
            raw = yaml.safe_load(f)
        return cls(roles=raw["roles"], sampling=raw.get("sampling", {}))


class LLMClient:
    def __init__(
        self,
        settings: Settings,
        logger: RunLogger | None = None,
        cache_path: Path | None = None,
    ) -> None:
        self.settings = settings
        self.logger = logger
        self.models = _ModelsConfig.load()
        self.cache_path = Path(cache_path or settings.paths.cache_dir / "llm.sqlite")
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_CACHE_SCHEMA)
        self._totals = {"calls": 0, "hits": 0, "misses": 0, "cost_usd": 0.0,
                        "prompt_tokens": 0, "completion_tokens": 0}
        self._totals_lock = threading.Lock()
        self._client = None  # lazy
        self._client_lock = threading.Lock()

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.cache_path)

    def _openai(self):
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    from openai import OpenAI
                    if not self.settings.openai_api_key:
                        raise RuntimeError(
                            "No OPENAI_API_KEY found. Set the env var or put it in api.key."
                        )
                    self._client = OpenAI(api_key=self.settings.openai_api_key)
        return self._client

    # -- public API ---------------------------------------------------------

    def structured(
        self,
        role: str,
        system: str,
        user: str,
        schema: type[T],
        *,
        temperature: float | None = None,
        seed: int | None = None,
        agent: str | None = None,
        sim_date: str | None = None,
    ) -> T:
        model = self.models.roles[role]
        sampling = self.models.sampling.get(role, {})
        if temperature is None:
            temperature = sampling.get("temperature", 0.0)
        if seed is None:
            seed = sampling.get("seed")

        schema_json = json.dumps(schema.model_json_schema(), sort_keys=True)
        key = self._hash(model, system, user, schema_json, temperature, seed)

        cached = self._get_cached(key)
        if cached is not None:
            with self._totals_lock:
                self._totals["calls"] += 1
                self._totals["hits"] += 1
            self._log("llm_cache_hit", agent=agent, sim_date=sim_date,
                      payload={"role": role, "model": model, "schema": schema.__name__,
                               "hash": key[:12]})
            return schema.model_validate_json(cached["response_json"])

        if self.settings.dry_run:
            raise DryRunCacheMiss(
                f"dry_run=True but cache miss for role={role} schema={schema.__name__} "
                f"hash={key[:12]}"
            )

        self._log("llm_cache_miss", agent=agent, sim_date=sim_date,
                  payload={"role": role, "model": model, "schema": schema.__name__,
                           "hash": key[:12]})

        t0 = time.time()
        parsed, prompt_tokens, completion_tokens = self._call_api(
            model=model, system=system, user=user, schema=schema,
            temperature=temperature, seed=seed,
        )
        elapsed_ms = int((time.time() - t0) * 1000)

        cost_usd = self._estimate_cost(model, prompt_tokens, completion_tokens)
        with self._totals_lock:
            self._totals["calls"] += 1
            self._totals["misses"] += 1
            self._totals["cost_usd"] += cost_usd
            self._totals["prompt_tokens"] += prompt_tokens
            self._totals["completion_tokens"] += completion_tokens

        self._put_cached(
            hash_=key, role=role, model=model, schema_name=schema.__name__,
            temperature=temperature, seed=seed, system=system, user=user,
            response_json=parsed.model_dump_json(),
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            cost_usd=cost_usd,
        )

        self._log("llm_call_done", agent=agent, sim_date=sim_date,
                  payload={"role": role, "model": model, "schema": schema.__name__,
                           "elapsed_ms": elapsed_ms,
                           "prompt_tokens": prompt_tokens,
                           "completion_tokens": completion_tokens,
                           "cost_usd": round(cost_usd, 6)})
        return parsed

    def tts(self, text: str, voice: str = "alloy") -> bytes:
        """Call OpenAI TTS and return raw MP3 bytes.

        Voice options: alloy, echo, fable, onyx, nova, shimmer.
        Caps at ~4096 chars to avoid TTS timeout; trims at last sentence boundary.
        """
        tts_model = self.models.roles.get("tts", "tts-1")
        MAX_CHARS = 4000
        if len(text) > MAX_CHARS:
            truncated = text[:MAX_CHARS]
            cut = truncated.rfind(". ")
            text = (truncated[: cut + 1] if cut > 0 else truncated) + " [end]"

        client = self._openai()
        response = client.audio.speech.create(
            model=tts_model,
            voice=voice,
            input=text,
        )
        audio_bytes = response.content
        self._log("tts_complete", payload={"chars": len(text), "bytes": len(audio_bytes),
                                            "voice": voice, "model": tts_model})
        return audio_bytes

    def totals(self) -> dict[str, Any]:
        with self._totals_lock:
            return dict(self._totals)

    # -- internals ----------------------------------------------------------

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def _call_api(self, model, system, user, schema, temperature, seed):
        client = self._openai()
        resp = client.beta.chat.completions.parse(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format=schema,
            temperature=temperature,
            seed=seed,
        )
        msg = resp.choices[0].message
        if msg.refusal:
            raise RuntimeError(f"OpenAI refused: {msg.refusal}")
        parsed = msg.parsed
        usage = resp.usage
        return parsed, int(usage.prompt_tokens), int(usage.completion_tokens)

    def _hash(self, model, system, user, schema_json, temperature, seed) -> str:
        h = hashlib.sha256()
        for part in (model, system, user, schema_json,
                     f"{temperature}", f"{seed}"):
            h.update(b"\x00")
            h.update(part.encode("utf-8"))
        return h.hexdigest()

    def _get_cached(self, key: str) -> dict | None:
        with self._conn() as c:
            row = c.execute(
                "SELECT response_json, prompt_tokens, completion_tokens FROM llm_cache WHERE hash=?",
                (key,),
            ).fetchone()
        if not row:
            return None
        return {"response_json": row[0],
                "prompt_tokens": row[1], "completion_tokens": row[2]}

    def _put_cached(self, *, hash_, role, model, schema_name, temperature, seed,
                    system, user, response_json, prompt_tokens, completion_tokens,
                    cost_usd) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO llm_cache(hash, role, model, schema_name, "
                "temperature, seed, system, user, response_json, "
                "prompt_tokens, completion_tokens, total_tokens, cost_usd, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (hash_, role, model, schema_name, temperature, seed,
                 system, user, response_json,
                 prompt_tokens, completion_tokens, prompt_tokens + completion_tokens,
                 cost_usd, datetime.now(timezone.utc).isoformat()),
            )

    def _estimate_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        rates = _PRICING.get(model)
        if rates is None:
            # fall back: try prefix match
            for k, v in _PRICING.items():
                if model.startswith(k.split("-202")[0]):
                    rates = v
                    break
        if rates is None:
            return 0.0
        return (prompt_tokens / 1_000_000) * rates["input"] + \
               (completion_tokens / 1_000_000) * rates["output"]

    def _log(self, event: str, **kwargs) -> None:
        if self.logger:
            self.logger.event(event, component="llm_client", **kwargs)
