"""LLM cache correctness — does NOT hit the OpenAI API.

We monkeypatch LLMClient._call_api to return canned responses so these tests
run offline and deterministically.
"""
from pathlib import Path

import pytest
from pydantic import BaseModel

from infra.config import get_settings
from infra.llm_client import DryRunCacheMiss, LLMClient
from sim.schemas import Action, Decision


@pytest.fixture
def client(tmp_path: Path, monkeypatch):
    # Use a fresh cache for every test.
    settings = get_settings()
    # Pretend we have a key (we won't actually call the API).
    object.__setattr__(settings, "openai_api_key", "sk-test")
    object.__setattr__(settings, "dry_run", False)
    c = LLMClient(settings, logger=None, cache_path=tmp_path / "llm.sqlite")
    return c


def _canned_decision() -> Decision:
    return Decision(action=Action.BUY, size=0.5, conviction=0.7,
                    rationale="canned test decision")


def test_first_call_misses_then_hits(client, monkeypatch):
    calls = {"n": 0}

    def fake(*a, **kw):
        calls["n"] += 1
        return _canned_decision(), 100, 20

    monkeypatch.setattr(client, "_call_api", fake)

    out1 = client.structured(role="persona", system="sys", user="u",
                             schema=Decision)
    out2 = client.structured(role="persona", system="sys", user="u",
                             schema=Decision)
    assert calls["n"] == 1                  # second call served from cache
    assert out1.model_dump() == out2.model_dump()
    t = client.totals()
    assert t["calls"] == 2 and t["hits"] == 1 and t["misses"] == 1


def test_user_change_misses(client, monkeypatch):
    calls = {"n": 0}
    monkeypatch.setattr(client, "_call_api",
                        lambda *a, **kw: (calls.__setitem__("n", calls["n"] + 1) or _canned_decision(), 1, 1))
    client.structured(role="persona", system="sys", user="A", schema=Decision)
    client.structured(role="persona", system="sys", user="B", schema=Decision)
    assert calls["n"] == 2


def test_model_swap_misses(client, monkeypatch):
    calls = {"n": 0}
    monkeypatch.setattr(client, "_call_api",
                        lambda *a, **kw: (calls.__setitem__("n", calls["n"] + 1) or _canned_decision(), 1, 1))
    client.structured(role="persona", system="sys", user="u", schema=Decision)
    # Swap the model; same logical request, different cache key.
    client.models.roles["persona"] = "gpt-4o"
    client.structured(role="persona", system="sys", user="u", schema=Decision)
    assert calls["n"] == 2


def test_schema_change_misses(client, monkeypatch):
    class OtherSchema(BaseModel):
        action: Action
        size: float
        conviction: float
        rationale: str
        extra_field: str = "x"

    calls = {"n": 0}

    def fake_call(*, schema, **_kw):
        calls["n"] += 1
        if schema is Decision:
            return _canned_decision(), 1, 1
        return OtherSchema(action=Action.BUY, size=0.1, conviction=0.1,
                           rationale="r"), 1, 1

    monkeypatch.setattr(client, "_call_api", fake_call)

    client.structured(role="persona", system="sys", user="u", schema=Decision)
    client.structured(role="persona", system="sys", user="u", schema=OtherSchema)
    assert calls["n"] == 2


def test_dry_run_raises_on_miss(client, monkeypatch):
    object.__setattr__(client.settings, "dry_run", True)
    with pytest.raises(DryRunCacheMiss):
        client.structured(role="persona", system="sys", user="u", schema=Decision)


def test_dry_run_serves_from_cache(client, monkeypatch):
    monkeypatch.setattr(client, "_call_api",
                        lambda *a, **kw: (_canned_decision(), 1, 1))
    # Warm the cache.
    client.structured(role="persona", system="sys", user="u", schema=Decision)
    # Now flip dry_run; the same request must succeed.
    object.__setattr__(client.settings, "dry_run", True)
    out = client.structured(role="persona", system="sys", user="u", schema=Decision)
    assert out.action == Action.BUY


def test_temperature_change_misses(client, monkeypatch):
    calls = {"n": 0}
    monkeypatch.setattr(client, "_call_api",
                        lambda *a, **kw: (calls.__setitem__("n", calls["n"] + 1) or _canned_decision(), 1, 1))
    client.structured(role="persona", system="sys", user="u", schema=Decision, temperature=0.0)
    client.structured(role="persona", system="sys", user="u", schema=Decision, temperature=0.7)
    assert calls["n"] == 2
