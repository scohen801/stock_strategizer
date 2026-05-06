"""Concrete persona agents. Each is a thin LLMAgent subclass that pins the
persona name. The interesting differences live in config/personas/<name>.yaml,
not in code.
"""
from __future__ import annotations

from agents.base import LLMAgent
from infra.llm_client import LLMClient
from infra.logger import RunLogger
from infra.rag import RAGStore


class WarrenAgent(LLMAgent):
    def __init__(self, llm: LLMClient, logger: RunLogger | None = None,
                 rag: RAGStore | None = None) -> None:
        super().__init__("warren", llm=llm, logger=logger, rag=rag)


class CathieAgent(LLMAgent):
    def __init__(self, llm: LLMClient, logger: RunLogger | None = None,
                 rag: RAGStore | None = None) -> None:
        super().__init__("cathie", llm=llm, logger=logger, rag=rag)


class RayAgent(LLMAgent):
    def __init__(self, llm: LLMClient, logger: RunLogger | None = None,
                 rag: RAGStore | None = None) -> None:
        super().__init__("ray", llm=llm, logger=logger, rag=rag)


class JimAgent(LLMAgent):
    def __init__(self, llm: LLMClient, logger: RunLogger | None = None,
                 rag: RAGStore | None = None) -> None:
        super().__init__("jim", llm=llm, logger=logger, rag=rag)


class RedditAgent(LLMAgent):
    def __init__(self, llm: LLMClient, logger: RunLogger | None = None,
                 rag: RAGStore | None = None) -> None:
        super().__init__("reddit", llm=llm, logger=logger, rag=rag)


PERSONA_NAMES = ["warren", "cathie", "ray", "jim", "reddit"]


def build_all_personas(
    llm: LLMClient,
    logger: RunLogger | None = None,
    rag: RAGStore | None = None,
) -> list[LLMAgent]:
    """Convenience: instantiate all 5 personas sharing one LLMClient and RAG store."""
    return [
        WarrenAgent(llm, logger, rag),
        CathieAgent(llm, logger, rag),
        RayAgent(llm, logger, rag),
        JimAgent(llm, logger, rag),
        RedditAgent(llm, logger, rag),
    ]
