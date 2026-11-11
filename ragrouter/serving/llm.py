"""Client for the one shared vLLM server (OpenAI-compatible endpoint).

Every LLM call in the system goes through `LLM.chat`: answer generation,
LightRAG's extraction and keyword calls, question generation and the judge.
Token counts are the server's own `usage` numbers. Attribution is explicit:
pass `usage=` and the call is added to it as well as to the client-wide total.
"""
from __future__ import annotations

import asyncio
import random
import re
import zlib

from ..types import Usage


class LLM:
    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY", temperature: float = 0.0,
                 timeout_s: float = 600.0, seed: int = 0):
        from openai import AsyncOpenAI

        self.model, self.temperature, self.seed = model, temperature, seed
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s)
        self.total = Usage()

    async def chat(self, messages: list[dict], *, usage: Usage | None = None, max_tokens: int = 256,
                   temperature: float | None = None) -> str:
        resp = await self.client.chat.completions.create(
            model=self.model, messages=messages, max_tokens=max_tokens, seed=self.seed,
            temperature=self.temperature if temperature is None else temperature)
        p, c = (resp.usage.prompt_tokens, resp.usage.completion_tokens) if resp.usage else (0, 0)
        self.total.add(p, c)
        if usage is not None:
            usage.add(p, c)
        return resp.choices[0].message.content or ""


def mock_answer(question: str) -> str:
    """The 'gold answer' of a synthetic question: derivable from the question alone."""
    return f"answer {zlib.crc32(question.encode()) % 100000}"


class FakeLLM:
    """Offline stand-in for the mock profile. One 'token' per whitespace word; generation time
    grows with the prompt and is serialised through a small semaphore, like one saturating GPU.
    Answers correctly exactly when the mock pipeline's context carries its 'correct' marker."""

    model = "fake"

    def __init__(self, time_scale: float = 1.0):
        self.total, self.time_scale = Usage(), time_scale
        self._gpu = None

    async def chat(self, messages, *, usage=None, max_tokens=256, temperature=None) -> str:
        prompt = " ".join(m["content"] for m in messages)
        n = len(prompt.split())
        if self.time_scale:
            self._gpu = self._gpu or asyncio.Semaphore(8)
            async with self._gpu:
                await asyncio.sleep(self.time_scale * (0.004 + n * 8e-6) * random.uniform(0.8, 1.3))
        m = re.search(r"Question: (.*)\nAnswer:", prompt)
        if not m:
            out = "fake output"
        elif "[[mock-correct]]" not in prompt:
            out = "unknown"
        elif any(c in m.group(1).lower() for c in ("themes", "trends", "patterns", "common overall")):
            out = "a grounded summary of the main themes"
        else:
            out = mock_answer(m.group(1))
        self.total.add(n, len(out.split()))
        if usage is not None:
            usage.add(n, len(out.split()))
        return out


def build_llm(cfg: dict, section: str = "llm"):
    """section="judge" gives the judge model, falling back to the serving model field by field."""
    if cfg.get("mock"):
        return FakeLLM()
    c = {**cfg["llm"], **{k: v for k, v in (cfg.get(section) or {}).items() if v not in ("", None)}}
    return LLM(c["base_url"], c["model"], c.get("api_key", "EMPTY"), cfg["generation"]["temperature"],
               c.get("timeout_s", 600.0), cfg.get("seed", 0))
