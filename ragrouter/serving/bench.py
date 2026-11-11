"""Raw vLLM throughput (P4.2) and the two rates the cost model needs (P0.8)."""
from __future__ import annotations

import asyncio
import time

from ..types import Usage

PROMPT = "Summarise the following text in about 150 words.\n\n" + "The quick brown fox jumps over the lazy dog. " * 150


async def bench(llm, levels=(1, 8, 32, 64), requests_per_client: int = 3) -> dict:
    await llm.chat([{"role": "user", "content": "hi"}], max_tokens=2)  # warm-up

    # Single-request rates for the cost model: long prompt with one output token, then a long output.
    u, t0 = Usage(), time.perf_counter()
    await llm.chat([{"role": "user", "content": "lorem ipsum " * 3000 + "\nReply with: ok"}], usage=u, max_tokens=1)
    prefill = u.prompt / (time.perf_counter() - t0)
    u, t0 = Usage(), time.perf_counter()
    await llm.chat([{"role": "user", "content": "Count from 1 to 400, separated by spaces."}], usage=u, max_tokens=256)
    decode = u.completion / (time.perf_counter() - t0)

    rows = []
    for c in levels:
        usage, t0 = Usage(), time.perf_counter()

        async def client():
            for _ in range(requests_per_client):
                await llm.chat([{"role": "user", "content": PROMPT}], usage=usage, max_tokens=200)

        await asyncio.gather(*(client() for _ in range(c)))
        wall = time.perf_counter() - t0
        rows.append({"parallel_requests": c, "requests_per_s": usage.calls / wall,
                     "prompt_tokens_per_s": usage.prompt / wall, "completion_tokens_per_s": usage.completion / wall})
    return {"cost_model": {"prefill_tps": round(prefill), "decode_tps": round(decode, 1)}, "throughput": rows}
