"""The shared generator (P4.3): one prompt template and one set of generation
settings for both routes, so any quality or latency gap comes from retrieval.

The instruction asks for short answers because EM and F1 compare against gold
answers of a few words: a correct paragraph would score as wrong.
"""
from __future__ import annotations

from ..types import Usage

SYSTEM = (
    "Answer the question using only the provided context. "
    "If the question asks for a fact, reply with just the answer -- a name, date, number, "
    "yes or no -- in a few words, with no explanation. "
    "If the question asks about themes or patterns across many documents, reply with a concise summary. "
    "If the context does not contain the answer, reply: unknown"
)


def build_messages(question: str, contexts: list[str], max_context_chars: int) -> tuple[list[dict], int]:
    """(messages, context characters used). The cap keeps the prompt inside the model's
    window whatever the route returned (P3.12)."""
    parts, used = [], 0
    for i, c in enumerate(contexts, 1):
        c = c[: max_context_chars - used]
        if not c:
            break
        parts.append(f"[{i}] {c}")
        used += len(c)
    user = "Context:\n" + "\n\n".join(parts) + f"\n\nQuestion: {question}\nAnswer:"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], used


class Generator:
    def __init__(self, llm, cfg: dict):
        g = cfg["generation"]
        self.llm, self.max_context_chars, self.max_tokens = llm, g["max_context_chars"], g["max_tokens"]

    async def generate(self, question: str, contexts: list[str], qtype: str | None = None):
        """Returns (answer, usage, context_chars). `qtype` only selects the output-length cap."""
        messages, used = build_messages(question, contexts, self.max_context_chars)
        usage = Usage()
        text = await self.llm.chat(messages, usage=usage,
                                   max_tokens=self.max_tokens.get(qtype, self.max_tokens["default"]))
        return text.strip(), usage, used
