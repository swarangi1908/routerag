"""RAGAS faithfulness (P5.2; Es et al. 2024) with a fixed judge model.

Optional: RAGAS brings in langchain and changes its API between releases.
Written for ragas 0.2.x and NOT yet run against a live install.
Needs `pip install -e ".[ragas]"`.
"""
from __future__ import annotations


def faithfulness(rows: list[dict], cfg: dict) -> list[float]:
    """rows: [{question, answer, contexts}] -> faithfulness in [0, 1] per row (NaN if RAGAS fails)."""
    from langchain_openai import ChatOpenAI
    from ragas import EvaluationDataset, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness

    j = {**cfg["llm"], **{k: v for k, v in (cfg.get("judge") or {}).items() if v}}
    llm = LangchainLLMWrapper(ChatOpenAI(base_url=j["base_url"], model=j["model"],
                                         api_key=j.get("api_key", "EMPTY"), temperature=0))
    ds = EvaluationDataset.from_list([{"user_input": r["question"], "response": r["answer"],
                                       "retrieved_contexts": r["contexts"]} for r in rows])
    return [float(x) for x in evaluate(ds, metrics=[Faithfulness(llm=llm)]).to_pandas()["faithfulness"]]
