# Report inputs that are written, not computed

Templates for the plan's writing tasks. Fill them in as the numbers arrive.

## Compute statement (P0.11) and software versions (P8.9)

Every run folder has an `env.json` with the GPU model and VRAM, CPU cores, RAM, free disk,
package versions and git commit. Copy from the first real run.

> All experiments ran on a single node with one ⟨GPU model, VRAM⟩, ⟨N⟩ CPU cores, ⟨RAM⟩ GB RAM and
> ⟨disk⟩. The GPU served the LLM (⟨model⟩, vLLM ⟨version⟩); embedding, Qdrant, the graph store, the
> API and the load generator ran on CPU. We had ⟨H⟩ GPU-hours over ten weeks⟨, shared with …⟩.

## GPU-hour budget (P0.12)

| Use | Budget (h) | Used (h) | Source |
|---|---|---|---|
| Graph indexing (10, 30, 100 MB) | | | `e1-*/builds.jsonl`, `gpu_s` |
| Router label generation (E3, all splits) | | | `e3-*/answers.jsonl`, sum of `gpu_s` |
| Load tests (E2, E4 online) | | | warm-up + duration × points × repeats |
| Judging and RAGAS | | | |
| E5 | | | `e5-*/updates.jsonl` |
| Reserve | | | |

## Scale gate (P0.13)

`ragrouter scale-gate` after the 10 MB build prints projected hours per slice and the verdict under
the rule in `configs/base.yaml` (`compute.gate_fraction`). Record the output and the ceiling decided.
The projection is linear; if E1's measured growth exponent is above 1, the real cost is higher.

## Limits statement (P0.14, P8.12)

| Scalability dimension | Capped by | Evidence |
|---|---|---|
| Corpus size | GPU-hours for graph indexing | E1 tokens and time per MB; scale-gate projection |
| Client count | one GPU's batching and VRAM | E2 throughput plateau and p99 growth; `bench-llm` |
| Distribution | single node | no distributed claims are made |

## Published results and gap (P0.15, P0.16, P8.11)

| Paper | Datasets | Quality metric and headline number (page) | Indexing cost? | Latency under load? | Per-query routing between architectures? |
|---|---|---|---|---|---|
| [2] Edge et al., GraphRAG | | | | | |
| [3] Guo et al., LightRAG | | | | | |
| [4] Han et al., RAG vs GraphRAG | | | | | |
| [5] Xiang et al., When to use graphs | | | | | |
| [7] Jeong et al., Adaptive-RAG | | | | | |

Gap statement (3–4 sentences, with citations): ⟨…⟩

Comparison with our E3 (P8.11): our numbers come from `e3-*/summary.json` (test split, 95% bootstrap CI).
