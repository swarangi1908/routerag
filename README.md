# rag-router

Code for **Cost-Aware Routing Between Vector RAG and GraphRAG at Scale** (ECE 750, Project
Idea #3), structured to follow the end-to-end implementation plan: two retrieval pipelines
behind one query API, a router that picks between them, a harness that measures quality,
cost and latency, and E1–E5 on top.

## Status

| Part | State |
|---|---|
| Config and run folders, log schema, cost function, scoring, judge, routers and training, load generator, experiment logic E1–E5, plots | Tested offline: `pytest` runs unit tests and the whole study in the mock profile |
| Vector pipeline (Qdrant), graph pipeline (LightRAG), dataset downloads, FastAPI app, HTTP load path, Docker Compose, RAGAS, spaCy entity counter | Written against the libraries' documented APIs but **not yet run**: the build environment had no network, GPU or Docker |

Expect small fixes on first contact with the real services. The likeliest are in
`ragrouter/pipelines/graph/pipeline.py`, where version-sensitive lines are marked `# API:`.
The walking skeleton below is the place to find them.

## Layout

The top-level folders of the plan live inside one installable package, `ragrouter/`.

```
configs/            base.yaml (everything held constant) + e1..e5.yaml + profiles/{toy,mock}.yaml
ragrouter/
  data/             download, sampling, splits, corpus slices, manifests, global questions, update sets
  pipelines/
    chunker.py      shared token-based chunker
    embedder.py     shared BGE-small wrapper
    vector/         Qdrant index build, upsert, retrieve
    graph/          LightRAG setup, resumable index build, incremental insert, snapshot, retrieve
  serving/          vLLM launch script and client, shared generator, query service, FastAPI app
  router/           features, labels, policies, training
  eval/             EM/F1/containment, bootstrap CIs, pairwise judge, RAGAS
  load/             closed- and open-loop load generator, GPU and vLLM collectors
  experiments/      e1.py .. e5.py, train_router.py
  analysis/         plots
  records.py        per-query log schema, validator, cost function
  config.py         layered config, run IDs, environment capture
docs/REPORT_INPUTS.md   templates for the compute, budget, limits and related-work tasks
results/<run_id>/   config.yaml, env.json, raw records, summary.json — never edited by hand
```

## Setup (Phase 0)

```bash
pip install -e ".[dev]" && python -m spacy download en_core_web_sm
pip freeze > requirements.lock            # pin once the skeleton works (P0.4)
docker compose up -d qdrant vllm          # or run them by hand; see docker-compose.yml
pytest                                    # offline; about a minute
```

Then settle the lines marked `DECIDE` in `configs/base.yaml`: model, chunk size, top-k,
LightRAG mode, success threshold, judge model, reference slice, GPU budget.

## Walking skeleton (P0.9)

A 1 MB corpus through both pipelines, the query path and EM/F1:

```bash
ragrouter --profile toy prepare
ragrouter --profile toy e1        # builds both toy indexes
ragrouter --profile toy smoke     # a few questions on both routes, with answers and F1
```

## The study, in order

```bash
ragrouter prepare                 # slices 10/30/100 MB, splits 60/20/20, manifests, update sets, data card
ragrouter gen-global              # candidates -> data/global_candidates.txt; review by hand (P1.10)
ragrouter freeze-global           # add the reviewed questions; workloads are built on first use
ragrouter gen-update-questions    # questions answerable only from the E5 update documents
ragrouter bench-llm               # vLLM throughput; paste the two token rates into cost:

ragrouter e1 --slices 10          # week 3: both indexes at 10 MB (graph built 3 times)
ragrouter scale-gate              # projected hours for 30/100/500 MB against the GPU budget
ragrouter e1 --slices 10,30,100   # grows the graph 10 -> 30 -> 100 MB, cumulative cost per size
                                  # (--resume continues an interrupted graph build)
ragrouter e3                      # both routes, every question, reference slice: H1, H2 and the label table
ragrouter judge-export            # blinded pairs for the hand validation of the judge (P5.5)
ragrouter train-router            # labels; heuristic tuned and learned router selected on validation
ragrouter integration-test        # 50 mixed questions through every policy; all records must be complete (P4.10)
ragrouter e4                      # six policies x two workloads, offline and under load: H3
ragrouter e2                      # 1, 8, 32 clients; three policies
ragrouter e5                      # 10 MB: +1/5/10% incremental against full rebuild
ragrouter plots
ragrouter gpu-hours               # GPU time used so far, for the report appendix (P8.9)
```

`scripts/reproduce_small.sh` reruns all of the above on the 10 MB slice only, in separate
folders: the small-scale target of the reproducibility package (P8.8).

Stretch items are flags or config: `e1 --workers 1,2,4,8`, `e2 --clients 64,128`,
`e2 --open-loop`, `e2 --slice 10`, `e3 --slice 500 --splits test` then `e4 --slice 500`
(the 100 MB router applied to 500 MB), `ragas`. Add 500 to `data.slices_mb` only if the
gate allows. Leave-one-dataset-out results are in every `train-router` summary.

`ragrouter --profile mock <command>` runs any step offline with simulated pipelines.
Mock numbers are invented and only show that the plumbing works.

## How the plan's rules are enforced

- **One generator for both routes.** LightRAG is called with `only_need_context`; its context
  goes through the same prompt, temperature and output cap as the vector route.
- **Every LLM call is counted.** One client wraps the vLLM endpoint. LightRAG's calls are
  tagged extraction, merge or query-keywords; the query-time keyword call appears in each
  log record as `extra_llm_calls` and is included in latency and cost.
- **One log record per request**, validated against the schema on write, from the API and
  from every experiment (`ragrouter validate-log FILE`).
- **Splits.** Train fits the classifiers. Validation tunes the heuristic, picks and
  calibrates the model and sets the threshold. Test is used for E3's tables, the router's
  final report and E4's workloads.
- **Every reported number has a spread**: mean and standard deviation over repeats for
  performance, 95% bootstrap intervals for quality.
- **E5 never touches the main indexes.** It works in scratch copies restored from a snapshot.

## Choices the plan left open

These are mine; each is worth a line in the methodology, and each is easy to change.

1. **Success definition (P6.2).** Short answers: F1 ≥ 0.5 or the gold answer contained in the
   output. Global: the judge did not prefer the other pipeline's answer.
2. **Learned-router threshold.** `auto` picks, on validation, the cheapest threshold whose
   projected F1 stays within 5% of always-graph — the proposal's first success criterion.
3. **Random control.** In E4 it sends the same share to LightRAG as the learned router does
   on that workload, chosen by a hash of the question.
4. **Global quality in E4** is the share of answers the judge did not rank below LightRAG's,
   reported separately from F1 rather than blended into one score.
5. **E4 offline numbers are replayed from E3**, which is exact at temperature 0. Only the
   online phase needs the GPU.
6. **HotpotQA gold documents are the supporting paragraphs.** Its distractor paragraphs go
   into the filler ahead of Wikipedia, as hard negatives.
7. **NQ and HotpotQA samples shrink automatically** until every gold document fits 90% of the
   smallest slice (P1.7). The MultiHop-RAG news corpus is several MB by itself, so expect
   fewer than 1,000 of each at 10 MB; `data_info.json` reports what was kept.
8. **Output cap by question type** (64 tokens factual, 400 global). The type only selects
   the cap and never reaches the router.
9. **Text features ignore casing and the question mark.** NQ is lowercase with no "?", so
   those would identify the dataset. BGE-small is uncased, so the embedding ignores casing too.
10. **LightRAG caches.** The extraction cache is on for resumability; the query cache is off
    so repeated questions under load are never free. Tokens are counted when a call is made
    and stored per batch, so resumed builds report their full cost. Calls made in a batch
    that was killed mid-way are the exception.
11. **Qdrant thresholds are lowered** so HNSW is built and used on the small slices as well.
12. **Cost per query** = tokens converted to estimated GPU-seconds with two measured rates,
    times one dollar rate. Raw tokens are always reported alongside.

## Things to check early

- **Chunk counts.** The vector route counts tokens with BGE's tokenizer and LightRAG with its
  own, so the same size setting gives slightly different chunk counts. Compare after the
  10 MB build (P3.5).
- **Stage tagging** of LightRAG calls is a heuristic on prompt text. Confirm against the
  prompts of the release you pin.
- **spaCy entity counting** takes a few milliseconds, more than the plan's sub-millisecond
  target for features. `router.entity_counter: regex` is faster but sees no entities in
  lowercase questions. Measured routing time is reported in E4 either way.
- **p99 and routing.** When more than about 1% of a workload goes to LightRAG, an unloaded
  system's p99 is LightRAG's latency whatever the policy. A lower p99 for the learned router
  (success criterion 4) has to come from less queueing under load, so pick E4's client count
  where always-graph is near saturation.
- **Load tests over HTTP.** By default the harness calls the query service in-process. Set
  `service.url` to test the FastAPI app; then restart the app yourself between runs.

- **Raw data is not stored.** Datasets are streamed from the Hugging Face Hub, so P1.1's
  "raw files with checksums" is covered only for what `prepare` derives (`data_info.json`
  holds checksums of the slices, question files and update sets). Pin each dataset with
  `revision=` in `data/prepare.py` once it works, so a rerun reads identical data.

## Not in the code

The compute statement, GPU budget, limits statement, published-results table and gap
statement are writing tasks; `docs/REPORT_INPUTS.md` has templates and says which result
files feed them. LightRAG's storage backends at 100 MB (P3.6) are a decision to test:
alternatives go in `graph.init_kwargs`. Microsoft GraphRAG and the 1 GB slice are dropped,
as in the plan.
