# Difference between `staging` and `main`

Compared: `main` at `643a994` ("Updated README") and `staging` at `5c6c38d`
("Close gaps found in plan audit"). `staging` was previously named `plan-audit-fixes`.

`staging` is one commit ahead of `main` and `main` has nothing that `staging` lacks, so the
merge is a fast-forward. The commit closes gaps found when the code was checked task by
task against the implementation plan.

**Totals:** 9 files changed, 217 lines added, 10 removed. Three files are new.
No config, pipeline, router or experiment logic changed.

## Files

| File | Status | + | − | What changed | Plan task |
|---|---|---|---|---|---|
| `ragrouter/data/prepare.py` | modified | 51 | 9 | See "Data preparation" below | P1.1, P1.2, P1.4, P1.6, P1.7 |
| `ragrouter/cli.py` | modified | 49 | 1 | Two new commands: `integration-test`, `gpu-hours` | P4.10, P8.9 |
| `ragrouter/analysis/usage.py` | new | 38 | 0 | Adds up GPU time used from the results folders | P8.9 |
| `scripts/reproduce_small.sh` | new | 25 | 0 | Reruns the whole study on the 10 MB slice | P8.8 |
| `tests/test_core.py` | modified | 18 | 0 | Test for the slice checks | — |
| `tests/test_mock_workflow.py` | modified | 10 | 0 | Runs the two new commands in the mock workflow | — |
| `.gitignore` | new | 10 | 0 | Ignores generated folders; keeps manifests and data card | P1.8, P1.13 |
| `README.md` | modified | 10 | 0 | Documents the new commands, the script, the raw-data caveat | — |
| `ragrouter/records.py` | modified | 6 | 0 | Comment only | P0.7 |

## Behaviour changes

### Data preparation (`ragrouter prepare`)

- **MultiHop-RAG questions with missing evidence are dropped.** On `main`, a question whose
  evidence articles were not all in the news corpus was kept with a partial gold list. On
  `staging` it is dropped and the number dropped is printed.
- **Slices are checked before they are written.** `prepare` now stops with an error unless
  each smaller slice is a strict subset of the next, and every question's gold documents are
  in the smallest slice. On `main` this held by construction but was never verified.
- **Update sets are checked** not to overlap any slice.
- **One question file per dataset** (`questions_nq.jsonl`, `questions_hotpotqa.jsonl`,
  `questions_multihop_rag.jsonl`) is written next to the combined `queries.jsonl`.
- **`data_info.json` gains checksums** (SHA-256) of the question files and update sets, and
  the list of dataset sources. Slice checksums were already in the manifests.

### New commands

- `ragrouter integration-test [--slice MB] [-n N]` sends 50 mixed questions (50/30/20
  single/multi-hop/global, test split) through every policy. It exits with an error unless
  every request returns an answer and one valid log record. Without a trained router it
  tests the static and heuristic policies only.
- `ragrouter gpu-hours` reports indexing time, load-test windows and estimated serving time
  per run, and a total. The total is a lower bound: judge calls, question generation and
  RAGAS are not logged.

### New script

- `scripts/reproduce_small.sh` runs every step on the 10 MB slice only, in separate
  `*_small` folders. It freezes global questions without the hand review, so it is a
  reproduction check and not the source of reported numbers.

### Repository hygiene

- `.gitignore` did not exist on `main`. It ignores `data*/`, `indexes*/`, `models*/` and
  `results*/`, except `data/manifest_*.json`, `data/data_info.json` and `data/DATA_CARD.md`,
  which the plan wants committed.

## Unchanged

Configs, both pipelines, the query service and API, routers and training, scoring, the
judge, the load generator, experiments E1–E5 and plots are identical on both branches.

## Verification

The `staging` files pass all 16 offline tests (unit tests plus the full study in the mock
profile). The parts that need Qdrant, LightRAG, vLLM, dataset downloads or Docker have not
been run on either branch, and neither has `scripts/reproduce_small.sh`.

## Known gap that remains

Raw datasets are streamed from the Hugging Face Hub and not stored, so P1.1's "raw files
with checksums" is only partly met. Pinning each dataset with `revision=` in
`ragrouter/data/prepare.py` would close it.
