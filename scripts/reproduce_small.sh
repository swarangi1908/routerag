#!/usr/bin/env bash
# Small-scale target (P8.8): reruns every experiment on the 10 MB slice only, from a fresh clone.
# Needs vLLM and Qdrant running (docker compose up -d qdrant vllm) and the pinned environment.
# Global questions are generated and frozen without the hand review, so results are a
# reproduction check, not the reported numbers.
set -euo pipefail

R=(ragrouter --set data.slices_mb=[10] --set data.reference_slice_mb=10 --set data.update_base_mb=10
   --set paths.data_dir=data_small --set paths.index_dir=indexes_small
   --set paths.results_dir=results_small --set paths.model_dir=models_small
   --set vector.collection_prefix=small)

"${R[@]}" prepare
"${R[@]}" gen-global
"${R[@]}" freeze-global
"${R[@]}" gen-update-questions
"${R[@]}" e1
"${R[@]}" e3
"${R[@]}" train-router
"${R[@]}" integration-test
"${R[@]}" e4
"${R[@]}" e2
"${R[@]}" e5
"${R[@]}" plots
"${R[@]}" gpu-hours
