#!/usr/bin/env bash
# The one LLM server every component shares (P4.1). Keep these flags fixed for all experiments.
# vLLM pins its own torch, so install it in a separate environment:  pip install vllm
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"   # must match llm.model in configs/base.yaml

# LightRAG's extraction prompts are long; its docs recommend a context of about 32k tokens.
# The embedder runs on CPU, so the GPU memory share only needs to leave room for other users.
exec vllm serve "$MODEL" \
  --port 8000 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --seed 0
