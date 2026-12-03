# OASIS

Follow the upstream installation instructions and make one BF16-capable CUDA GPU visible to the evaluator. [OASIS repository](https://github.com/Solus-sano/OASIS)

Set the following paths in the [OASIS configuration](../../configs/oasis.json).

- `model.upstream_path` points to the local OASIS checkout.
- `model.checkpoint_path` points to the local [Qwen3-VL-8B-Instruct weights](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct).
- `model.embedding_checkpoint_path` points to the local [Qwen3-Embedding-0.6B weights](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B).

Use this configuration with the [evaluation command](../../../README.md#2-run-evaluation).
