# HERMES (Qwen2.5-VL)

Follow the upstream installation instructions for Qwen2.5-VL inference. Make one CUDA GPU visible to the evaluator. [HERMES repository](https://github.com/haowei-freesky/HERMES)

In the [HERMES configuration](../../configs/hermes_qwen.json), set `model.upstream_path` to your HERMES checkout and `model.checkpoint_path` to the local [Qwen2.5-VL-7B-Instruct weights](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct).

Use this configuration with the [evaluation command](../../../README.md#2-run-evaluation).
