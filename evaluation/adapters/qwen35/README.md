# Qwen3.5

Follow the upstream Transformers setup and download the model weights locally. [Qwen3.5-9B model card](https://huggingface.co/Qwen/Qwen3.5-9B)

Set `model.checkpoint_path` to the local weights directory in the [Qwen3.5 configuration](../../configs/qwen35.json). This configuration uses `offline_prefix`, so the model receives sampled frames up to each question's query time.

Use this configuration with the [evaluation command](../../../README.md#2-run-evaluation).
