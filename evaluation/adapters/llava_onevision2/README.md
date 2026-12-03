# LLaVA-OneVision-2

Follow the upstream Transformers setup and download the model weights locally. [LLaVA-OneVision-2 repository](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2) · [8B-Instruct weights](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct)

Set `model.checkpoint_path` to the local weights directory in the [LLaVA-OneVision-2 configuration](../../configs/llava_onevision2.json). This configuration uses `offline_prefix`, so the model receives sampled frames up to each question's query time.

Use this configuration with the [evaluation command](../../../README.md#2-run-evaluation).
