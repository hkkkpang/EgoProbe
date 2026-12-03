# VideoChat-Flash

Follow the upstream setup and download the model weights locally. [VideoChat-Flash repository](https://github.com/OpenGVLab/VideoChat-Flash) · [Qwen2-7B res448 weights](https://huggingface.co/OpenGVLab/VideoChat-Flash-Qwen2-7B_res448)

In the [VideoChat-Flash configuration](../../configs/videochat_flash.json), set `model.upstream_path` to your local checkout and `model.checkpoint_path` to the local weights directory. This configuration uses `offline_prefix`, so the model receives sampled frames up to each question's query time.

Use this configuration with the [evaluation command](../../../README.md#2-run-evaluation).
