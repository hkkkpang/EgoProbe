# InternVL3.5

Follow the upstream InternVL setup and download the model weights locally. [InternVL repository](https://github.com/OpenGVLab/InternVL) · [InternVL3.5-8B weights](https://huggingface.co/OpenGVLab/InternVL3_5-8B)

Set `model.checkpoint_path` to the local weights directory in the [InternVL3.5 configuration](../../configs/internvl35.json). This configuration uses `offline_prefix`, so the model receives sampled frames up to each question's query time.

Use this configuration with the [evaluation command](../../../README.md#2-run-evaluation).
