# StreamForest

Follow the upstream installation instructions and make sure PyAV and NumPy are available in the model environment. [StreamForest repository](https://github.com/MCG-NJU/StreamForest)

Set the following paths in the [StreamForest configuration](../../configs/streamforest.json).

- `model.upstream_path` points to the local StreamForest checkout.
- `model.checkpoint_path` points to the [StreamForest-Qwen2-7B weights](https://huggingface.co/MCG-NJU/StreamForest-Qwen2-7B).
- `model.vision_checkpoint_path` points to the [SigLIP weights](https://huggingface.co/google/siglip-so400m-patch14-384).

Use this configuration with the [evaluation command](../../../README.md#2-run-evaluation).
