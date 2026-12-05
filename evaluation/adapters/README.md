# Model setup

Local evaluation uses PyAV for video decoding. Install it with `python -m pip install av` if needed.

For local models, use the following paths from the repository root.

- `evaluation/models/repos/` holds model source repositories that you clone.
- `evaluation/models/weights/` holds downloaded model checkpoints. Keep each checkpoint in the subdirectory named in its [model configuration](../configs/).

If you already have the source or weights elsewhere, set `model.upstream_path` or `model.checkpoint_path` to the existing local path. Follow your model's README for installation steps, additional checkpoints, or API commands.

| Model type | Setup guides |
| --- | --- |
| Streaming | [StreamForest](streamforest/README.md), [StreamingVLM](streaming_vlm/README.md), [HERMES](hermes_qwen/README.md), [OASIS](oasis/README.md), [EventMemAgent](eventmemagent/README.md) |
| Offline prefix | [Qwen3.5](qwen35/README.md), [InternVL3.5](internvl35/README.md), [LLaVA-OneVision-2](llava_onevision2/README.md), [VideoChat-Flash](videochat_flash/README.md) |
| API | [GPT](gpt/README.md), [Gemini](gemini/README.md) |
