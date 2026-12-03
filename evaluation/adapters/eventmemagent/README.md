# EventMemAgent

Prepare the [benchmark data](../../../data/README.md) and follow the [upstream installation instructions](https://github.com/lingcco/EventMemAgent/blob/203e635b4663734716cd509fd47f9131933f3a37/docs/INSTALL.md). With one CUDA GPU visible, run from the EgoProbe repository root:

```bash
python -m evaluation.adapters.eventmemagent.launch
```

The launcher starts OCR, detection, and captioning, runs the evaluation when they are ready, and stops them on exit. Predictions go to `runs/eventmemagent/` and service logs to `runs/eventmemagent_services/` by default.

The launcher accepts the [same subset flags](../../../README.md#2-run-evaluation) and `--output-dir` as the standard evaluation command.

The [default configuration](../../configs/eventmemagent.json) looks for the upstream checkout in `evaluation/models/upstream/EventMemAgent` and the following checkpoints in `evaluation/models/weights/`.

| Checkpoint | Local directory name |
| --- | --- |
| [EventMemAgent-8B](https://huggingface.co/lingcco/EventMemAgent-8B) | `EventMemAgent-8B` |
| [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | `Qwen3-Embedding-0.6B` |
| [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17) | `Qwen3-VL-4B-Instruct` |
| [DeepSeek-OCR](https://huggingface.co/prithivMLmods/DeepSeek-OCR-Latest-BF16.I64/tree/244823a4cf4089862aab71ce1d4883253ac4b88f) | `DeepSeek-OCR-updated` |
| [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-base/tree/12bdfa3120f3e7ec7b434d90674b3396eccf88eb) | `grounding-dino-base` |
