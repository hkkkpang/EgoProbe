# EventMemAgent

## Run with local services

Prepare the [benchmark data and media](../../../data/README.md) and activate the [upstream EventMemAgent environment](https://github.com/lingcco/EventMemAgent/blob/203e635b4663734716cd509fd47f9131933f3a37/docs/INSTALL.md). In the [evaluation configuration](../../configs/eventmemagent.json), set `model.upstream_path`, `model.checkpoint_path`, and `model.embedding_checkpoint_path` to the local checkout, [EventMemAgent-8B weights](https://huggingface.co/lingcco/EventMemAgent-8B), and [Qwen3-Embedding-0.6B weights](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B).

Place the three service checkpoints alongside `EventMemAgent-8B` under `evaluation/models/weights/` by default. The paper ran the policy and services together on one 80 GB GPU with vLLM 0.11.0. Expose one CUDA GPU before running the launcher.

<details>
<summary>Download the service checkpoints</summary>

Run these commands from the EgoProbe repository root.

```bash
hf download Qwen/Qwen3-VL-4B-Instruct \
  --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 \
  --local-dir evaluation/models/weights/Qwen3-VL-4B-Instruct
hf download prithivMLmods/DeepSeek-OCR-Latest-BF16.I64 \
  --revision 244823a4cf4089862aab71ce1d4883253ac4b88f \
  --local-dir evaluation/models/weights/DeepSeek-OCR-updated
hf download IDEA-Research/grounding-dino-base \
  --revision 12bdfa3120f3e7ec7b434d90674b3396eccf88eb \
  --local-dir evaluation/models/weights/grounding-dino-base
```

</details>

From the EgoProbe repository root, run:

```bash
python -m evaluation.adapters.eventmemagent.launch
```

The launcher starts OCR, detection, and captioning, waits for each service to be ready, and runs the evaluation. It stops its own services when the evaluation ends or you interrupt it. Predictions go to the configured `output_dir` (`runs/eventmemagent/` by default), and service logs go to the sibling `runs/eventmemagent_services/` directory.

Use `--config` for a customized evaluation configuration, `--weights-dir` for service checkpoints in a separate directory, or `--resume` to continue an existing run. By default the launcher uses local ports `8089` (OCR), `8090` (detection), and `8000` (captioning). Change the port in the matching service URL below if it is already in use.

## Use existing services

Set the service URLs under `model.eventmemagent` in the evaluation configuration.

| Config key | Default endpoint |
| --- | --- |
| `ocr_api_url` | `http://127.0.0.1:8089/ocr` |
| `detection_api_url` | `http://127.0.0.1:8090/detect` |
| `caption_api_base` | `http://127.0.0.1:8000/v1` |

Set the three `*_revision` fields to the deployed checkpoint versions and match `caption_model` to the served model name. If the caption endpoint requires authentication, set `MEMORY_API_KEY` in the evaluation environment.

```bash
python -m evaluation.run_eval --config evaluation/configs/eventmemagent.json
```

Score either run with the [standard scoring command](../../../README.md#3-score-the-results).
