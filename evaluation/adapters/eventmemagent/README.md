# EventMemAgent

The [evaluation configuration](../../configs/eventmemagent.json) uses the paper's
incremental streaming setup for QaEgo4D and EgoLife. The policy uses a 65,536-token
context, `gpu_memory_utilization=0.38`, and `max_num_seqs=1`.

## Set up the models

Follow the [upstream installation instructions](https://github.com/lingcco/EventMemAgent/blob/203e635b4663734716cd509fd47f9131933f3a37/docs/INSTALL.md).
The commands below use the vLLM 0.11.0 flags from the paper runs. Place the upstream
checkout at `evaluation/models/upstream/EventMemAgent` and put `EventMemAgent-8B`
and `Qwen3-Embedding-0.6B` in `evaluation/models/weights/`, using the directory
names in the config.

From the EgoProbe root, set these paths in each service terminal. Adjust them if
you installed the checkout or weights elsewhere.

```bash
export EGOPROBE_ROOT="$(pwd -P)"
export EVENTMEM_UPSTREAM="$EGOPROBE_ROOT/evaluation/models/upstream/EventMemAgent"
export EVENTMEM_WEIGHTS="$EGOPROBE_ROOT/evaluation/models/weights"
```

Download the three service checkpoints used in the paper.

```bash
hf download Qwen/Qwen3-VL-4B-Instruct \
  --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 \
  --local-dir "$EVENTMEM_WEIGHTS/Qwen3-VL-4B-Instruct"
hf download prithivMLmods/DeepSeek-OCR-Latest-BF16.I64 \
  --revision 244823a4cf4089862aab71ce1d4883253ac4b88f \
  --local-dir "$EVENTMEM_WEIGHTS/DeepSeek-OCR-updated"
hf download IDEA-Research/grounding-dino-base \
  --revision 12bdfa3120f3e7ec7b434d90674b3396eccf88eb \
  --local-dir "$EVENTMEM_WEIGHTS/grounding-dino-base"
```

## Start the services

Run each service in its own terminal with the EventMemAgent environment active.
The paper ran the services and policy on one 80 GB GPU. For that layout, start
OCR, detection, and caption in that order and wait for each service to finish loading.

**OCR**

```bash
cd "$EVENTMEM_UPSTREAM"
python "$EGOPROBE_ROOT/evaluation/adapters/eventmemagent/ocr_service.py" \
  --model-path "$EVENTMEM_WEIGHTS/DeepSeek-OCR-updated" \
  --dtype bfloat16 --device cuda --host 127.0.0.1 --port 8089
```

**Detection**

```bash
cd "$EVENTMEM_UPSTREAM"
python -m eventmemagent.services.detection_server \
  --model-path "$EVENTMEM_WEIGHTS/grounding-dino-base" \
  --device cuda --host 127.0.0.1 --port 8090
```

**Captioning**

```bash
python -m vllm.entrypoints.openai.api_server \
  --model "$EVENTMEM_WEIGHTS/Qwen3-VL-4B-Instruct" \
  --served-model-name Qwen3-VL-4B-Instruct --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 1 --max-model-len 98304 --gpu-memory-utilization 0.35 \
  --max-num-seqs 1 --mm-processor-cache-gb 0 \
  --limit-mm-per-prompt '{"image":64,"video":1}'
```

## Connect and run

The default endpoints match the commands above. If you use other hosts or ports,
update these keys under `model.eventmemagent` in the evaluation config.

| Config key | Default endpoint |
| --- | --- |
| `caption_api_base` | `http://127.0.0.1:8000/v1` |
| `ocr_api_url` | `http://127.0.0.1:8089/ocr` |
| `detection_api_url` | `http://127.0.0.1:8090/detect` |

Check that the caption model list includes `Qwen3-VL-4B-Instruct` and that OCR and
detection report `"status":"healthy"`.

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8089/health
curl -fsS http://127.0.0.1:8090/health
```

If your caption server requires authentication, set `MEMORY_API_KEY` in the
evaluation environment. If you deploy other checkpoints, update the three
`*_revision` fields to record the versions actually served. `caption_model` must
match the name returned by `/v1/models`.

With the [benchmark data and media](../../../data/README.md) prepared, run from
the EgoProbe root.

```bash
python -m evaluation.run_eval --config evaluation/configs/eventmemagent.json
```
