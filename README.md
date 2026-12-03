# EgoProbe: Benchmarking Long-Range and Exact Memory in Streaming Egocentric Videos

<p align="center">
  <strong>Haokai Pang</strong><sup>1*</sup>,
  <strong>Yuqian Fu</strong><sup>2*&dagger;</sup>,
  <strong>Yifei Wang</strong><sup>3</sup>,
  <strong>Yujiao Shen</strong><sup>4</sup>,
  <strong>Tianwen Qian</strong><sup>3</sup>,
  <strong>Mohamed Elhoseiny</strong><sup>2</sup>,
  <strong>Hongbo Fu</strong><sup>1</sup>
</p>

<p align="center">
  <sup>1</sup> HKUST &nbsp;&middot;&nbsp;
  <sup>2</sup> KAUST &nbsp;&middot;&nbsp;
  <sup>3</sup> ECNU &nbsp;&middot;&nbsp;
  <sup>4</sup> NTU
</p>

<p align="center">
  <sub><sup>*</sup> Equal contribution. &nbsp; <sup>&dagger;</sup> Corresponding author.</sub>
</p>

Paper · Project Page · Dataset

![EgoProbe teaser showing a target event, similar intervening events, and the Base and Echo tasks](assets/teaser.png)

## Overview

EgoProbe is a benchmark for memory in egocentric streaming video, measuring **how far** back models can remember and **how exact** their recall of a specific event is.

- **EgoProbe-Base** measures long-range recall when no related events occur between the target event and the question.
- **EgoProbe-Echo** measures whether models can recall the details of the target event when similar experiences intervene. Its answer choices include details from related events. In the two-turn setting, the first question asks whether the event happened. A Yes answer triggers a follow-up about a detail from the target event.

## Quickstart

Run the commands below from the repository root.

### 1. Prepare the data

Download the benchmark annotations from Hugging Face.

```bash
hf download hkkkpang/EgoProbe questions.jsonl annotations.jsonl streams.jsonl \
  --repo-type dataset --local-dir data/benchmark
```

For a full evaluation, prepare the full-length Ego4D videos referenced by QaEgo4D and the `A1_JAKE` video tree from EgoLife. The [data setup guide](data/README.md) shows where to put the videos and how to build the EgoLife media index. If you already have the videos, point `media_roots` in your configuration to your local copies.

### 2. Run evaluation

**Local models.** Choose a [model configuration](evaluation/configs/) and follow the model's upstream installation instructions. EgoProbe's local runner uses PyAV and NumPy for video input.

For [StreamForest](https://github.com/MCG-NJU/StreamForest), set `model.upstream_path`, `model.checkpoint_path`, and `model.vision_checkpoint_path` to your local checkout, [model weights](https://huggingface.co/MCG-NJU/StreamForest-Qwen2-7B), and [SigLIP weights](https://huggingface.co/google/siglip-so400m-patch14-384), respectively. If you choose EventMemAgent, follow its [service setup](evaluation/adapters/eventmemagent/README.md).

```bash
python -m evaluation.run_eval --config evaluation/configs/streamforest.json
```

The default configuration evaluates QaEgo4D and EgoLife together, covering Base single-turn, Echo single-turn, and Echo two-turn tasks. The StreamForest example writes predictions to `runs/streamforest/predictions.jsonl`. To evaluate one source, set `selection.source` to `qaego4d` or `egolife`.

**GPT and Gemini.** Install the [provider dependencies](evaluation/core/remote_eval/requirements.txt). Use [gpt.json](evaluation/configs/gpt.json) with `OPENAI_API_KEY` or [gemini.json](evaluation/configs/gemini.json) with `GEMINI_API_KEY`. The example runs GPT. For Gemini, replace `gpt` with `gemini` in the module and config names.

```bash
python -m evaluation.adapters.gpt prepare --config evaluation/configs/gpt.json
python -m evaluation.adapters.gpt run --config evaluation/configs/gpt.json --allow-api
```

### 3. Score the results

For local models, pass the run directory to the scoring script.

```bash
python -m evaluation.score_results score --run-dir runs/streamforest
```

The script writes `runs/streamforest/scores.json` with pooled and per-source results for single-turn and two-turn tasks.

For GPT or Gemini, use the same provider module and configuration as in step 2. The scorer reads the saved predictions from the run directory specified in the configuration.

```bash
python -m evaluation.adapters.gpt score --config evaluation/configs/gpt.json
```

## Add a new model

If your model is supported by an existing adapter, copy its configuration in `evaluation/configs/`, update the model paths, and choose a new `output_dir`.

1. **Implement an adapter** in `evaluation/adapters/<name>/adapter.py`. Use [StreamForest](evaluation/adapters/streamforest/adapter.py) as a reference for a model that updates its memory as frames arrive, or [InternVL3.5](evaluation/adapters/internvl35/adapter.py) for a model that receives frames from the video prefix up to the query time. To evaluate Echo dialogues, support both turns and isolate the answer state for each independent task.
2. **Register the adapter** in [`evaluation/adapters/factory.py`](evaluation/adapters/factory.py). For an offline-prefix model, also add its settings and validation in [`evaluation/adapters/offline_settings.py`](evaluation/adapters/offline_settings.py) and [`evaluation/core/config.py`](evaluation/core/config.py).
3. **Add a configuration** at `evaluation/configs/<name>.json`. Set `model.adapter` to the registered name and specify the model paths and output directory. Keep `checkpoint.enabled` set to `false` unless the adapter supports saving and restoring stream state.

For example, with `evaluation/configs/my_model.json` and `output_dir` set to `../../runs/my_model`:

```bash
python -m evaluation.run_eval --config evaluation/configs/my_model.json
python -m evaluation.score_results score --run-dir runs/my_model
```
