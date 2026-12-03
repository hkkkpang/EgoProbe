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

Prepare the benchmark package and source videos using the [data setup guide](data/README.md).

Run commands from the repository root. Follow the [upstream setup instructions](#local-models) for your model, then install EgoProbe's shared media dependencies.

```bash
python -m pip install "av>=12,<17" "numpy>=1.24,<3"
```

Choose a model configuration, such as [StreamForest for streaming](evaluation/configs/streamforest.json) or [Qwen3.5 for offline prefixes](evaluation/configs/qwen35.json). Set the checkpoint and upstream paths for your installation. Relative paths resolve from the configuration file. For the StreamForest example, download the SigLIP weights listed below and place them in `evaluation/models/weights/siglip-so400m-patch14-384`, or set `model.vision_checkpoint_path` to your local SigLIP directory.

```bash
python -m evaluation.run_eval --config evaluation/configs/streamforest.json --dry-run
python -m evaluation.run_eval --config evaluation/configs/streamforest.json
python -m evaluation.score_results score --run-dir runs/streamforest
```

Dry-run lists the required videos for both sources. A full run requires the source videos, the EgoLife media index, and the model environment.

## Configurations

- Each model has one [full configuration](evaluation/configs/) covering QaEgo4D and EgoLife, including Base single-turn, Echo single-turn, and Echo multi-turn. Set `selection.source` to `qaego4d` or `egolife` for a source-specific run. To try selected questions, copy the configuration within its directory, set `selection.sample_ids`, and choose a separate `output_dir`. The EventMemAgent template uses incremental streaming and requires the [EventMemAgent services](evaluation/adapters/eventmemagent/README.md).
- The templates look for upstream checkouts in `evaluation/models/upstream/` and checkpoints in `evaluation/models/weights/`. Use the run configuration to point to existing installations elsewhere.
- StreamingVLM is the default adapter when a run configuration omits the adapter name. The paper's additional external model setups require their own runnable integrations.

### Local models

| Configuration | Upstream setup | Main checkpoint | Additional resources |
| --- | --- | --- | --- |
| [StreamForest](evaluation/configs/streamforest.json) | [StreamForest](https://github.com/MCG-NJU/StreamForest) | [StreamForest-Qwen2-7B](https://huggingface.co/MCG-NJU/StreamForest-Qwen2-7B) | [SigLIP SO400M patch14-384](https://huggingface.co/google/siglip-so400m-patch14-384) via `model.vision_checkpoint_path` |
| [StreamingVLM](evaluation/configs/streaming_vlm.json) | [StreamingVLM](https://github.com/mit-han-lab/streaming-vlm) | [StreamingVLM](https://huggingface.co/mit-han-lab/StreamingVLM) | — |
| [HERMES](evaluation/configs/hermes_qwen.json) | [HERMES](https://github.com/haowei-freesky/HERMES) | [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | — |
| [OASIS](evaluation/configs/oasis.json) | [OASIS](https://github.com/Solus-sano/OASIS) | [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) via `model.embedding_checkpoint_path` |
| [EventMemAgent](evaluation/configs/eventmemagent.json) | [EventMemAgent](https://github.com/lingcco/EventMemAgent) | [EventMemAgent-8B](https://huggingface.co/lingcco/EventMemAgent-8B) | [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) and [three services](evaluation/adapters/eventmemagent/README.md) |
| [Qwen3.5](evaluation/configs/qwen35.json) | [Qwen3.5 Quickstart](https://huggingface.co/Qwen/Qwen3.5-9B#quickstart) | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | — |
| [InternVL3.5](evaluation/configs/internvl35.json) | [InternVL](https://github.com/OpenGVLab/InternVL) | [InternVL3.5-8B](https://huggingface.co/OpenGVLab/InternVL3_5-8B) | — |
| [LLaVA-OneVision-2](evaluation/configs/llava_onevision2.json) | [LLaVA-OneVision-2](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2) | [LLaVA-OneVision-2-8B-Instruct](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct) | — |
| [VideoChat-Flash](evaluation/configs/videochat_flash.json) | [VideoChat-Flash](https://github.com/OpenGVLab/VideoChat-Flash) | [VideoChat-Flash-Qwen2-7B_res448](https://huggingface.co/OpenGVLab/VideoChat-Flash-Qwen2-7B_res448) | — |

### GPT and Gemini

Install the [shared dependencies](evaluation/core/remote_eval/requirements.txt) in a dedicated environment. Use [gpt.json](evaluation/configs/gpt.json) with `OPENAI_API_KEY` or [gemini.json](evaluation/configs/gemini.json) with `GEMINI_API_KEY`. Run each stage once for both sources.

```bash
python -m evaluation.adapters.gpt prepare --config evaluation/configs/gpt.json
python -m evaluation.adapters.gpt run --config evaluation/configs/gpt.json --allow-api
python -m evaluation.adapters.gpt score --config evaluation/configs/gpt.json

python -m evaluation.adapters.gemini prepare --config evaluation/configs/gemini.json
python -m evaluation.adapters.gemini run --config evaluation/configs/gemini.json --allow-api
python -m evaluation.adapters.gemini score --config evaluation/configs/gemini.json
```

Use `resume --allow-api` to continue an interrupted run.

## Protocol and scoring

The public package uses the published task list for eligibility. The runner projects only the current question and options into each answer. In continuous streaming mode, questions are ordered by time, and each QA uses an isolated answer context. Prefix baselines use only observations available by the query time. A parsed Yes in Echo R1 triggers R2 on the same visual history.

The runner records `run_manifest.json` and `predictions.jsonl`. The scorer uses the run manifest to score the fixed task list against the configured package. A dialogue counts toward end-to-end accuracy when both R1 and R2 are correct. The scorer reports conditional R2 accuracy separately.

For a joint run, `scores.json` reports pooled results by QA format and subset, results for each source under `by_source`, and equal-source averages under `macro` and `macro_by_subset`. Scores stay separate for single-turn and multi-turn QA.

## CPU checks

Install NumPy, Pillow, and PyTorch to run the included CPU tests. The tests create synthetic packages and exercise task selection, dialogue isolation, checkpoint recovery, prefix execution, and scoring. Provider SDK compatibility checks run when their SDKs are installed.

```bash
python -B -m unittest discover -s evaluation/tests -q
```
