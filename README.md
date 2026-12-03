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

EgoProbe is a benchmark for memory in egocentric streaming video, measuring **how far** back models can remember and **how exact** their recall of a specific event is. Models observe the video in chronological order and receive each question at its designated query time. The benchmark draws on QaEgo4D and EgoLife, with recall intervals ranging from about half a minute to nearly six days.

The release contains **2,366 distinct QA items** and **3,595 evaluation tasks** across two subsets.

- **EgoProbe-Base** contains 1,137 single-turn questions. It tests long-range recall when no related events occur between the target event and the question.
- **EgoProbe-Echo** contains 1,229 single-turn questions and 1,229 paired two-turn dialogues. It tests whether models can recall details of a specific event when similar experiences intervene. Some incorrect options describe details from those related events. In the dialogue, a Yes answer to the first question triggers a follow-up about a detail from the target event.

Every QA item in the release was verified by human annotators.

## Repository structure

```text
EgoProbe/
├── data/                  # Dataset download and source video setup
├── evaluation/
│   ├── adapters/          # Model integrations and setup guides
│   ├── configs/           # Model configurations
│   ├── core/              # Shared evaluation logic
│   ├── data/              # Benchmark loading and media indexing
│   ├── models/            # Created locally during model setup
│   │   ├── repos/         # Model source repositories
│   │   └── weights/       # Model checkpoints
│   ├── run_eval.py        # Run evaluation
│   └── score_results.py   # Score predictions
└── assets/                # Figures used in the README
```

Place model source checkouts under `evaluation/models/repos/` and downloaded checkpoints under `evaluation/models/weights/` using the subdirectory names in your model configuration. If you already have model repositories or weights elsewhere, point your configuration to those paths.

## Evaluation

### 1. Prepare the data

Download the [EgoProbe dataset](https://huggingface.co/datasets/hkkkpang/EgoProbe) and follow the [data setup guide](data/README.md) to prepare the source videos and EgoLife index.

### 2. Run evaluation

For a local model, choose a [model configuration](evaluation/configs/) and set its data and model paths. Run the command below from the repository root, replacing `evaluation/configs/your_model.json` with the path to your configuration.

```bash
python -m evaluation.run_eval --config evaluation/configs/your_model.json
```

`--config` specifies the model, data paths, and tasks. A full run covers both data sources and evaluates Base single-turn, Echo single-turn, and Echo two-turn tasks in one run. Each task has an isolated answer context, even when several tasks share the same video observations. The two turns of a dialogue share that dialogue's history.

**Run a subset.** Pass `--subset base`, `--subset echo`, or `--subset all`. Use `--qa-format single_turn`, `--qa-format multi_turn`, or `--qa-format mixed` for both formats. Omitted flags use the settings in your configuration. The command below runs only Echo's two-turn dialogues.

```bash
python -m evaluation.run_eval --config evaluation/configs/your_model.json \
  --subset echo --qa-format multi_turn --output-dir runs/echo_multi_turn
```

Set `selection.source` to `qaego4d` or `egolife` to restrict the run to one data source. The runner saves `predictions.jsonl` in the configured `output_dir` or the directory passed with `--output-dir`.

Follow the [model setup guide](evaluation/adapters/README.md) to find the instructions for your model.

### 3. Score the results

For local models, pass the run directory specified by `output_dir` to the scoring script.

```bash
python -m evaluation.score_results score --run-dir path/to/run_directory
```

The script writes `scores.json` in that directory with pooled and per-source results for single-turn and two-turn tasks.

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

## Acknowledgments

EgoProbe builds on Ego4D videos and narrations, the corresponding QaEgo4D question-answer annotations, and week-long recordings and annotations from EgoLife. We thank the teams behind these datasets for making their work available to the research community. [Ego4D](https://ego4d-data.org/) · [QaEgo4D](https://github.com/lbaermann/qaego4d#using-the-dataset) · [EgoLife](https://huggingface.co/datasets/lmms-lab/EgoLife)

## Citation

If you find EgoProbe useful for your research, please cite our paper:

```bibtex
@misc{pang2026egoprobe,
  title = {EgoProbe: Benchmarking Long-Range and Exact Memory in Streaming Egocentric Videos},
  author = {Pang, Haokai and Fu, Yuqian and Wang, Yifei and Shen, Yujiao and Qian, Tianwen and Elhoseiny, Mohamed and Fu, Hongbo},
  year = {2026},
  eprint = {2610.17128},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2610.17128}
}
```

## License

The EgoProbe evaluation code is released under the [MIT License](LICENSE).

See the [EgoProbe dataset card](https://huggingface.co/datasets/hkkkpang/EgoProbe) for the benchmark annotations.

Obtain source videos from their original providers and follow the applicable terms for source videos and annotations. [Ego4D access terms](https://ego4d-data.org/docs/start-here/) · [QaEgo4D access terms](https://github.com/lbaermann/qaego4d#using-the-dataset) · [EgoLife dataset card](https://huggingface.co/datasets/lmms-lab/EgoLife)
