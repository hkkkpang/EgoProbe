# Prepare EgoProbe data for evaluation

Run the commands below from the repository root with Python 3.10 or newer. A full evaluation uses one benchmark package and source videos from both QaEgo4D and EgoLife. You can also evaluate either source on its own.

## 1. Download the benchmark package

Download `questions.jsonl`, `annotations.jsonl`, and `streams.jsonl` into `data/benchmark/`. These three files are sufficient. A `manifest.json` is optional.

```bash
hf download hkkkpang/EgoProbe questions.jsonl annotations.jsonl streams.jsonl \
  --repo-type dataset --local-dir data/benchmark
python3 -m evaluation.data.validate_package data/benchmark
```

The validation command checks the files and prints the task counts. The [Hugging Face data card](https://huggingface.co/datasets/hkkkpang/EgoProbe) describes the three files, their fields, and the Base and Echo tasks.

## 2. Prepare the source videos

### QaEgo4D

The benchmark uses full Ego4D videos. Each `qaego4d` row in `streams.jsonl` identifies one video by its `source_stream_id`. Keep each video named `<UID>.mp4` directly inside the directory configured as `media_roots.qaego4d_video`. The default is `data/videos/qaego4d_video/`.

If you need to download them, obtain Ego4D access, save the required UIDs, and pass the list to the Ego4D CLI. [Ego4D access](https://ego4d-data.org/docs/start-here/) · [Ego4D download CLI](https://ego4d-data.org/docs/CLI/)

```bash
python3 - <<'PY' > data/qaego4d_uids.txt
import json
from pathlib import Path

with Path("data/benchmark/streams.jsonl").open(encoding="utf-8") as source:
    streams = [json.loads(line) for line in source if line.strip()]
uids = {row["source_stream_id"] for row in streams if row["source_dataset"] == "qaego4d"}
print(*sorted(uids), sep="\n")
PY

ego4d --output_directory data/videos/qaego4d_video \
  --datasets full_scale --version v1 --video_uid_file data/qaego4d_uids.txt
```

This download places the videos under `data/videos/qaego4d_video/v1/full_scale/`. If you keep that layout, set `media_roots.qaego4d_video` to `../../data/videos/qaego4d_video/v1/full_scale` in the configuration under `evaluation/configs/`.

### EgoLife

Place the `A1_JAKE` video tree under `data/videos/egolife_video/`, with clips at `A1_JAKE/DAY1/...mp4` through `A1_JAKE/DAY7/...mp4`. Point `media_roots.egolife_video` to the directory that contains `A1_JAKE`. [EgoLife source dataset](https://huggingface.co/datasets/lmms-lab/EgoLife)

With `ffprobe` on your PATH, build the index that maps query times on the participant timeline to local clips.

```bash
python3 -m evaluation.data.egolife_index \
  --video-root data/videos/egolife_video \
  --output data/indexes/egolife_media_index_v1.json \
  --overlap-resolutions data/egolife_overlap_resolutions_v1.json
```

The [overlap resolution](egolife_overlap_resolutions_v1.json) keeps the longer of two overlapping DAY4 recordings in the index. If your copy already excludes the duplicate, omit `--overlap-resolutions`. The default `media_index_path` points to the output shown above. You can skip this step for QaEgo4D-only runs.

## 3. Check the evaluation configuration

Paths in a run configuration are relative to that file. If you store data elsewhere, update `package_path`, `media_roots`, and `media_index_path` as needed. Keep copies of configurations under [`evaluation/configs/`](../evaluation/configs/) so their relative paths still work.

The default configurations select both sources and all three task groups. Set `selection.source` to `qaego4d` or `egolife` to use one source. To try a particular task, set `selection.sample_ids` to a list of IDs from `questions.jsonl`, such as `["echo_0034_st"]` for one QaEgo4D question.

```bash
python3 -m evaluation.run_eval --config evaluation/configs/streamforest.json --dry-run
```

The dry run checks the selected tasks and reports missing media in `missing_video_paths` without loading model weights or decoding video. When the paths resolve, see the [evaluation Quickstart](../README.md#quickstart) for inference and scoring.
