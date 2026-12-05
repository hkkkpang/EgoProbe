# Prepare EgoProbe data for evaluation

Run the commands below from the repository root with Python 3.10 or newer. A full evaluation uses one benchmark package and locally stored Ego4D and EgoLife videos. You can also evaluate either source on its own.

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

The benchmark uses full Ego4D videos. Each `qaego4d` row in `streams.jsonl` identifies one video by its `source_stream_id`. The default `media_roots.qaego4d_video` is `data/videos/qaego4d_video/`. The evaluator looks for each `<UID>.mp4` directly inside that directory, then under its `v1/full_scale/` subdirectory.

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

This download places the videos under `data/videos/qaego4d_video/v1/full_scale/`, which the default configuration finds automatically.

### EgoLife

Download the `A1_JAKE` videos from DAY1 through DAY7 into `data/videos/egolife_video/`. [EgoLife source dataset](https://huggingface.co/datasets/lmms-lab/EgoLife)

```bash
hf download lmms-lab/EgoLife --repo-type dataset \
  --include 'A1_JAKE/DAY*/*.mp4' \
  --local-dir data/videos/egolife_video
```

Before building the index, check that each official MP4 exists locally and matches its listed size. The check shows up to 20 missing files or size mismatches and saves the expected paths when all files pass.

```bash
python3 - <<'PY'
import json
from fnmatch import fnmatchcase
from pathlib import Path

from huggingface_hub import HfApi

root = Path("data/videos/egolife_video")
inventory = Path("data/indexes/egolife_expected_paths.json")
entries = HfApi().list_repo_tree(
    "lmms-lab/EgoLife", path_in_repo="A1_JAKE", recursive=True, repo_type="dataset"
)
expected = {
    entry.path: entry.size
    for entry in entries
    if fnmatchcase(entry.path, "A1_JAKE/DAY*/*.mp4")
}
if not expected:
    raise SystemExit("The official EgoLife MP4 list is empty.")

problems = []
for name, size in sorted(expected.items()):
    path = root / name
    if not path.is_file():
        problems.append(f"Missing: {name}")
    elif path.stat().st_size != size:
        problems.append(f"Size mismatch: {name}")
if problems:
    print("\n".join(problems[:20]))
    raise SystemExit(f"{len(problems)} files need to be downloaded or repaired.")

inventory.parent.mkdir(parents=True, exist_ok=True)
inventory.write_text(json.dumps(sorted(expected), indent=2) + "\n", encoding="utf-8")
print(f"Verified {len(expected)} MP4 files. Saved {inventory}.")
PY
```

With `ffprobe` on your PATH, build the index using the verified file list.

```bash
python3 -m evaluation.data.egolife_index \
  --video-root data/videos/egolife_video \
  --output data/indexes/egolife_media_index_v1.json \
  --expected-paths data/indexes/egolife_expected_paths.json \
  --overlap-resolutions data/egolife_overlap_resolutions_v1.json
```

The [overlap resolution](egolife_overlap_resolutions_v1.json) keeps the longer of two overlapping DAY4 recordings in the index. Keep both source files for the completeness check. The default `media_index_path` points to the index shown above. You can skip this section for QaEgo4D-only runs.

## 3. Check the evaluation configuration

If you store the benchmark files, videos, or EgoLife index elsewhere, update `package_path`, `media_roots`, and `media_index_path` as needed. Relative paths are resolved from the configuration file. See [Run evaluation](../README.md#2-run-evaluation) for the evaluation commands.
