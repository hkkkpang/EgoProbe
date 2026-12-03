# Evaluation inputs

Set up the inputs from the repository root. The model templates use these locations by default.

| Location | Contents |
| --- | --- |
| `data/benchmark/` | The EgoProbe release from Hugging Face. The three required files are `questions.jsonl`, `annotations.jsonl`, and `streams.jsonl`. `manifest.json` is optional. |
| `data/videos/qaego4d_video/` | Full Ego4D videos for QaEgo4D. For each QaEgo4D row in `streams.jsonl`, use `source_stream_id` as the video UID and keep the filename `<UID>.mp4`. |
| `data/videos/egolife_video/` | The EgoLife A1_JAKE video tree. Keep its day and clip paths. |
| `data/indexes/egolife_media_index_v1.json` | Index of the local EgoLife clips on the participant timeline. |

Get the source videos from the Ego4D and EgoLife projects and follow their access instructions. To use a different local layout, set `package_path`, `media_roots`, and, for EgoLife, `media_index_path` in the run configuration. Relative paths are resolved from the configuration file.

For EgoLife, download the participant named in `source_stream_id` and build a local index with `ffprobe` available on your PATH. The index maps the participant clock to the downloaded clips.

```bash
python -m evaluation.data.egolife_index \
  --video-root data/videos/egolife_video \
  --output data/indexes/egolife_media_index_v1.json \
  --overlap-resolutions data/egolife_overlap_resolutions_v1.json
```

The [overlap resolution](egolife_overlap_resolutions_v1.json) keeps the longer of two overlapping DAY4 recordings in the index. If your download already excludes the duplicate, omit `--overlap-resolutions`.

The public package contains the frozen task list for both sources. Each full configuration points to this one package and uses both media directories. Leave `selection.sample_ids` empty to use all applicable tasks, or set it to a list of public IDs for a smaller run. See the [evaluation Quickstart](../README.md#quickstart) for the run and scoring commands.
