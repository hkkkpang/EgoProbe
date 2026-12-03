# GPT

Prepare the [benchmark data and source videos](../../../data/README.md). Install the [provider dependencies](../../core/remote_eval/requirements.txt) and set `OPENAI_API_KEY` in your environment. Use the [GPT configuration](../../configs/gpt.json) to set the data paths and output directory.

Run these commands from the repository root.

```bash
python -m evaluation.adapters.gpt prepare --config evaluation/configs/gpt.json
python -m evaluation.adapters.gpt run --config evaluation/configs/gpt.json --allow-api
python -m evaluation.adapters.gpt score --config evaluation/configs/gpt.json
```

The `score` command reads the saved predictions and writes `scores.json` in the configured output directory.
