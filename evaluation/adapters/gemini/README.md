# Gemini

Prepare the [benchmark data and source videos](../../../data/README.md). Install the [provider dependencies](../../core/remote_eval/requirements.txt) and set `GEMINI_API_KEY` in your environment. Use the [Gemini configuration](../../configs/gemini.json) to set the data paths and output directory.

Run these commands from the repository root.

```bash
python -m evaluation.adapters.gemini prepare --config evaluation/configs/gemini.json
python -m evaluation.adapters.gemini run --config evaluation/configs/gemini.json --allow-api
python -m evaluation.adapters.gemini score --config evaluation/configs/gemini.json
```

The `score` command reads the saved predictions and writes `scores.json` in the configured output directory.
