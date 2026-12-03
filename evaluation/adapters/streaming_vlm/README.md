# StreamingVLM

Use the upstream inference requirements for the CUDA environment. This adapter uses Transformers 4.52.4 and FlashAttention 2. [Upstream inference requirements](https://github.com/mit-han-lab/streaming-vlm/blob/main/infer_requirements.txt)

In the [StreamingVLM configuration](../../configs/streaming_vlm.json), set `model.upstream_path` to the [local StreamingVLM checkout](https://github.com/mit-han-lab/streaming-vlm) and `model.checkpoint_path` to the local [StreamingVLM weights](https://huggingface.co/mit-han-lab/StreamingVLM).

Use this configuration with the [evaluation command](../../../README.md#2-run-evaluation).
