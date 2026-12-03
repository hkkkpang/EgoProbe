"""Opt-in event-caption resize from upstream memory/preprocess.py.

Keep native online sampling/prompt; do not touch change descriptions, stored
frames, boundary detection, OCR or policy retrieval images. This changes visual
inputs and therefore requires a new experiment/memory state.
"""


def install_caption_policy(builder, policy, progress):
    if policy == 'native':
        return
    if policy != 'official_preprocess_resize':
        raise ValueError(f'Unknown caption input policy: {policy}')
    native = builder._generate_caption

    def generate(frames, start_time, end_time):
        import numpy as np
        from PIL import Image

        if not frames:
            return native(frames, start_time, end_time)
        count = min(builder.caption_sample_frames, len(frames))
        sampled = frames if len(frames) <= count else [
            frames[i] for i in np.linspace(0, len(frames)-1, count, dtype=int)]
        # Match official preprocessing: one common scale, no upscaling/padding.
        scale = min([1.0] + [min(420 / f.width, 360 / f.height) for f in sampled])
        resized = [f.resize((int(f.width * scale), int(f.height * scale)),
                            Image.Resampling.LANCZOS) if scale < 1 else f
                   for f in sampled]
        with progress.phase('event_caption_input', policy=policy,
                            input_sizes=[list(f.size) for f in sampled],
                            output_sizes=[list(f.size) for f in resized]):
            # Already sampled: native receives <= caption_sample_frames and
            # preserves its prompt, generation parameters and error handling.
            return native(resized, start_time, end_time)

    builder._generate_caption = generate
