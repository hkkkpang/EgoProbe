"""Model-specific StreamingVLM settings and input scheduling."""
import math

DEFAULTS = {'answer_mode': 'option_logits', 'debug_generation': False, 'max_new_tokens': 8, 'max_pixels': None, 'video_input': {
    'fps': 2.0, 'chunk_duration_sec': 1.0, 'preprocessing': 'native',
    'chunk_policy': 'sampled_frames', 'tail_policy': 'repeat_last_temporal_patch',
}, 'streaming': {
    'window_size': 16, 'text_round': 16, 'text_sink': 512, 'text_sliding_window': 512,
    'pos_mode': 'shrink',
    'observation_max_new_tokens': 20, 'observation_do_sample': True,
    'observation_temperature': 0.9, 'observation_repetition_penalty': 1.05,
}}


def input_requirements(model):
    v = model['video_input']
    if set(v) != set(DEFAULTS['video_input']):
        raise ValueError('Incomplete StreamingVLM video_input settings')
    for key in ('fps', 'chunk_duration_sec'):
        if type(v[key]) not in (int,float) or not math.isfinite(v[key]) or v[key] <= 0:
            raise ValueError(f'Invalid video_input.{key}')
    n = v['fps'] * v['chunk_duration_sec']
    if not math.isfinite(n) or not float(n).is_integer() or n < 2 or int(n) % 2:
        raise ValueError('fps * chunk_duration_sec must be a positive even frame count')
    if (v['preprocessing'] != 'native' or v['chunk_policy'] != 'sampled_frames'
            or v['tail_policy'] != 'repeat_last_temporal_patch'):
        raise ValueError('Unsupported StreamingVLM input policy')
    return {'sample_fps': v['fps'], 'chunk_frames': int(n)}


def validate(model, protocol):
    if model.get('answer_mode') not in ('option_logits', 'free_generation'):
        raise ValueError('Unsupported StreamingVLM answer_mode')
    if type(model.get('debug_generation', False)) is not bool:
        raise ValueError('debug_generation must be boolean')
    input_requirements(model)
    if model.get('max_pixels') is not None:
        raise ValueError('Native preprocessing uses upstream pixel budgets, not model.max_pixels')
    s = model.get('streaming', {})
    if set(s) != set(DEFAULTS['streaming']):
        raise ValueError('StreamingVLM requires the complete streaming settings')
    for key in ('window_size', 'text_round', 'text_sink', 'text_sliding_window', 'observation_max_new_tokens'):
        if type(s[key]) is not int or s[key] < 1:
            raise ValueError(f'StreamingVLM {key} must be a positive integer')
    if s['pos_mode'] not in ('shrink', 'append'):
        raise ValueError('Unsupported native position mode')
    if type(s['observation_do_sample']) is not bool:
        raise ValueError('observation_do_sample must be boolean')
    for key in ('observation_temperature', 'observation_repetition_penalty'):
        if type(s[key]) not in (int, float) or not math.isfinite(s[key]) or s[key] <= 0:
            raise ValueError(f'Invalid {key}')
    if model['attention_backend'] != 'flash_attention_2':
        raise ValueError('StreamingVLM native patch requires flash_attention_2')
    if model['dtype'] not in ('bfloat16','float16'):
        raise ValueError('StreamingVLM flash-attn requires BF16 or FP16')
