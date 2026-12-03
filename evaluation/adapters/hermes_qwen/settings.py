"""Native loader defaults and explicit benchmark input scheduling."""
import math

DEFAULTS = {
    'dtype': 'float16', 'attention_backend': 'native', 'max_pixels': None,
    'max_new_tokens': 16, 'seed': 2024,
    'video_input': {'fps': 1.0, 'chunk_frames': 16, 'preprocessing': 'native'},
    'hermes': {'kv_size': 6000, 'streaming': True,
               'temperature': 0.0, 'repetition_penalty': 1.1},
}


def input_requirements(model):
    v = model['video_input']
    if set(v) != set(DEFAULTS['video_input']):
        raise ValueError('Incomplete HERMES video_input settings')
    if type(v['fps']) not in (int, float) or not math.isfinite(v['fps']) or v['fps'] <= 0:
        raise ValueError('Invalid HERMES fps')
    if type(v['chunk_frames']) is not int or v['chunk_frames'] != 16:
        raise ValueError('Initial HERMES adapter retains official 16-frame chunk cadence')
    if v['preprocessing'] != 'native':
        raise ValueError('HERMES requires native processor preprocessing')
    return {'sample_fps': v['fps'], 'chunk_frames': v['chunk_frames']}


def validate(model, protocol):
    input_requirements(model)
    h = model.get('hermes', {})
    if set(h) != set(DEFAULTS['hermes']):
        raise ValueError('Incomplete HERMES settings')
    if type(h['kv_size']) is not int or h['kv_size'] < 1:
        raise ValueError('HERMES kv_size must be positive')
    if h['streaming'] is not True:
        raise ValueError('HERMES requires streaming=True for native position handling')
    if type(h['temperature']) not in (int,float) or h['temperature'] != 0:
        raise ValueError('Initial HERMES MCQ uses native greedy generation')
    if type(h['repetition_penalty']) not in (int,float) or h['repetition_penalty'] != 1.1:
        raise ValueError('Keep native HERMES repetition_penalty=1.1')
    if model['dtype'] != 'float16' or model['attention_backend'] != 'native':
        raise ValueError('Official HERMES loader uses FP16 and selects its own attention backend')
    if model['max_pixels'] is not None:
        raise ValueError('HERMES uses native processor pixels, not model.max_pixels')
    if model['max_new_tokens'] != 16:
        raise ValueError('Initial HERMES adapter uses official MCQ max_new_tokens=16')
    if protocol['clock_exposure'] != 'none':
        raise ValueError('HERMES has native sampled-frame positions but no clock text')
