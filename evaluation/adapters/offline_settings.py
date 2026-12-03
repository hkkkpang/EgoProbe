"""Model-specific native generation choices, isolated from streaming defaults."""
import copy
import math

MODELS = {
    'videochat_flash': ('OpenGVLab/VideoChat-Flash-Qwen2-7B_res448', '5810a3d0458adccb629d58315e194307e1a0b461'),
    'qwen35': ('Qwen/Qwen3.5-9B', 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'),
    'internvl35': ('OpenGVLab/InternVL3_5-8B', '9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79'),
    'llava_onevision2': ('lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct', '878cde7e04fd962a6082951d8f83083a73fea588'),
}


def defaults(name):
    if name == 'videochat_flash':
        from .videochat_flash.settings import defaults as native_defaults
        return native_defaults()
    repo, revision = MODELS[name]
    return {'max_pixels': 200704, 'max_new_tokens': 8192 if name == 'qwen35' else 1024,
        'offline': {'model_id': repo, 'revision': revision, 'num_frames': 64,
            **({'input_version': 'qwen-per-frame-pixels-v2'} if name == 'qwen35' else {}),
            'backend': 'frames', 'timeline': 'recorded_video_time',
            'sampling': 'recorded-midpoints-previous-pts-v1', 'max_input_tokens': 65536,
            'thinking': name == 'qwen35', 'do_sample': name != 'llava_onevision2',
            'temperature': 1.0 if name == 'qwen35' else None,
            'top_p': 0.95 if name == 'qwen35' else None,
            'top_k': 20 if name == 'qwen35' else None,
            'presence_penalty': 1.5 if name == 'qwen35' else 0.0,
            'internvl_patch_size': 448, 'internvl_max_patches': 1}}


def validate(config):
    if config['model']['adapter'] == 'videochat_flash':
        from .videochat_flash.settings import validate as native_validate
        return native_validate(config)
    m, p = config['model'], config['protocol']
    o = m['offline']
    if m['adapter'] == 'qwen35' and o.get('input_version') != 'qwen-per-frame-pixels-v2':
        raise ValueError('Unsupported Qwen input version; use a fresh output directory for v2')
    clock = 'none' if m['adapter'] == 'internvl35' else 'native_recorded_time'
    if p != {**p, 'mode': 'offline_prefix', 'clock_exposure': clock,
             'viewing_start_sec': 0, 'reset_per_task': False, 'sample_fps': None,
             'chunk_frames': None, 'tail_policy': 'isolated_answer_branch'}:
        raise ValueError('Incompatible offline-prefix protocol')
    if config['checkpoint']['enabled'] or config.get('checkpoint_dir'):
        raise ValueError('Offline uses result-level resume, not memory checkpoints')
    if o['model_id'] != MODELS[m['adapter']][0]:
        raise ValueError('Use the model ID supported by this adapter')
    if o['backend'] != 'frames':
        raise ValueError('Codec is blocked: official whole-file interface has no causal cutoff')
    if o['timeline'] != 'recorded_video_time' or o['sampling'] != 'recorded-midpoints-previous-pts-v1':
        raise ValueError('Unsupported offline sampling/timeline')
    for value in (o['num_frames'], o['max_input_tokens'], m['max_pixels'], m['max_new_tokens']):
        if type(value) is not int or value < 1:
            raise ValueError('Positive integer budgets required')
    if type(m['seed']) is not int or m['seed'] < 0 or m['dtype'] != 'bfloat16':
        raise ValueError('Offline requires nonnegative seed and BF16')
    if m['attention_backend'] not in ('flash_attention_2', 'sdpa', 'eager'):
        raise ValueError('Unsupported attention backend')
    for key in ('thinking', 'do_sample'):
        if type(o[key]) is not bool: raise ValueError(f'{key} must be boolean')
    if m['adapter'] != 'qwen35' and o['thinking']:
        raise ValueError('Thinking currently implemented only for Qwen3.5')
    if m['adapter'] != 'qwen35' and o['presence_penalty'] != 0:
        raise ValueError('Presence penalty currently implemented only for Qwen3.5')
    if (o['internvl_patch_size'], o['internvl_max_patches']) != (448, 1):
        raise ValueError('Initial InternVL video preset is 448px, one patch per frame')
    for key in ('temperature', 'top_p', 'presence_penalty'):
        if key != 'presence_penalty' and o[key] is None: continue
        if type(o[key]) not in (float, int) or not math.isfinite(o[key]):
            raise ValueError('Invalid generation parameter')
    if ((o['temperature'] is not None and o['temperature'] <= 0)
            or (o['top_p'] is not None and not 0 < o['top_p'] <= 1)
            or (o['top_k'] is not None and (type(o['top_k']) is not int or o['top_k'] < 0))):
        raise ValueError('Invalid sampling parameters')


def generation(config):
    o = config['offline']
    g = {'max_new_tokens': config['max_new_tokens'], 'do_sample': o['do_sample'], 'use_cache': True}
    if o['do_sample']:
        g.update({k:o[k] for k in ('temperature','top_p','top_k') if o[k] is not None})
    return copy.deepcopy(g)
