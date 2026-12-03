"""Pinned official 7B@448 preset; imports no model dependencies."""
MODEL_ID = 'OpenGVLab/VideoChat-Flash-Qwen2-7B_res448'
REVISION = '5810a3d0458adccb629d58315e194307e1a0b461'
SAMPLING = 'videochat-native-dynamic-fps1-causal-cfr-v1'


def defaults():
    return {'max_pixels': 448*448, 'max_new_tokens': 1024,
        'offline': {'model_id': MODEL_ID, 'revision': REVISION, 'num_frames': 512,
            'backend': 'frames', 'timeline': 'recorded_video_time', 'sampling': SAMPLING,
            'max_input_tokens': 31744, 'thinking': False, 'do_sample': False,
            'temperature': 0.0, 'top_p': 0.1, 'num_beams': 1, 'mm_llm_compress': False}}


def validate(config):
    m, p = config['model'], config['protocol']
    o = m['offline']
    if o['model_id'] != MODEL_ID:
        raise ValueError('Use the VideoChat-Flash model ID supported by this adapter')
    for key,value in {'mode':'offline_prefix','clock_exposure':'native_recorded_time',
        'viewing_start_sec':0,'reset_per_task':False,'sample_fps':None,'chunk_frames':None,
        'tail_policy':'isolated_answer_branch'}.items():
        if p[key] != value: raise ValueError('Incompatible VideoChat-Flash protocol')
    if config['checkpoint']['enabled'] or config.get('checkpoint_dir'):
        raise ValueError('VideoChat-Flash uses completed-result resume only')
    if m['dtype'] != 'bfloat16' or m['attention_backend'] != 'flash_attention_2':
        raise ValueError('Audited native preset requires BF16 and FlashAttention2')
    if type(m['seed']) is not int or m['seed'] < 0: raise ValueError('Invalid seed')
    for k,v in {'backend':'frames','timeline':'recorded_video_time','sampling':SAMPLING,
        'thinking':False,'do_sample':False,'temperature':0.0,'top_p':0.1,
        'num_beams':1,'mm_llm_compress':False}.items():
        if o[k] != v: raise ValueError(f'Unsupported native preset: {k}')
    for k in ('thinking','do_sample','mm_llm_compress'):
        if type(o[k]) is not bool: raise ValueError(f'{k} must be boolean')
    if type(o['num_frames']) is not int or not 64 <= o['num_frames'] <= 512 or o['num_frames'] % 8:
        raise ValueError('Frame cap must be a multiple of 8 between 64 and 512')
    if m['max_pixels'] != 448*448: raise ValueError('Native processor is 448px')
    for value in (o['max_input_tokens'],m['max_new_tokens']):
        if type(value) is not int or value <= 0: raise ValueError('Invalid token budget')
    if o['max_input_tokens']+m['max_new_tokens'] > 32768:
        raise ValueError('Do not exceed the pinned checkpoint context')
