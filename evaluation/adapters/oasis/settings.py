"""Initial reference preset follows upstream eval.py defaults."""
DEFAULTS = {
    'dtype': 'bfloat16', 'attention_backend': 'flash_attention_2',
    'max_pixels': None, 'max_new_tokens': 1024, 'seed': 0,
    'embedding_checkpoint_path': None,
    'frame_cache_policy': 'original_uint8',
    'video_input': {'fps': 2.0, 'chunk_frames': 1, 'preprocessing': 'native'},
    'oasis': {
        'buffer_frames_limit': 32, 'now_window_frames_limit': 16, 'buffer_fps': 1.0,
        'max_frames_per_node': 16, 'tokens_per_frame': 256, 'root_cnt_limit': 4,
        'rag_event_retrieve_limit': 2, 'rag_qa_retrieve_limit': 1,
        'do_sample': True, 'temperature': 0.1, 'top_p': 0.001,
    },
}


def input_requirements(model):
    if model.get('video_input') != DEFAULTS['video_input']:
        raise ValueError('Initial OASIS preset requires native 2 FPS, one-frame updates')
    if type(model['video_input']['chunk_frames']) is not int:
        raise ValueError('OASIS chunk_frames must be an integer')
    return {'sample_fps': 2.0, 'chunk_frames': 1}


def validate(model, protocol):
    input_requirements(model)
    if model.get('frame_cache_policy') not in ('original_uint8', 'native_resized_uint8'):
        raise ValueError('Unsupported OASIS frame_cache_policy')
    for key in ('dtype','attention_backend','max_pixels','max_new_tokens','oasis'):
        if model.get(key) != DEFAULTS[key]:
            raise ValueError(f'Keep the official OASIS reference preset: {key}')
    for key,value in DEFAULTS['oasis'].items():
        if type(model['oasis'][key]) is not type(value):
            raise ValueError(f'Invalid OASIS parameter type: {key}')
    if not isinstance(model.get('embedding_checkpoint_path'),str) or not model['embedding_checkpoint_path']:
        raise ValueError('OASIS requires a local embedding_checkpoint_path')
    if protocol['clock_exposure'] != 'native_event_time':
        raise ValueError('OASIS preserves native event/window clock text')


def native_config(model, Config):
    """Populate the same public configuration fields as official eval.py."""
    cfg = Config()
    cfg.stream.fps = model['video_input']['fps']
    cfg.stream.pace = 0.0
    values = model['oasis']
    for group, keys in (
        ('short_memory', ('buffer_frames_limit','now_window_frames_limit','buffer_fps')),
        ('event_node', ('max_frames_per_node','tokens_per_frame')),
        ('event_forest', ('root_cnt_limit','rag_event_retrieve_limit','rag_qa_retrieve_limit')),
    ):
        for key in keys:
            setattr(getattr(cfg,group),key,values[key])
    cfg.asr.backend = 'none'
    cfg.mllm.model_path = model['checkpoint_path']
    cfg.embedding_model.model_path = model['embedding_checkpoint_path']
    # Preserve official defaults for the shared text-summary generation too.
    for group in (cfg.mllm,cfg.llm):
        group.max_new_tokens = model['max_new_tokens']
        for key in ('do_sample','temperature','top_p'):
            setattr(group,key,values[key])
    return cfg
