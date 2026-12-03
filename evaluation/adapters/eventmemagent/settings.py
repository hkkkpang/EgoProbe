"""Parameters are injected only for EventMemAgent, never other adapters."""
import math

DEFAULTS = {
    'embedding_checkpoint_path': None, 'max_pixels': None, 'attention_backend': 'native',
    'max_new_tokens': 16384,
    'eventmemagent': {
        'memory_construction': 'shared_query_v1',
        'max_assistant_turns': 10, 'temperature': 0.0, 'tensor_parallel_size': 1,
        'gpu_memory_utilization': 0.7, 'max_model_len': 32768,
        'max_num_seqs': 16, 'mm_processor_cache_gb': 0.0,
        'local_service_resources': None,
        'caption_api_base': 'http://localhost:8000/v1',
        'caption_model': 'Qwen3-VL-4B-Instruct',
        'caption_revision': None, 'ocr_revision': None, 'detection_revision': None,
        'ocr_api_url': 'http://localhost:8089/ocr',
        'detection_api_url': 'http://localhost:8090/detect',
        'timeline': 'recorded_video_time'}}


def validate(config):
    m, p = config['model'], config['protocol']
    incremental = m['eventmemagent'].get('memory_construction') == 'incremental_stream_v1'
    expected_mode = 'native_event_memory_stream' if incremental else 'native_event_memory_prefix'
    if (p['mode'] != expected_mode or p['clock_exposure'] != 'native_event_time'
            or p['viewing_start_sec'] != 0 or p['reset_per_task'] is not False
            or p['tail_policy'] != 'isolated_answer_branch'
            or p['sample_fps'] != 1.0 or p['chunk_frames'] is not None):
        raise ValueError('EventMemAgent requires its native prefix protocol')
    if not incremental and (config['checkpoint']['enabled'] or config.get('checkpoint_dir')):
        raise ValueError('EventMemAgent supports result-level resume only')
    if incremental and config['checkpoint']['enabled'] and config['checkpoint']['keep_last'] != 1:
        raise ValueError('EventMemAgent incremental checkpoint keeps one atomic latest state; set keep_last=1')
    if m['attention_backend'] != 'native' or m['dtype'] != 'bfloat16' or m['max_pixels'] is not None:
        raise ValueError('Do not override native EventMemAgent preprocessing/backend')
    if type(m['seed']) is not int or not 0 <= m['seed'] < 2**32:
        raise ValueError('Invalid seed')
    v = m['eventmemagent']
    if v.get('caption_input_policy', 'native') not in ('native', 'official_preprocess_resize'):
        raise ValueError('Unknown EventMemAgent caption_input_policy')
    if v.get('memory_construction') not in ('shared_query_v1', 'incremental_stream_v1'):
        raise ValueError('Unknown EventMemAgent construction policy')
    for k, n in [('max_new_tokens', m['max_new_tokens'])] + [(k,v[k]) for k in ('max_assistant_turns','tensor_parallel_size','max_model_len','max_num_seqs')]:
        if type(n) is not int or n <= 0: raise ValueError(f'Invalid {k}')
    if v['temperature'] != 0.0:
        raise ValueError('First adapter version uses native greedy evaluation')
    if type(v['mm_processor_cache_gb']) not in (int,float) or not math.isfinite(v['mm_processor_cache_gb']) or v['mm_processor_cache_gb'] < 0:
        raise ValueError('Invalid mm_processor_cache_gb')
    n = v['gpu_memory_utilization']
    if type(n) not in (int,float) or not math.isfinite(n) or not 0 < n < 1:
        raise ValueError('Invalid gpu_memory_utilization')
    if v['timeline'] != 'recorded_video_time': raise ValueError('Unsupported timeline')
    from urllib.parse import urlparse
    for k in ('caption_api_base','ocr_api_url','detection_api_url'):
        u = urlparse(v[k])
        if u.scheme not in ('http','https') or not u.netloc or u.username or u.password or u.query:
            raise ValueError(f'Invalid service URL: {k}; credentials belong in environment')
