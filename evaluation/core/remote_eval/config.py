"""Explicit API configuration, separate from the GPU model config registry."""
import copy
import json
import math
from pathlib import Path

DEFAULTS = {
    'package_path': None, 'output_dir': None, 'media_index_path': None, 'media_roots': {},
    'media_cache_root': None,
    'selection': {'source': 'qaego4d', 'subset': 'all', 'qa_format': 'mixed',
                  'sample_ids': [], 'limit': None, 'allow_provisional': True},
    'protocol': {'mode': 'api_sampled_prefix', 'clock_exposure': 'none'},
    'media': {'num_frames': 128, 'max_side': 448, 'jpeg_quality': 95},
    'model': {'provider': 'openai', 'id': 'gpt-5.6-sol', 'parameters': {},
              'image_detail': 'high', 'media_resolution': 'MEDIA_RESOLUTION_HIGH'},
    'execution': {'mode': 'sync', 'timeout_sec': 600, 'max_requests': 100,
                  'max_request_bytes': 18000000},
    'estimate': {'image_tokens': 236, 'text_tokens': 1000, 'output_tokens': 1024,
                 'r2_rate': 0.6, 'input_per_million': 4.0, 'output_per_million': 20.0},
}


def merge(base, update, path='config'):
    if not isinstance(update, dict):
        raise ValueError(f'{path} must be an object')
    for k, v in update.items():
        if k not in base:
            raise ValueError(f'Unknown {path}.{k}')
        if isinstance(base[k], dict) and k not in ('parameters', 'media_roots'):
            merge(base[k], v, f'{path}.{k}')
        else:
            base[k] = copy.deepcopy(v)


def load(path):
    path = Path(path).resolve()
    c = copy.deepcopy(DEFAULTS)
    merge(c, json.loads(path.read_text()))
    for k in ('package_path', 'output_dir', 'media_index_path', 'media_cache_root'):
        if c[k] is not None:
            c[k] = str((path.parent / Path(c[k]).expanduser()).resolve())
    c['media_roots'] = {k: str((path.parent / Path(v).expanduser()).resolve())
                        for k, v in c['media_roots'].items()}
    validate(c)
    return c


def validate(c):
    if not c['package_path'] or not c['output_dir']:
        raise ValueError('package_path and output_dir are required')
    if c['protocol'] != {'mode': 'api_sampled_prefix', 'clock_exposure': 'none'}:
        raise ValueError('First API protocol uses sampled images without clock text')
    s = c['selection']
    if s['source'] not in ('qaego4d', 'egolife', 'all') or s['subset'] not in ('all', 'clean', 'occurrence'):
        raise ValueError('Unsupported source/subset')
    if s['qa_format'] not in ('mixed', 'single_turn', 'multi_turn'):
        raise ValueError('Unsupported QA format')
    if s['source'] in ('egolife', 'all') and not c['media_index_path']:
        raise ValueError('EgoLife requires a verified media_index_path')
    if type(s['allow_provisional']) is not bool:
        raise ValueError('allow_provisional must be boolean')
    if not isinstance(s['sample_ids'], list) or any(not isinstance(x, str) for x in s['sample_ids']):
        raise ValueError('sample_ids must be strings')
    if len(s['sample_ids']) != len(set(s['sample_ids'])):
        raise ValueError('Duplicate sample IDs')
    if s['limit'] is not None and (type(s['limit']) is not int or s['limit'] < 1):
        raise ValueError('limit must be positive or null')
    m = c['model']
    if m['provider'] not in ('openai', 'gemini') or not isinstance(m['id'], str) or not m['id']:
        raise ValueError('Set provider and model id')
    if any(x in m['id'] for x in ('/', '?', '#')):
        raise ValueError('Use an unqualified official model ID')
    if m['image_detail'] not in ('low', 'high', 'auto', 'original'):
        raise ValueError('Invalid OpenAI image detail')
    if m['media_resolution'] not in ('MEDIA_RESOLUTION_LOW', 'MEDIA_RESOLUTION_MEDIUM', 'MEDIA_RESOLUTION_HIGH'):
        raise ValueError('Invalid Gemini media resolution')
    allowed = ({'max_completion_tokens', 'reasoning_effort', 'temperature', 'top_p', 'seed'}
               if m['provider'] == 'openai' else {'maxOutputTokens', 'thinkingConfig', 'temperature', 'topP', 'seed'})
    if not isinstance(m['parameters'], dict) or set(m['parameters']) - allowed:
        raise ValueError('Unsupported provider parameters; no silent parameter translation')
    token_key = 'max_completion_tokens' if m['provider'] == 'openai' else 'maxOutputTokens'
    if type(m['parameters'].get(token_key)) is not int or m['parameters'][token_key] < 1:
        raise ValueError(f'Explicit positive {token_key} required')
    execution = c['execution']
    if execution['mode'] != 'sync':
        raise ValueError('execution.mode must be sync')
    for k in ('num_frames', 'max_side', 'jpeg_quality'):
        if type(c['media'][k]) is not int or c['media'][k] < 1:
            raise ValueError(f'media.{k} must be a positive integer')
    if c['media']['jpeg_quality'] > 100:
        raise ValueError('media.jpeg_quality must be <=100')
    if type(execution['max_request_bytes']) is not int or execution['max_request_bytes'] < 1:
        raise ValueError('execution.max_request_bytes must be a positive integer')
    limit = execution['max_requests']
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('execution.max_requests must be positive or null')
    for k, v in {**c['estimate'], 'timeout_sec': c['execution']['timeout_sec']}.items():
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
            raise ValueError(f'Invalid numeric value: {k}')
    if not 0 <= c['estimate']['r2_rate'] <= 1 or c['execution']['timeout_sec'] <= 0:
        raise ValueError('Invalid R2 rate/timeout')
    if c['estimate']['image_tokens'] <= 0 or c['estimate']['text_tokens'] <= 0:
        raise ValueError('Positive image and text token estimates required')
