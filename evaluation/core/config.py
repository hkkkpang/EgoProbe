"""Explicit, fail-closed configuration; heavyweight dependencies stay optional."""
import copy
import json
import math
from pathlib import Path


_SUBSET_NAMES = {'all': 'all', 'base': 'clean', 'echo': 'occurrence'}
_QA_FORMATS = ('single_turn', 'multi_turn', 'mixed')

DEFAULTS = {
    'package_path': None,
    'output_dir': None,
    'checkpoint_dir': None,
    'media_index_path': None,
    'media_roots': {},
    'checkpoint': {'enabled': False, 'interval_sec': 1800, 'keep_last': 2,
                   'keep_final_for_audit': False, 'stop_after_sec': None},
    'selection': {'source': 'qaego4d', 'subset': 'occurrence',
                  'qa_format': 'single_turn', 'sample_ids': [], 'limit': None,
                  'allow_provisional': True},
    'protocol': {'viewing_start_sec': 0, 'sample_fps': 1.0, 'chunk_frames': 2,
                 'reset_per_task': False, 'clock_exposure': 'none',
                 'mode': 'strict_online_logical', 'tail_policy': 'isolated_answer_branch'},
    'model': {'adapter': 'streaming_vlm', 'upstream_path': None,
              'checkpoint_path': None, 'device': 'cuda:0', 'dtype': 'bfloat16',
              'attention_backend': 'flash_attention_2', 'max_pixels': 200704,
              'max_new_tokens': 1, 'seed': 0},
}


def _merge(base, incoming, path='config'):
    if not isinstance(incoming, dict):
        raise ValueError(f'{path} must be an object')
    for key, value in incoming.items():
        if key not in base:
            raise ValueError(f'Unknown {path}.{key}')
        if isinstance(base[key], dict) and key != 'media_roots':
            _merge(base[key], value, f'{path}.{key}')
        else:
            base[key] = copy.deepcopy(value)


def load_config(path):
    path = Path(path).resolve()
    config = copy.deepcopy(DEFAULTS)
    incoming = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(incoming, dict):
        raise ValueError('config must be an object')
    selected_model = incoming.get('model', {})
    selected_adapter = selected_model.get('adapter', DEFAULTS['model']['adapter']) if isinstance(selected_model, dict) else None
    from evaluation.adapters.offline_settings import MODELS as offline_models, defaults as offline_defaults
    if selected_adapter in offline_models:
        name = selected_adapter
        config['model'].update(offline_defaults(name))
        config['protocol'].update(mode='offline_prefix', sample_fps=None, chunk_frames=None,
            clock_exposure='none' if name == 'internvl35' else 'native_recorded_time')
    if selected_adapter == 'eventmemagent':
        from evaluation.adapters.eventmemagent.settings import DEFAULTS as event_defaults
        config['model'].update(copy.deepcopy(event_defaults))
        # Optional opt-in: preserve the exact effective config of legacy runs.
        if 'caption_input_policy' in selected_model.get('eventmemagent', {}):
            config['model']['eventmemagent']['caption_input_policy'] = 'native'
        config['protocol'].update(mode='native_event_memory_prefix', clock_exposure='native_event_time',
                                  sample_fps=1.0, chunk_frames=None)
    if selected_adapter == 'streamforest':
        from evaluation.adapters.streamforest.settings import DEFAULTS as streamforest_defaults
        config['model'].update(copy.deepcopy(streamforest_defaults))
    if selected_adapter == 'oasis':
        from evaluation.adapters.oasis.settings import DEFAULTS as oasis_defaults
        config['model'].update(copy.deepcopy(oasis_defaults))
        config['protocol']['clock_exposure'] = 'native_event_time'
    if selected_adapter == 'hermes_qwen':
        from evaluation.adapters.hermes_qwen.settings import DEFAULTS as hermes_defaults
        config['model'].update(copy.deepcopy(hermes_defaults))
    if selected_adapter == 'streaming_vlm':
        from evaluation.adapters.streaming_vlm.settings import DEFAULTS as streaming_defaults
        config['model'].update(copy.deepcopy(streaming_defaults))
        config['protocol']['clock_exposure'] = 'native_chunk_time'
    _merge(config, incoming)
    if config['model']['adapter'] in ('streaming_vlm', 'hermes_qwen', 'oasis', 'streamforest'):
        if any(k in incoming.get('protocol', {}) for k in ('sample_fps', 'chunk_frames')):
            raise ValueError('Set model sampling in model.video_input, not protocol')
        from evaluation.adapters.factory import adapter_class
        config['protocol'].update(adapter_class(config['model']['adapter']).video_input_requirements(
            config['model'], config['protocol']))
    # Relative deployment paths resolve against the config file, never cwd.
    deployment_paths = [(config, 'package_path'), (config, 'output_dir'), (config, 'checkpoint_dir'), (config, 'media_index_path'),
                        (config['model'], 'upstream_path'), (config['model'], 'checkpoint_path')]
    if config['model']['adapter'] == 'oasis':
        deployment_paths.append((config['model'], 'embedding_checkpoint_path'))
    if config['model']['adapter'] == 'eventmemagent':
        deployment_paths.append((config['model'], 'embedding_checkpoint_path'))
    if config['model']['adapter'] == 'streamforest':
        deployment_paths.append((config['model'], 'vision_checkpoint_path'))
    for obj, key in deployment_paths:
        if obj[key] is not None:
            p = Path(obj[key]).expanduser()
            obj[key] = str((path.parent / p).resolve() if not p.is_absolute() else p.resolve())
    if not isinstance(config['media_roots'], dict):
        raise ValueError('media_roots must be an object')
    config['media_roots'] = {key: str((path.parent / Path(value).expanduser()).resolve())
                             for key, value in config['media_roots'].items()}
    validate_config(config)
    return config


def add_selection_arguments(parser):
    parser.add_argument('--subset', choices=tuple(_SUBSET_NAMES),
                        help='Override the task subset in the configuration')
    parser.add_argument('--qa-format', choices=_QA_FORMATS,
                        help='Override the question format; mixed includes both formats')


def apply_selection_overrides(config, *, subset=None, qa_format=None):
    if subset is None and qa_format is None:
        return
    selection = config['selection']
    if subset is not None:
        selection['subset'] = _SUBSET_NAMES[subset]
    if qa_format is not None:
        selection['qa_format'] = qa_format
    if selection['subset'] == 'clean' and selection['qa_format'] == 'multi_turn':
        raise ValueError('Base contains only single-turn tasks. Use --qa-format single_turn or select Echo.')
    validate_config(config)


def validate_config(config):
    c = config.get('checkpoint', DEFAULTS['checkpoint'])
    if type(c.get('keep_final_for_audit', False)) is not bool:
        raise ValueError('keep_final_for_audit must be boolean')
    if c.get('keep_final_for_audit', False) and not c['enabled']:
        raise ValueError('Audit checkpoint requires checkpoint.enabled=true')
    if type(c['enabled']) is not bool or type(c['keep_last']) is not int or c['keep_last'] < 1:
        raise ValueError('Checkpoint requires boolean enabled and keep_last >= 1')
    for key in ('interval_sec', 'stop_after_sec'):
        value = c[key]
        if key == 'stop_after_sec' and value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'Checkpoint {key} must be finite and positive')
    if c['enabled'] and config['protocol']['reset_per_task']:
        raise ValueError('Checkpoint supports continuous stream mode only')
    s, p, m = config['selection'], config['protocol'], config['model']
    if (s['source'] not in ('qaego4d', 'egolife', 'all') or s['qa_format'] not in _QA_FORMATS
            or s['subset'] not in _SUBSET_NAMES.values()):
        raise ValueError('Choose qaego4d, egolife, or all, a QA format, and a supported subset')
    if s['qa_format'] == 'mixed' and p['reset_per_task']:
        raise ValueError('Mixed evaluation requires shared continuous observation')
    if s['source'] in ('egolife', 'all') and not config.get('media_index_path'):
        raise ValueError('EgoLife requires media_index_path; visualization segments are not full history')
    if s['source'] in ('egolife', 'all') and p['reset_per_task']:
        raise ValueError('EgoLife uses one continuous participant stream, not per-task reset')
    if not isinstance(s['allow_provisional'], bool):
        raise ValueError('allow_provisional must be boolean')
    if not isinstance(s['sample_ids'], list) or any(not isinstance(x, str) for x in s['sample_ids']):
        raise ValueError('sample_ids must be a list of strings')
    if len(set(s['sample_ids'])) != len(s['sample_ids']):
        raise ValueError('Duplicate requested sample IDs')
    if s['limit'] is not None and (type(s['limit']) is not int or s['limit'] < 1):
        raise ValueError('limit must be a positive integer or null')
    if m['adapter'] in ('qwen35', 'internvl35', 'llava_onevision2', 'videochat_flash'):
        from evaluation.adapters.offline_settings import validate
        validate(config)
        return
    if m['adapter'] == 'eventmemagent':
        from evaluation.adapters.eventmemagent.settings import validate
        validate(config)
        return
    clock = {'streaming_vlm':'native_chunk_time', 'oasis':'native_event_time'}.get(m['adapter'],'none')
    if (p['viewing_start_sec'] != 0 or type(p['reset_per_task']) is not bool
            or p['clock_exposure'] != clock
            or p['mode'] != 'strict_online_logical'
            or p['tail_policy'] != 'isolated_answer_branch'):
        raise ValueError('Unsupported protocol: zero start, isolated answer branch, strict logical streaming; clock must match adapter')
    if (type(p['sample_fps']) not in (int, float) or not math.isfinite(p['sample_fps'])
            or p['sample_fps'] <= 0):
        raise ValueError('sample_fps must be finite and positive')
    if m['adapter'] in ('oasis', 'streamforest'):
        if type(p['chunk_frames']) is not int or p['chunk_frames'] != 1:
            raise ValueError('This adapter requires one-frame updates')
    elif type(p['chunk_frames']) is not int or p['chunk_frames'] < 2 or p['chunk_frames'] % 2:
        raise ValueError('chunk_frames must be a positive even integer >= 2')
    if m['adapter'] not in ('streaming_vlm', 'hermes_qwen', 'oasis', 'streamforest'):
        raise ValueError('Unsupported adapter')
    if m['dtype'] not in ('bfloat16', 'float16', 'float32'):
        raise ValueError('Unsupported dtype')
    if m['attention_backend'] not in ('flash_attention_2', 'sdpa', 'eager') and not (m['adapter'] == 'hermes_qwen' and m['attention_backend'] == 'native'):
        raise ValueError('Unsupported attention backend')
    for key in ('max_pixels', 'max_new_tokens'):
        if key == 'max_pixels' and m['adapter'] in ('streaming_vlm', 'hermes_qwen', 'oasis', 'streamforest') and m[key] is None:
            continue
        if type(m[key]) is not int or m[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    if type(m['seed']) is not int or m['seed'] < 0:
        raise ValueError('seed must be a nonnegative integer')
    if m['adapter'] == 'streaming_vlm':
        from evaluation.adapters.streaming_vlm.settings import validate
        validate(m, p)
    if m['adapter'] == 'hermes_qwen':
        from evaluation.adapters.hermes_qwen.settings import validate
        validate(m, p)
    if m['adapter'] == 'oasis':
        from evaluation.adapters.oasis.settings import validate
        validate(m, p)
    if m['adapter'] == 'streamforest':
        from evaluation.adapters.streamforest.settings import validate
        validate(m, p)
