"""Tensor-only native state codec. The checkpoint manager publishes snapshots atomically."""
from pathlib import Path
import math
import random
from .state import rng_state, restore_rng, map_tensors

VERSION = 'streaming-vlm-native-state-v3'


def save(adapter, directory):
    if adapter._branch or adapter._history:
        raise ValueError('Cannot save a transient answer branch')
    t = adapter.torch
    t.cuda.synchronize(adapter.device)
    payload = {'version': VERSION, 'config': adapter.config,
               'engine': map_tensors(adapter.engine.export(), t, 'cpu'),
               'counters': [adapter.observed_frames, adapter.padding_frames, adapter.last_timestamp],
               'rng': rng_state(t, adapter.np, adapter.device)}
    t.save(payload, Path(directory)/'state.pt')
    return {'version': VERSION, 'file': 'state.pt'}


def load(adapter, directory, metadata):
    if metadata != {'version': VERSION, 'file': 'state.pt'} or adapter._branch:
        raise ValueError('Invalid checkpoint metadata or active answer branch')
    t = adapter.torch
    try:
        p = t.load(Path(directory)/'state.pt', map_location='cpu', weights_only=True)
    except RuntimeError as exc:
        # Only serialization failures permit fallback; never disguise OOM/device failures.
        if any(message in str(exc) for message in (
                'PytorchStreamReader failed', 'invalid header', 'invalid magic number',
                'unexpected EOF', 'failed finding central directory')):
            raise ValueError(f'Invalid serialized StreamingVLM state: {exc}') from exc
        raise
    if p['version'] != VERSION or p['config'] != adapter.config:
        raise ValueError('StreamingVLM checkpoint identity mismatch')
    e = p['engine']
    if type(e['chunks']) is not int or e['chunks'] < 0:
        raise ValueError('Invalid memory window')
    if (e['ids'] is None) != (e['cache'] is None):
        raise ValueError('Inconsistent cache/token state')
    if bool(e['chunks']) != bool(e['recent_video']) or bool(e['chunks']) != (e['ids'] is not None):
        raise ValueError('Invalid empty/nonempty state')
    retained = min(e['chunks'], adapter.config['streaming']['window_size'])
    if len(e['recent_video']) != retained or len(e['recent_pixels']) != retained:
        raise ValueError('Invalid native visual window length')
    args = e['streaming_args']
    if args['pos_mode'] != adapter.config['streaming']['pos_mode'] or args['all_text'] is not False:
        raise ValueError('Invalid native streaming arguments')
    grid = args['video_grid_thw']
    if args['pos_mode'] == 'shrink' and e['chunks']:
        if not t.is_tensor(grid) or tuple(grid.shape) != (e['chunks'],3) or grid.dtype != t.int64 or not (grid > 0).all():
            raise ValueError('Invalid video grid')
    if not isinstance(e['history'], list) or (e['chunks'] and (
            not e['history'] or e['history'][0].get('role') != 'previous text')):
        raise ValueError('Invalid native conversation history')
    if e['cache'] is not None:
        c = e['cache']
        if len(c['key']) != adapter.model.config.num_hidden_layers or len(c['key']) != len(c['value']):
            raise ValueError('Invalid cache layer count')
        n = c['key'][0].shape[2]
        if e['ids'].ndim != 2 or e['ids'].shape[0] != 1 or not 0 <= e['ids'].shape[1]-n <= 2:
            raise ValueError('Invalid cached token boundary')
        if any(k.shape != v.shape or k.shape[2] != n for k, v in zip(c['key'], c['value'])):
            raise ValueError('Invalid KV shapes')
        # Native pruning retains the cumulative _seen_tokens cursor.
        if e['ids'].dtype != t.int64 or type(c['seen']) is not int or c['seen'] < n:
            raise ValueError('Invalid token dtype/cache cursor')
        if int((e['ids'] == adapter.model.config.vision_start_token_id).sum()) != retained:
            raise ValueError('Grid/token count mismatch')
    from .settings import input_requirements
    size = input_requirements(adapter.config)['chunk_frames']
    if p['counters'][0] != e['chunks']*size or p['counters'][1] != 0:
        raise ValueError('Persistent checkpoint must contain only complete chunks')
    last = p['counters'][2]
    if e['chunks'] and (type(last) not in (int,float) or not math.isfinite(last) or last < 0):
        raise ValueError('Invalid last timestamp')
    random.Random().setstate(p['rng']['python'])
    nr = p['rng']['numpy']
    adapter.np.random.RandomState().set_state((nr[0],adapter.np.asarray(nr[1],dtype='uint32'),*nr[2:]))
    t.Generator().set_state(p['rng']['torch'])
    t.Generator(device=adapter.device).set_state(p['rng']['cuda'])
    state = map_tensors({k:v for k,v in e.items() if k != 'recent_video'}, t, adapter.device)
    # The official decoder retains raw clips on CPU, processed pixels on GPU.
    state['recent_video'] = e['recent_video']
    adapter.engine.restore(state)
    adapter.observed_frames, adapter.padding_frames, adapter.last_timestamp = p['counters']
    adapter._history = []
    restore_rng(p['rng'], t, adapter.np, adapter.device)
