"""Model-specific state boundary; no weight copies or algorithm replacement."""
import copy
import random


def map_tensors(value, torch, device=None):
    if torch.is_tensor(value):
        return value.detach().to(device or value.device).clone()
    if isinstance(value, dict):
        return {k:map_tensors(v,torch,device) for k,v in value.items()}
    if isinstance(value, list):
        return [map_tensors(v,torch,device) for v in value]
    if isinstance(value, tuple):
        return tuple(map_tensors(v,torch,device) for v in value)
    return copy.deepcopy(value)


def rng_state(torch, np, device):
    n = np.random.get_state()
    return {'python': random.getstate(), 'numpy': [n[0],n[1].tolist(),*n[2:]],
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None}


def restore_rng(state, torch, np, device):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0],np.asarray(n[1],dtype='uint32'),*n[2:]))
    torch.set_rng_state(state['torch'].cpu())
    if device.type == 'cuda':
        torch.cuda.set_rng_state(state['cuda'].cpu(),device)


def export_state(model):
    cache = model.kv_cache
    kind = 'none' if cache is None else ('list' if isinstance(cache,list)
                                       else 'tuple' if isinstance(cache,tuple) else 'dynamic')
    if kind == 'dynamic' and type(cache).__name__ != 'DynamicCache':
        raise ValueError('Unsupported HERMES cache type')
    # Native HERMES uses legacy <-> DynamicCache conversion itself. Preserve
    # auxiliary counters when present, in addition to per-layer tensor lengths.
    cache_attrs = {k:copy.deepcopy(v) for k,v in vars(cache).items()
                   if isinstance(v,(int,float,bool,str,type(None)))} if kind == 'dynamic' else {}
    rotary = {}
    for name,module in model.named_modules():
        if 'rotary' in name:
            rotary[name] = {
                'buffers': dict(module._buffers),
                'attrs': {key:getattr(module,key) for key in (
                    'max_seq_len_cached','original_max_seq_len','attention_scaling',
                    'original_inv_freq') if hasattr(module,key)},
            }
    return {'cache_kind': kind, 'cache_attrs': cache_attrs,
            'kv': None if cache is None else [(k,v) for k,v in cache],
            'positions': model._position_ids_cache,
            'layer_positions': model._layer_position_ids,
            'visual_start_idx': model.visual_start_idx,
            'total_processed_frames': model.total_processed_frames,
            'last_encoded_frames': model.last_encoded_frames,
            'conv_history': copy.deepcopy(model.conv_history),
            'rotary': rotary,
            'rope_deltas': getattr(model.model,'rope_deltas',None)}


def restore_state(model, state):
    kind, kv = state['cache_kind'], state['kv']
    if kind == 'dynamic':
        from transformers import DynamicCache
        cache = DynamicCache.from_legacy_cache(kv)
        for k,v in state['cache_attrs'].items():
            setattr(cache,k,v)
    elif kind in ('list','tuple'):
        cache = list(kv) if kind == 'list' else tuple(kv)
    elif kind == 'none':
        cache = None
    else:
        raise ValueError('Unknown HERMES cache kind')
    model.kv_cache = cache
    model._position_ids_cache = state['positions']
    model._layer_position_ids = state['layer_positions']
    for key in ('visual_start_idx','total_processed_frames','last_encoded_frames','conv_history'):
        setattr(model,key,copy.deepcopy(state[key]))
    modules = dict(model.named_modules())
    for name,value in state['rotary'].items():
        module = modules[name]
        module._buffers.update(value['buffers'])
        for key,val in value['attrs'].items():
            setattr(module,key,val)
    if hasattr(model.model,'rope_deltas'):
        model.model.rope_deltas = state['rope_deltas']


def validate_state(model, state, torch):
    kv, positions = state['kv'], state['positions']
    if kv is None or len(kv) != model.num_layers or len(positions) != model.num_layers:
        raise ValueError('Invalid HERMES layer count or missing primed cache')
    start = state['visual_start_idx']
    if type(start) is not int or start < 1:
        raise ValueError('Invalid HERMES prompt boundary')
    for (k,v),pos in zip(kv,positions):
        if (not all(torch.is_tensor(t) for t in (k,v,pos)) or k.ndim != 4
                or k.shape != v.shape or k.shape[0] != 1 or k.shape[2] < start
                or tuple(pos.shape) != (3,k.shape[2])
                or k.dtype != model.dtype or v.dtype != model.dtype
                or not torch.isfinite(pos).all()):
            raise ValueError('Invalid HERMES KV/position layout')
    if state['layer_positions'] or state['conv_history']:
        raise ValueError('Persistent HERMES state cannot contain QA/hook temporaries')
    for key in ('total_processed_frames','last_encoded_frames'):
        if type(state[key]) is not int or state[key] < 0:
            raise ValueError('Invalid HERMES frame counter')
    if state['cache_kind'] not in ('list','tuple','dynamic'):
        raise ValueError('Invalid primed cache kind')
