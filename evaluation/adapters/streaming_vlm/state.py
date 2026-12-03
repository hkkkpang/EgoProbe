"""RNG and tensor-tree utilities; no model weights in snapshots."""
import random
import copy


def auxiliary_state(model):
    """Snapshot model-owned positional caches outside the engine/KV tree.

    Deep copy protects against both buffer replacement and in-place updates.
    Missing attributes are recorded by absence and removed on restoration.
    """
    names = ('max_seq_len_cached', 'original_max_seq_len', 'attention_scaling',
             'original_inv_freq', 'rope_deltas')
    result = {}
    for name, module in model.named_modules():
        if 'rotary' in name or hasattr(module, 'rope_deltas'):
            result[name] = {'buffers': copy.deepcopy(module._buffers) if 'rotary' in name else None,
                            'attrs': {key: copy.deepcopy(getattr(module, key))
                                      for key in names if hasattr(module, key)}}
    return result


def restore_auxiliary(model, state):
    modules = dict(model.named_modules())
    names = ('max_seq_len_cached', 'original_max_seq_len', 'attention_scaling',
             'original_inv_freq', 'rope_deltas')
    for name, entry in state.items():
        module = modules[name]
        if entry['buffers'] is not None:
            module._buffers = entry['buffers']
        for key in names:
            if key in entry['attrs']:
                setattr(module, key, entry['attrs'][key])
            elif hasattr(module, key):
                delattr(module, key)


def rng_state(torch, np, device):
    n = np.random.get_state()
    return {'python': random.getstate(), 'numpy': [n[0], n[1].tolist(), *n[2:]],
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state(device)}


def restore_rng(state, torch, np, device):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], np.asarray(n[1], dtype='uint32'), *n[2:]))
    torch.set_rng_state(state['torch'].cpu())
    torch.cuda.set_rng_state(state['cuda'].cpu(), device)


def map_tensors(value, torch, device):
    if torch.is_tensor(value):
        return value.detach().to(device).clone()
    if isinstance(value, dict):
        return {k: map_tensors(v, torch, device) for k, v in value.items()}
    if isinstance(value, list):
        return [map_tensors(v, torch, device) for v in value]
    if isinstance(value, tuple):
        return tuple(map_tensors(v, torch, device) for v in value)
    return value
