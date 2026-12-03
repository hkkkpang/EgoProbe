"""Tensor-only native state, including deduplicated retained pixels and RNG."""
from pathlib import Path
from .state import pack, unpack, auxiliary, restore_auxiliary, clone, rng_state, restore_rng
from .frame_cache import validate_state

VERSION = 'oasis-native-state-v2'


def save(adapter,directory):
    if adapter._branch or adapter._history:
        raise ValueError('Cannot checkpoint a QA episode')
    t = adapter.torch
    if adapter.device.type=='cuda':
        t.cuda.synchronize(adapter.device)
    state = pack(adapter)
    # Frames/embeddings are native CPU tensors. torch.save preserves shared storages.
    payload = {'version':VERSION,'config':adapter.config,'state':state,
               'count':adapter.observed_frames,'last':adapter.last_timestamp,
               'frame_cache_state':adapter._frame_cache_state,
               'aux':clone(auxiliary(adapter.model),t,'cpu'),
               'rng':rng_state(t,adapter.np,adapter.device)}
    t.save(payload,Path(directory)/'state.pt')
    return {'version':VERSION,'file':'state.pt'}


def load(adapter,directory,metadata):
    if metadata!={'version':VERSION,'file':'state.pt'} or adapter._branch:
        raise ValueError('Invalid OASIS checkpoint metadata or active episode')
    t = adapter.torch
    try:
        payload = t.load(Path(directory)/'state.pt',map_location='cpu',weights_only=True)
    except RuntimeError as exc:
        if any(s in str(exc) for s in ('PytorchStreamReader failed','invalid header',
                'invalid magic number','unexpected EOF','failed finding central directory')):
            raise ValueError('Corrupt OASIS tensor snapshot') from exc
        raise
    if payload['version']!=VERSION or payload['config']!=adapter.config:
        raise ValueError('OASIS checkpoint identity mismatch')
    short,forest = unpack(adapter,payload['state'],payload['count'],payload['last'])
    validate_state(adapter,payload['frame_cache_state'],payload['count'],payload['state']['frames'])
    current = auxiliary(adapter.model)
    if {k:set(v) for k,v in current.items()}!={k:set(v) for k,v in payload['aux'].items()}:
        raise ValueError('Auxiliary model state schema mismatch')
    restored_aux = clone(payload['aux'],t,adapter.device)
    for key,value in short.items():
        setattr(adapter.model.short_memory,key,value)
    for key,value in forest.items():
        setattr(adapter.model.event_forest,key,value)
    restore_auxiliary(adapter.model,restored_aux)
    restore_rng(payload['rng'],t,adapter.np,adapter.device)
    adapter.observed_frames,adapter.last_timestamp = payload['count'],payload['last']
    adapter._frame_cache_state = payload['frame_cache_state']
    adapter._history = []
