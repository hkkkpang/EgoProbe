"""Tensor-only HERMES codec; generic manager owns atomic publication."""
from pathlib import Path
import math
from .state import export_state, restore_state, map_tensors, validate_state, rng_state, restore_rng

VERSION = 'hermes-qwen-native-state-v1'


def save(adapter, directory):
    if adapter._branch or adapter._history:
        raise ValueError('Cannot checkpoint an answer branch')
    t = adapter.torch
    if adapter.device.type == 'cuda':
        t.cuda.synchronize(adapter.device)
    state = export_state(adapter.model)
    validate_state(adapter.model,state,t)
    payload = {'version':VERSION, 'config':adapter.config,
               'state':map_tensors(state,t,'cpu'),
               'counters':[adapter.observed_frames,adapter.padding_frames,adapter.last_timestamp,
                           adapter.committed_chunks],
               'rng':rng_state(t,adapter.np,adapter.device)}
    t.save(payload,Path(directory)/'state.pt')
    return {'version':VERSION,'file':'state.pt'}


def load(adapter, directory, metadata):
    if metadata != {'version':VERSION,'file':'state.pt'} or adapter._branch:
        raise ValueError('Invalid HERMES checkpoint metadata or active branch')
    t = adapter.torch
    payload = t.load(Path(directory)/'state.pt',map_location='cpu',weights_only=True)
    if payload['version'] != VERSION or payload['config'] != adapter.config:
        raise ValueError('HERMES checkpoint identity mismatch')
    state = payload['state']
    validate_state(adapter.model,state,t)
    count,padding,last,chunks = payload['counters']
    size = adapter.config['video_input']['chunk_frames']
    if (type(count) is not int or type(chunks) is not int or count < 0 or chunks < 0
            or count != chunks*size or padding != 0
            or state['total_processed_frames'] != count
            or state['last_encoded_frames'] != (size if count else 0)
            or (count == 0 and last is not None)
            or (count > 0 and (type(last) not in (float,int) or not math.isfinite(last) or last < 0))):
        raise ValueError('Invalid HERMES checkpoint progress')
    # Loading into an isolated process is required by the official import patch.
    restore_state(adapter.model,map_tensors(state,t,adapter.device))
    adapter.observed_frames,adapter.padding_frames,adapter.last_timestamp,adapter.committed_chunks = payload['counters']
    adapter._history = []
    restore_rng(payload['rng'],t,adapter.np,adapter.device)
