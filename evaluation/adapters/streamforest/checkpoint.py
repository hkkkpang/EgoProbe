"""Model-specific codec; generic manager provides atomicity and retention."""
from pathlib import Path
from . import state

VERSION='streamforest-official-online-v1'


def save(a,directory):
    if a._branch: raise ValueError('Cannot save an answer branch')
    if a.device.type=='cuda': a.torch.cuda.synchronize(a.device)
    payload=dict(version=VERSION,config=a.config,state=state.clone(state.export(a),a.torch,'cpu'),
                 rng=state.rng(a.torch,a.np,a.device))
    state.validate(a,payload['state'])
    a.torch.save(payload,Path(directory)/'state.pt')
    return dict(version=VERSION,file='state.pt')


def load(a,directory,metadata):
    if a._branch or metadata!=dict(version=VERSION,file='state.pt'):
        raise ValueError('Invalid checkpoint metadata/branch')
    try:
        p=a.torch.load(Path(directory)/'state.pt',map_location='cpu',weights_only=True)
    except RuntimeError as exc:
        if any(text in str(exc) for text in ('PytorchStreamReader failed','invalid header',
                                             'invalid magic number','unexpected EOF')):
            raise ValueError(f'Invalid serialized StreamForest state: {exc}') from exc
        raise
    if p['version']!=VERSION or p['config']!=a.config: raise ValueError('Checkpoint identity mismatch')
    state.validate(a,p['state'])
    # Validate RNG without modifying process state before installation.
    import random
    random.Random().setstate(p['rng']['python'])
    n=p['rng']['numpy']; a.np.random.RandomState().set_state((n[0],a.np.asarray(n[1],dtype='uint32'),*n[2:]))
    a.torch.Generator().set_state(p['rng']['torch'])
    if a.device.type=='cuda': a.torch.Generator(device=a.device).set_state(p['rng']['cuda'])
    state.install(a,state.clone(p['state'],a.torch,a.device))
    state.restore_rng(p['rng'],a.torch,a.np,a.device)
