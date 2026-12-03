"""Explicit lossless native manager state. No historical feature bank."""
import copy
import math
import random

FIELDS = ('memory_now','memory_short','memory_long','time_buffer','mergecnt_buffer',
          'similarity_buffer','last_frame_flat','frame_sim_buffer',
          'long_memory_current_tokens','long_memory_last_time_pos')


def clone(x, torch, device=None):
    if torch.is_tensor(x): return x.detach().to(device or x.device).clone()
    if isinstance(x,dict): return {k:clone(v,torch,device) for k,v in x.items()}
    if isinstance(x,list): return [clone(v,torch,device) for v in x]
    if isinstance(x,tuple): return tuple(clone(v,torch,device) for v in x)
    return copy.deepcopy(x)


def rng(torch,np,device):
    n=np.random.get_state()
    return dict(python=random.getstate(),numpy=[n[0],n[1].tolist(),*n[2:]],
                torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None)


def restore_rng(s,torch,np,device):
    random.setstate(s['python'])
    n=s['numpy']; np.random.set_state((n[0],np.asarray(n[1],dtype='uint32'),*n[2:]))
    torch.set_rng_state(s['torch'].cpu())
    if device.type=='cuda': torch.cuda.set_rng_state(s['cuda'].cpu(),device)


def export(a):
    return dict(manager={k:getattr(a.manager,k) for k in FIELDS}, tokens=a.memory_tokens,
                pixels=a.latest_pixels, image_size=a.image_size,
                frames=a.observed_frames,last_timestamp=a.last_timestamp)


def install(a,s):
    for k,v in s['manager'].items(): setattr(a.manager,k,v)
    a.memory_tokens,a.latest_pixels,a.image_size=s['tokens'],s['pixels'],s['image_size']
    a.observed_frames,a.last_timestamp=s['frames'],s['last_timestamp']


def rotary_state(model,torch):
    return {name:dict(buffers=clone(module._buffers,torch),attrs={
        k:clone(getattr(module,k),torch) for k in ('max_seq_len_cached','attention_scaling','original_inv_freq')
        if hasattr(module,k)}) for name,module in model.named_modules() if 'rotary' in name}


def restore_rotary(model,s):
    modules=dict(model.named_modules())
    for name,entry in s.items():
        modules[name]._buffers=entry['buffers']
        for k,v in entry['attrs'].items(): setattr(modules[name],k,v)


def validate_auxiliary(a, m, frames):
    """Check native representations without casting or repairing them.

    Frame similarities are scalar tensors; event similarities are Python floats
    from .item(). Event times are floating scalar tensors, while the long cursor
    starts as Python -1 and becomes an int64 tensor after the first event split.
    """
    t = a.torch
    for name in ('frame_sim_buffer', 'time_buffer', 'mergecnt_buffer', 'similarity_buffer'):
        if not isinstance(m[name], list):
            raise ValueError(f'Invalid {name}: expected list')
    for x in m['frame_sim_buffer']:
        if (not t.is_tensor(x) or x.ndim != 0 or x.dtype != a.model.dtype
                or not bool(t.isfinite(x))):
            raise ValueError('Invalid frame_sim_buffer: expected finite native-dtype scalar tensor')
    for x in m['time_buffer']:
        if (not t.is_tensor(x) or x.ndim != 0 or not x.is_floating_point()
                or not bool(t.isfinite(x)) or x.item() < 0):
            raise ValueError('Invalid time_buffer: expected finite nonnegative floating scalar tensor')
    for x in m['mergecnt_buffer']:
        if type(x) is not int or x < 1:
            raise ValueError('Invalid mergecnt_buffer: expected positive Python int')
    for x in m['similarity_buffer']:
        if type(x) is not float or not math.isfinite(x):
            raise ValueError('Invalid similarity_buffer: expected finite Python float')
    tokens = m['long_memory_current_tokens']
    if type(tokens) is not int or tokens < 0:
        raise ValueError('Invalid long_memory_current_tokens: expected nonnegative Python int')
    cursor = m['long_memory_last_time_pos']
    if t.is_tensor(cursor):
        if cursor.ndim != 0 or cursor.dtype != t.int64:
            raise ValueError('Invalid long_memory_last_time_pos: expected int64 scalar tensor')
        cursor = cursor.item()
    elif type(cursor) is not int:
        raise ValueError('Invalid long_memory_last_time_pos: expected int or int64 scalar tensor')
    if not -1 <= cursor < max(frames, 1) or (not frames and cursor != -1):
        raise ValueError('Invalid long_memory_last_time_pos: outside observed stream')


def validate(a,s):
    t=a.torch; m=s['manager']; native=a.manager
    if set(m)!=set(FIELDS) or type(s['frames']) is not int or s['frames']<0:
        raise ValueError('Invalid StreamForest state fields/counter')
    validate_auxiliary(a, m, s['frames'])
    hidden=native.hidden_size
    groups=[]
    for name,width in (('memory_long',native.long_memory_tokens_per_frame),
                       ('memory_short',native.st_memory_tokens[1]),('memory_now',native.st_memory_tokens[0])):
        if not isinstance(m[name],list): raise ValueError('Invalid memory list')
        for x in m[name]:
            if (not t.is_tensor(x) or x.ndim!=3 or x.shape[1:]!=(width,hidden)
                    or x.shape[0]<1 or x.dtype!=a.model.dtype
                    or (name!='memory_long' and x.shape[0]!=1)):
                raise ValueError('Invalid native memory tensor shape/dtype')
            groups.append(x.reshape(1,-1,hidden))
    if len(m['memory_now'])>native.st_memory_windows[0] or len(m['memory_short'])>=native.st_memory_windows[1]+native.event_split_window:
        raise ValueError('Memory not at a completed native update boundary')
    n=len(m['memory_long'])
    if (len(m['time_buffer'])!=n or len(m['mergecnt_buffer'])!=n
            or len(m['similarity_buffer'])!=max(n-1,0)
            or len(m['frame_sim_buffer'])!=max(len(m['memory_now'])+len(m['memory_short'])-1,0)):
        raise ValueError('Native memory metadata length mismatch')
    total=sum(x.shape[0]*x.shape[1] for x in m['memory_long'])
    if total!=m['long_memory_current_tokens'] or (n>1 and total>native.long_memory_tokens_quota):
        raise ValueError('Invalid long-memory token accounting')
    if not s['frames']:
        if groups or any(s[k] is not None for k in ('tokens','pixels','image_size','last_timestamp')) or m['last_frame_flat'] is not None:
            raise ValueError('Invalid empty stream')
        return
    if not groups or not isinstance(s['last_timestamp'],(int,float)) or not math.isfinite(s['last_timestamp']) or s['last_timestamp']<0:
        raise ValueError('Invalid observed stream')
    expected=t.cat(groups,dim=1)
    if not t.is_tensor(s['tokens']) or s['tokens'].dtype!=expected.dtype or not t.equal(s['tokens'],expected):
        raise ValueError('Cached memory output differs from native lists')
    pixels=s['pixels']; tower=a.model.get_vision_tower()
    side=tower.config.image_size; patch=tower.config.patch_size
    if not t.is_tensor(pixels) or tuple(pixels.shape)!=(1,3,side,side) or pixels.dtype!=a.model.dtype:
        raise ValueError('Invalid latest processed frame')
    flat=m['last_frame_flat']
    if not t.is_tensor(flat) or tuple(flat.shape)!=((side//patch)**2*hidden,) or flat.dtype!=a.model.dtype:
        raise ValueError('Invalid previous-frame feature')
    if len(s['image_size'])!=2 or any(type(v)is not int or v<=0 for v in s['image_size']):
        raise ValueError('Invalid image size')
    if m['long_memory_last_time_pos']!=s['frames']-len(m['memory_now'])-len(m['memory_short'])-1:
        raise ValueError('Native time cursor differs from observed frame count')
