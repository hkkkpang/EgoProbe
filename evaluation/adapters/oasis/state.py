"""Lossless state codec; native JSON persist stores indices, not resumable frames."""
import copy
import math
import random


FOREST_FIELDS = ('nodes','roots','QA_lst','QA_summary_all','merges','snapshots')
SHORT_FIELDS = ('now_window','buf','buf_for_event')


def rng_state(torch,np,device):
    n = np.random.get_state()
    return {'python':random.getstate(),'numpy':[n[0],n[1].tolist(),*n[2:]],
            'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state(device) if device.type=='cuda' else None}


def restore_rng(state,torch,np,device):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0],np.asarray(n[1],dtype='uint32'),*n[2:]))
    torch.set_rng_state(state['torch'].cpu())
    if device.type=='cuda':
        torch.cuda.set_rng_state(state['cuda'].cpu(),device)


def clone(value, torch, device=None):
    if torch.is_tensor(value):
        return value.detach().to(device or value.device).clone()
    if isinstance(value,dict):
        return {k:clone(v,torch,device) for k,v in value.items()}
    if isinstance(value,list):
        return [clone(v,torch,device) for v in value]
    if isinstance(value,tuple):
        return tuple(clone(v,torch,device) for v in value)
    return copy.deepcopy(value)


def modules(model):
    return {'mllm':dict(model.mllm.named_modules()),
            'embedding':dict(model.event_forest.embedding_model.named_modules())}


def auxiliary(model):
    """Generation may update rotary buffers/rope deltas even without retained KV."""
    state = {}
    for group,parts in modules(model).items():
        state[group] = {}
        for name,module in parts.items():
            values = {}
            if 'rotary' in name:
                values['buffers'] = dict(module._buffers)
                values['attrs'] = {k:getattr(module,k) for k in (
                    'max_seq_len_cached','original_max_seq_len','attention_scaling',
                    'original_inv_freq') if hasattr(module,k)}
            if hasattr(module,'rope_deltas'):
                values['rope_deltas'] = module.rope_deltas
            if values:
                state[group][name] = values
    return state


def restore_auxiliary(model,state):
    parts = modules(model)
    for group,values in state.items():
        for name,entry in values.items():
            module = parts[group][name]
            if 'buffers' in entry:
                module._buffers.update(entry['buffers'])
                for key,val in entry['attrs'].items():
                    setattr(module,key,val)
            if 'rope_deltas' in entry:
                module.rope_deltas = entry['rope_deltas']


def raw_fields(obj):
    # Do NOT call model_dump: native field_serializers discard tensor contents.
    return {key:getattr(obj,key) for key in type(obj).model_fields}


def pack(adapter):
    model = adapter.model
    forest = model.event_forest
    if forest.QA_lst or forest.QA_summary_all != 'No QA history yet.':
        raise ValueError('Persistent OASIS checkpoint contains answer history')
    frame_table = {}
    packet_objects = {}
    def refs(packets):
        result = []
        for pkt in packets:
            if pkt.idx in packet_objects and packet_objects[pkt.idx] is not pkt:
                raise ValueError('Conflicting frame identity in native memory')
            packet_objects[pkt.idx] = pkt
            frame_table[pkt.idx] = {'idx':pkt.idx,'t':pkt.t,'frame':pkt.frame}
            result.append(pkt.idx)
        return result
    nodes = {}
    for key,node in forest.nodes.items():
        row = raw_fields(node)
        row['frames'] = refs(node.frames)
        nodes[key] = row
    short = {key:refs(getattr(model.short_memory,key)) for key in SHORT_FIELDS}
    return {'frames':frame_table,'short':short,'nodes':nodes,'roots':list(forest.roots),
            'QA_lst':[],'QA_summary_all':forest.QA_summary_all,
            'merges':[raw_fields(x) for x in forest.merges],
            'snapshots':[raw_fields(x) for x in forest.snapshots]}


def unpack(adapter,state,count,last):
    """Validate fully before replacing live state; preserve upstream graph as-is."""
    t, types = adapter.torch,adapter.native_types
    if (type(count) is not int or count < 0 or (count==0 and last is not None)
            or (count>0 and (type(last) not in (int,float) or not math.isfinite(last) or last<0))):
        raise ValueError('Invalid OASIS observation progress')
    if state['QA_lst'] or state['QA_summary_all'] != 'No QA history yet.':
        raise ValueError('Unexpected persistent QA history')
    packets = {}
    for idx,row in state['frames'].items():
        frame = row['frame']
        if (type(idx) is not int or not 0<=idx<count or row['idx']!=idx
                or type(row['t']) not in (float,int) or not math.isfinite(row['t'])
                or not 0<=row['t']<=last or not t.is_tensor(frame)
                or frame.dtype!=t.uint8 or frame.device.type!='cpu'
                or frame.ndim!=3 or frame.shape[0]!=3 or min(frame.shape[1:])<1):
            raise ValueError('Invalid retained frame')
        packets[idx] = types.FramePacket(t=row['t'],idx=idx,frame=frame)
    def construct(cls,row):
        if set(row)!=set(cls.model_fields):
            raise ValueError('Native state schema changed')
        return cls(**row)
    def resolve(ids):
        if not isinstance(ids,list) or any(type(i) is not int for i in ids):
            raise ValueError('Invalid frame references')
        values = [packets[i] for i in ids]
        if any(a.idx>=b.idx or a.t>=b.t for a,b in zip(values,values[1:])):
            raise ValueError('Nonchronological frame references')
        return values
    nodes = {}
    for key,row in state['nodes'].items():
        row = dict(row)
        row['frames'] = resolve(row['frames'])
        emb = row['summary_embedding']
        if (key!=row['id'] or not row['frames'] or not t.is_tensor(emb) or emb.ndim!=1
                or not t.isfinite(emb).all() or not math.isfinite(row['t_start'])
                or not math.isfinite(row['t_end']) or not 0<=row['t_start']<=row['t_end']<=last):
            raise ValueError('Invalid event node')
        nodes[key] = construct(types.EventNode,row)
    roots = state['roots']
    if not isinstance(roots,list) or len(set(roots))!=len(roots) or any(i not in nodes for i in roots):
        raise ValueError('Invalid roots')
    for node in nodes.values():
        if any(i not in nodes for i in node.children) or (node.parent is not None and node.parent not in nodes):
            raise ValueError('Dangling event link')
    if set(state['short'])!=set(SHORT_FIELDS):
        raise ValueError('Invalid short memory fields')
    short = {key:resolve(ids) for key,ids in state['short'].items()}
    if count and (not short['now_window'] or short['now_window'][-1].idx!=count-1
                  or short['now_window'][-1].t!=last):
        raise ValueError('Short memory does not match observation cursor')
    if not count and (packets or nodes or any(short.values()) or state['merges'] or state['snapshots']):
        raise ValueError('Nonempty memory at zero frames')
    forest = {'nodes':nodes,'roots':roots,'QA_lst':[], 'QA_summary_all':state['QA_summary_all'],
              'merges':[construct(types.MergeRecord,x) for x in state['merges']],
              'snapshots':[construct(types.ForestSnapshot,x) for x in state['snapshots']]}
    return short,forest
