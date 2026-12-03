"""Native OASIS execution under independent benchmark QA episodes."""
import copy
import importlib.metadata
import math
from pathlib import Path
import random
import re
from contextlib import contextmanager

from evaluation.adapters.base import StreamingAdapter, AnswerResult
from . import checkpoint, native, prompt
from .settings import input_requirements, native_config
from .frame_cache import cache_frame
from .state import auxiliary, restore_auxiliary, clone, rng_state, restore_rng


class OasisAdapter(StreamingAdapter):
    supports_multi_turn = True
    supports_checkpoint = True

    @classmethod
    def video_input_requirements(cls, model, protocol):
        return input_requirements(model)

    @classmethod
    def additional_model_paths(cls, model):
        return {'embedding':model['embedding_checkpoint_path']}

    @classmethod
    def prompt_version(cls, qa_format):
        return prompt.VERSION

    def load(self, config):
        import torch
        import numpy as np
        import transformers
        self.config = copy.deepcopy(config)
        self.torch,self.np = torch,np
        self.device = torch.device(config['device'])
        if self.device != torch.device('cuda:0') or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise ValueError('OASIS initial deployment requires one visible CUDA GPU, device cuda:0')
        if not torch.cuda.is_bf16_supported():
            raise ValueError('Official OASIS requires BF16 support')
        if transformers.__version__!='4.57.6' or torch.__version__.split('+')[0]!='2.5.1':
            raise ValueError('Use a separate official OASIS environment: torch 2.5.1, transformers 4.57.6')
        import flash_attn  # Fail before allocating weights if FA2 is missing/broken.
        for key in ('checkpoint_path','embedding_checkpoint_path'):
            path = config[key]
            if not path or not Path(path).is_dir():
                raise ValueError(f'Set local {key}; model downloads are not part of evaluation')
        Model,self.native_types,Config,helpers = native.load_modules(config['upstream_path'])
        self.build_query,self.extract_answer = helpers
        self.native_config = native_config(config,Config)
        random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
        self.model = Model(self.native_config)
        for component in (self.model.mllm,self.model.event_forest.embedding_model):
            if any(p.device!=self.device for p in component.parameters()):
                raise RuntimeError('Initial OASIS adapter does not support native auto-loader CPU/disk offload')
        self._initial_aux = clone(auxiliary(self.model),torch,'cpu')
        self._branch = False
        self.reset()

    def reset(self):
        if self._branch:
            raise ValueError('Cannot reset an active QA episode')
        self.model.reset()
        restore_auxiliary(self.model,clone(self._initial_aux,self.torch,self.device))
        self.observed_frames = 0
        self.last_timestamp = None
        self._history = []
        self._answer_metadata = {}
        self._frame_cache_state = None

    def observe(self, frames, timestamps):
        if self._branch:
            raise ValueError('OASIS receives every frame persistently; no tail updates inside QA episodes')
        if len(frames)!=1 or len(timestamps)!=1:
            raise ValueError('OASIS requires one-frame native updates')
        stamp = timestamps[0]
        if (not math.isfinite(stamp) or stamp<0
                or (self.last_timestamp is not None and stamp<=self.last_timestamp)):
            raise ValueError('Noncausal observation timestamp')
        array = self.np.asarray(frames[0])
        if array.ndim!=3 or array.shape[-1]!=3 or array.dtype!=self.np.uint8:
            raise ValueError('Expected HWC RGB uint8 input')
        # Own only this frame, not a decoder batch/view that retains other frames.
        frame = self.torch.from_numpy(array.copy()).permute(2,0,1).contiguous()
        frame, cache_state = cache_frame(frame, self.config['frame_cache_policy'],
                                        self.config['oasis']['tokens_per_frame'], self._frame_cache_state)
        pkt = self.native_types.FramePacket(t=float(stamp),idx=self.observed_frames,frame=frame)
        self.model.process_stream_input(pkt)
        self._frame_cache_state = cache_state
        self.observed_frames += 1
        self.last_timestamp = float(stamp)

    @contextmanager
    def answer_context(self):
        if self._branch:
            raise ValueError('Nested OASIS QA episodes are unsupported')
        forest = self.model.event_forest
        # Pinned native process_query/retrieve_event only READ event nodes/frames.
        # Copy writable QA containers, not the unbounded historical pixel bank.
        previous = (forest.QA_lst,forest.QA_summary_all,forest.snapshots)
        aux = auxiliary(self.model)
        rng = rng_state(self.torch,self.np,self.device)
        self._branch = True
        self._history = []
        try:
            forest.QA_lst = list(forest.QA_lst)
            forest.snapshots = list(forest.snapshots)
            restore_auxiliary(self.model,clone(aux,self.torch))
            yield
        finally:
            forest.QA_lst,forest.QA_summary_all,forest.snapshots = previous
            restore_auxiliary(self.model,aux)
            restore_rng(rng,self.torch,self.np,self.device)
            self._history = []
            self._branch = False

    def answer_turn(self, question, options, history):
        normalized = [{k:t[k] for k in ('question','options','raw_output')} for t in history]
        if not self._branch or normalized!=self._history:
            raise ValueError('QA requires an isolated episode and actual preceding rounds')
        if not self.model.short_memory.buf or not self.model.short_memory.now_window:
            raise ValueError('Native OASIS cannot answer before observing video')
        query = prompt.build(question,options,self.build_query)
        # Includes native retrieval, QA insertion and QA-summary generation.
        raw = self.model.process_query(query)
        if not isinstance(raw,str):
            raise TypeError('Native OASIS response must be text')
        self._history.append({'question':question,'options':copy.deepcopy(options),'raw_output':raw})
        self._answer_metadata = {'input_query':query,'history_mode':'native_qa_memory',
            'history_turns':len(history),'answer_tag_count':len(re.findall(r'<answer>',raw)),
            'answer_extraction':'native_first_tag_then_strict_option_letter',
            'native_query_clock_sec':self.model.short_memory.buf[-1].t}
        return AnswerResult(raw,self.parse_answer(raw,options))

    def answer(self, question, options):
        return self.answer_turn(question,options,[]).raw_output

    def parse_answer(self, raw_output, options):
        return prompt.parse(raw_output,options,self.extract_answer)

    def answer_metadata(self):
        return copy.deepcopy(self._answer_metadata)

    def memory_stats(self):
        forest,short = self.model.event_forest,self.model.short_memory
        packets = {}
        for node in forest.nodes.values():
            packets.update({p.idx:p for p in node.frames})
        for key in ('now_window','buf','buf_for_event'):
            packets.update({p.idx:p for p in getattr(short,key)})
        result = {'observed_frames':self.observed_frames,'event_nodes':len(forest.nodes),
            'frame_cache_policy':self.config['frame_cache_policy'],
            'last_frame_dimensions':copy.deepcopy(self._frame_cache_state),
            'roots':len(forest.roots),'retained_unique_frames':len(packets),
            'retained_pixel_bytes':sum(p.frame.numel()*p.frame.element_size() for p in packets.values()),
            'event_embedding_bytes':sum(n.summary_embedding.numel()*n.summary_embedding.element_size() for n in forest.nodes.values()),
            'snapshots':len(forest.snapshots),'merges':len(forest.merges),'qa_history':len(forest.QA_lst),
            'constant_total_memory':False}
        if self.device.type=='cuda':
            result['cuda_peak_allocated_bytes'] = self.torch.cuda.max_memory_allocated(self.device)
        return result

    def runtime_info(self):
        return {'adapter':'oasis','native_core_unmodified':True,
            'frame_cache_policy':self.config['frame_cache_policy'],
            'native_config':self.native_config.model_dump(),'history_mode':'native_qa_memory_with_episode_isolation',
            'clock_exposure':'native_event_time','checkpoint_codec':checkpoint.VERSION,
            'versions':{p:importlib.metadata.version(p) for p in (
                'torch','torchvision','transformers','accelerate','qwen-vl-utils',
                'sentence-transformers','pydantic','flash-attn')}}

    def save_checkpoint(self, directory):
        return checkpoint.save(self,directory)

    def load_checkpoint(self, directory, metadata):
        return checkpoint.load(self,directory,metadata)

    def close(self):
        if hasattr(self,'model'):
            del self.model
        if hasattr(self,'torch') and self.device.type=='cuda':
            self.torch.cuda.empty_cache()
