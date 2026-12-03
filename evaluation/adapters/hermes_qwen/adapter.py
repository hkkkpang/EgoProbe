"""Thin binding to the unmodified official Qwen HERMES implementation."""
import copy
import importlib
import math
import random
import sys
from contextlib import contextmanager
from pathlib import Path

from evaluation.adapters.base import StreamingAdapter, AnswerResult
from . import prompt, checkpoint
from .settings import input_requirements
from .state import export_state, restore_state, map_tensors, rng_state, restore_rng


class HermesQwenAdapter(StreamingAdapter):
    supports_multi_turn = True
    supports_checkpoint = True

    @classmethod
    def video_input_requirements(cls, model, protocol):
        return input_requirements(model)

    @classmethod
    def prompt_version(cls, qa_format):
        return prompt.VERSION

    def load(self, config):
        import numpy as np
        import torch
        import transformers
        self.config = copy.deepcopy(config)
        self.torch, self.np = torch, np
        self.device = torch.device(config['device'])
        if self.device.type != 'cuda' or not torch.cuda.is_available():
            raise ValueError('HERMES requires an allocated CUDA GPU')
        if torch.cuda.device_count() != 1:
            raise ValueError('Expose exactly one GPU for the native auto-device loader')
        if transformers.__version__ != '4.57.1':
            raise ValueError('Use the official HERMES transformers==4.57.1 environment')
        if not hasattr(transformers.DynamicCache, 'from_legacy_cache'):
            raise RuntimeError('Installed DynamicCache lacks the API required by upstream HERMES')
        root = Path(config['upstream_path']).resolve()
        if not (root/'inference/qwenvl_hermes.py').is_file():
            raise FileNotFoundError(root/'inference/qwenvl_hermes.py')
        for name, module in list(sys.modules.items()):
            if name == 'inference' or name.startswith('inference.'):
                location = getattr(module, '__file__', None)
                if location is None or not Path(location).resolve().is_relative_to(root):
                    raise RuntimeError('Run HERMES in a dedicated process: inference module collision')
        sys.path.insert(0, str(root))
        native = importlib.import_module('inference.qwenvl_hermes')
        random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
        self.model, self.processor = native.load_model(
            model_path=config['checkpoint_path'], kv_size=config['hermes']['kv_size'],
            streaming=True, device=str(self.device), sample_fps=config['video_input']['fps'])
        if any(p.device != self.device for p in self.model.parameters()):
            raise RuntimeError('CPU/disk/multi-GPU offload is not supported by this adapter')
        self.model.eval()
        self._branch = False
        self._initial = None
        self.reset()
        # Small priming state only; weights and hooks are never copied.
        self._initial = map_tensors(export_state(self.model), torch, 'cpu')

    def reset(self):
        if self._branch:
            raise ValueError('Cannot reset during an answer branch')
        if self._initial is not None:
            restore_state(self.model, map_tensors(self._initial, self.torch, self.device))
        else:
            self.model.kv_cache = None
            self.model.conv_history = []
            self.model._layer_position_ids = {}
            self.model._position_ids_cache = [None]*self.model.num_layers
            self.model.last_encoded_frames = 0
            self.model.encode_init_prompt()
        self.observed_frames = self.padding_frames = self.committed_chunks = 0
        self.last_timestamp = None
        self._history = []
        self._answer_metadata = {}

    def observe(self, frames, timestamps):
        n = len(frames)
        size = self.config['video_input']['chunk_frames']
        if not n or n > size or (not self._branch and n != size) or len(timestamps) != n:
            raise ValueError('Persistent HERMES updates require full chunks; tails require isolation')
        prev = self.last_timestamp
        for stamp in timestamps:
            if not math.isfinite(stamp) or stamp < 0 or (prev is not None and stamp <= prev):
                raise ValueError('Nonmonotonic observation timestamps')
            prev = stamp
        array = self.np.stack(frames)
        if array.ndim != 4 or array.shape[-1] != 3 or array.dtype != self.np.uint8:
            raise ValueError('Expected RGB uint8 frames')
        if n % 2:
            array = self.np.concatenate([array, array[-1:]], axis=0)
            self.padding_frames += 1
        with self.torch.inference_mode():
            self.model.encode_video_chunk(self.torch.from_numpy(array))
            self.model.predict_and_compress()
        self.observed_frames += n
        self.last_timestamp = timestamps[-1]
        if not self._branch:
            self.committed_chunks += 1

    @contextmanager
    def answer_context(self):
        if self._branch:
            raise ValueError('Nested answer branches are unsupported')
        original = export_state(self.model)
        rng = rng_state(self.torch, self.np, self.device)
        counters = (self.observed_frames,self.padding_frames,self.last_timestamp,self.committed_chunks)
        self._branch = True
        self._history = []
        try:
            restore_state(self.model, map_tensors(original, self.torch))
            yield
        finally:
            restore_state(self.model, original)
            restore_rng(rng,self.torch,self.np,self.device)
            self.observed_frames,self.padding_frames,self.last_timestamp,self.committed_chunks = counters
            self._history = []
            self._branch = False

    def answer_turn(self, question, options, history):
        normalized = [{k:t[k] for k in ('question','options','raw_output')} for t in history]
        if not self._branch or normalized != self._history:
            raise ValueError('Answer requires isolated branch and actual preceding dialogue')
        inputs = prompt.input_text(self.model,question,options,history)
        h = self.config['hermes']
        with self.torch.inference_mode():
            raw = self.model.question_answering(inputs,max_new_tokens=self.config['max_new_tokens'],
                temperature=h['temperature'],repetition_penalty=h['repetition_penalty'])
        self._history.append({'question':question,'options':copy.deepcopy(options),'raw_output':raw})
        self._answer_metadata = {'prompt':inputs['prompt'], 'history_mode':'transcript_reprefill',
                                 'history_turns':len(history),'padding_frames':self.padding_frames}
        return AnswerResult(raw,prompt.parse_option(raw,options))

    def answer(self, question, options):
        return self.answer_turn(question,options,[]).raw_output

    def parse_answer(self, raw_output, options):
        return prompt.parse_option(raw_output,options)

    def answer_metadata(self):
        return copy.deepcopy(self._answer_metadata)

    def memory_stats(self):
        kv = self.model.kv_cache
        return {'kv_tokens_per_layer':[k.shape[2] for k,v in kv],
                'kv_bytes':sum(x.numel()*x.element_size() for pair in kv for x in pair),
                'observed_frames':self.observed_frames,'padding_frames':self.padding_frames}

    def runtime_info(self):
        import transformers
        return {'adapter':'hermes_qwen','torch':self.torch.__version__,
                'transformers':transformers.__version__,
                'attention_backend':getattr(self.model.config,'_attn_implementation',None),
                'native_core_unmodified':True,'qa_isolation':True,
                'temporal_positions':'native_sampled_frame_mrope',
                'persistent_question_history':False}

    def save_checkpoint(self, directory):
        return checkpoint.save(self,directory)

    def load_checkpoint(self, directory, metadata):
        return checkpoint.load(self,directory,metadata)

    def close(self):
        if hasattr(self,'model'):
            del self.model
        if hasattr(self,'torch') and self.device.type == 'cuda':
            self.torch.cuda.empty_cache()
