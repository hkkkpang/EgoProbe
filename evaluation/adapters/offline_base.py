"""Lifecycle for stateless offline model calls. No observation or retained KV."""
import copy
import importlib.metadata
import math
import random
from contextlib import contextmanager
from evaluation.adapters.base import AnswerResult
from evaluation.adapters.hermes_qwen.state import rng_state, restore_rng
from evaluation.adapters.streaming_vlm.state import auxiliary_state, restore_auxiliary
from evaluation.data.offline_tail_sampler import sample
from .offline_prompts import parse


def frame_clock(audit):
    """Native metadata has a single FPS. Fail instead of faking variable-rate time."""
    rates = [r['source_fps'] for r in audit['samples']]
    if any(r is None or not math.isfinite(r) or r <= 0 for r in rates):
        raise ValueError('Native temporal input requires known source FPS')
    fps = rates[0]
    if any(abs(r-fps) > 1e-4 for r in rates):
        raise ValueError('Mixed source FPS needs a separately audited temporal mapping')
    # Floating nominal coordinates preserve exact recorded PTS in Qwen. LLaVA
    # uses rounded integer coordinates, recorded explicitly by its adapter.
    return fps, [r['recorded_sec']*fps for r in audit['samples']]


class OfflineAdapter:
    supports_multi_turn = True
    supports_checkpoint = False

    @classmethod
    def video_input_requirements(cls, model, protocol): return {}

    @classmethod
    def additional_model_paths(cls, model): return {}

    @classmethod
    def prompt_version(cls, fmt): return cls.__name__+'-offline-final-mcq-v1-'+fmt

    def initialize(self, config):
        import numpy as np
        import torch
        self.config = copy.deepcopy(config)
        self.torch, self.np = torch, np
        self.device = torch.device(config['device'])
        self._branch = False
        self._history = []
        self._metadata = {}
        self.release_prefix()

    def finish_load(self):
        self._initial_aux = auxiliary_state(self.model)

    def prepare_prefix(self, media, query, seed, stop_check=lambda: None):
        import time
        self.release_prefix()
        restore_auxiliary(self.model, copy.deepcopy(self._initial_aux))
        random.seed(seed); self.np.random.seed(seed); self.torch.manual_seed(seed)
        if self.device.type == 'cuda': self.torch.cuda.manual_seed_all(seed)
        self.frames, self.audit = sample(media, query, self.config['offline']['num_frames'], stop_check)
        begin = time.perf_counter()
        if self.device.type == 'cuda': self.torch.cuda.reset_peak_memory_stats(self.device)
        self.preprocess()
        self.audit['preprocess_sec'] = time.perf_counter()-begin
        self.audit['preparation_resources'] = self.memory_stats()
        self.audit['prefix_seed'] = seed
        stop_check()
        return copy.deepcopy(self.audit)

    def preprocess(self): pass

    def release_prefix(self):
        self.frames, self.visual, self.audit = None, None, None
        self._history, self._metadata = [], {}

    def extra_state(self): return {}
    def restore_extra(self, state): pass

    @contextmanager
    def answer_context(self):
        if self._branch or self.frames is None: raise ValueError('Invalid offline QA branch')
        rng = rng_state(self.torch, self.np, self.device)
        aux, extra = auxiliary_state(self.model), copy.deepcopy(self.extra_state())
        self._branch = True
        self._history, self._metadata = [], {}
        try:
            yield
        finally:
            restore_auxiliary(self.model, aux)
            self.restore_extra(extra)
            restore_rng(rng, self.torch, self.np, self.device)
            self._history, self._metadata = [], {}
            self._branch = False

    def diagnostic_state(self):
        visual = self.torch.from_numpy(self.visual) if isinstance(self.visual, self.np.ndarray) else self.visual
        return {'frames': [self.torch.from_numpy(self.np.array(f)) for f in self.frames], 'visual':visual,
            'history':self._history, 'aux':auxiliary_state(self.model), 'extra':self.extra_state()}

    def answer_turn(self, question, options, history):
        clean = [{k:t[k] for k in ('question','options','raw_output')} for t in history]
        if not self._branch or clean != self._history: raise ValueError('Invalid episode history')
        if self.device.type == 'cuda': self.torch.cuda.reset_peak_memory_stats(self.device)
        raw, metadata = self.generate_answer(question, options, clean)
        self._metadata = {**metadata, 'history_turns':len(clean), 'history_mode':'transcript_reprefill',
                          **self.memory_stats()}
        choice = self.parse_answer(raw, options)
        self._history.append({'question':question, 'options':copy.deepcopy(options), 'raw_output':raw})
        return AnswerResult(raw, choice)

    def answer(self, question, options): return self.answer_turn(question, options, []).raw_output

    def parse_answer(self, raw, options):
        return parse(raw, options, self.config['offline']['thinking'], self._metadata.get('truncated', False))

    def answer_metadata(self): return copy.deepcopy(self._metadata)

    def check_input_budget(self, count):
        if count > self.config['offline']['max_input_tokens']:
            raise ValueError('Input token budget exceeded; no automatic truncation')
        cfg = getattr(self.model, 'config', None)
        for key in ('text_config', 'llm_config'):
            if hasattr(cfg, key): cfg = getattr(cfg, key); break
        context = getattr(cfg, 'max_position_embeddings', None)
        if isinstance(context, int) and count+self.config['max_new_tokens'] > context:
            raise ValueError('Input plus reserved generation exceeds native context; change configuration explicitly')

    def memory_stats(self):
        import resource
        import sys
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        stats = {'cpu_process_peak_rss_bytes':int(peak if sys.platform == 'darwin' else peak*1024)}
        if self.device.type == 'cuda':
            stats.update(gpu_peak_allocated_bytes=self.torch.cuda.max_memory_allocated(self.device),
                         gpu_peak_reserved_bytes=self.torch.cuda.max_memory_reserved(self.device))
        return stats

    def runtime_info(self):
        versions = {}
        for name in ('torch','torchvision','transformers','accelerate','av','flash-attn'):
            try: versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError: versions[name] = None
        gen = getattr(getattr(self.model, 'language_model', self.model), 'generation_config', None)
        return {'adapter':self.config['adapter'], 'protocol':'offline_prefix',
                'versions':versions, 'model_revision':self.config['offline']['revision'],
                'native_generation_config':gen.to_dict() if gen is not None else None,
                'resume':'completed_results_only', 'thinking':self.config['offline']['thinking']}

    def close(self):
        self.release_prefix()
        if hasattr(self,'model'): del self.model
        if hasattr(self,'torch') and self.device.type == 'cuda': self.torch.cuda.empty_cache()
