"""StreamingVLM-specific state and inference."""
import copy
import math
import random
import sys
from pathlib import Path
from contextlib import contextmanager

from evaluation.adapters.base import StreamingAdapter, AnswerResult
from .prompt import VERSION, mcq, parse_option
from .state import rng_state, restore_rng, auxiliary_state, restore_auxiliary


class StreamingVLMAdapter(StreamingAdapter):
    supports_multi_turn = True
    supports_checkpoint = True

    @classmethod
    def video_input_requirements(cls, model, protocol):
        from .settings import input_requirements
        return input_requirements(model)

    @staticmethod
    def prompt_version(qa_format):
        return VERSION + ':' + qa_format

    def load(self, config):
        self.config = copy.deepcopy(config)
        root = Path(config['upstream_path']).resolve()
        if not (root/'streaming_vlm/inference/qwen2_5/patch_model.py').is_file():
            raise ValueError('Expected official StreamingVLM repository root')
        existing = sys.modules.get('streaming_vlm')
        if existing is not None:
            paths = list(getattr(existing, '__path__', []))
            if not paths or not all(Path(p).resolve().is_relative_to(root) for p in paths):
                raise RuntimeError('Conflicting streaming_vlm import; use a fresh process')
        sys.path.insert(0, str(root))
        import torch
        import numpy as np
        import transformers
        # Upstream's infer_requirements and generation internals target 4.52.4;
        # env_infer.sh has an older, incompatible 4.51.3 recommendation.
        if transformers.__version__ != '4.52.4':
            raise RuntimeError('Use the isolated StreamingVLM environment with transformers==4.52.4')
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        import qwen_vl_utils.vision_process as vision_process
        # Configure the native FPS input before its positional helper imports it.
        fps = config['video_input']['fps']
        vision_process.FPS = fps
        # Same official preprocessing module used by inference.py. Do not load
        # its demo or invoke its noncausal video reader.
        sys.path.insert(0, str(root/'streaming_vlm/livecc_utils/src'))
        from livecc_utils.video_process_patch import _spatial_resize_video
        if not Path(_spatial_resize_video.__code__.co_filename).resolve().is_relative_to(root):
            raise RuntimeError('Conflicting livecc_utils import; use a fresh process')
        from streaming_vlm.inference.qwen2_5.patch_model import convert_qwen2_5_to_streaming
        from streaming_vlm.inference.qwen2_5 import pos_emb
        if pos_emb.FPS != fps:
            raise RuntimeError('Native FPS was imported with a different value; use a fresh process')
        from .engine import IncrementalEngine
        self.torch, self.np = torch, np
        self.device = torch.device(config['device'])
        if self.device.type != 'cuda' or not torch.cuda.is_available():
            raise RuntimeError('StreamingVLM requires CUDA and flash-attn; no replay/CPU fallback')
        torch.cuda.set_device(self.device)
        if config['dtype'] == 'bfloat16' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('Selected GPU does not support BF16')
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            config['checkpoint_path'], local_files_only=True, torch_dtype=getattr(torch, config['dtype']),
            device_map={'': str(self.device)}, attn_implementation='flash_attention_2').eval()
        self.model = convert_qwen2_5_to_streaming(self.model)
        self.processor = AutoProcessor.from_pretrained(config['checkpoint_path'], local_files_only=True, use_fast=False)
        if self.processor.image_processor.temporal_patch_size != 2:
            raise ValueError('Expected two-frame temporal patch')
        tok = self.processor.tokenizer
        for text, expected in [('<|im_start|>previous text\n', [151644,19702,1467,198]),
                               ('<|im_start|>assistant\n', [151644,77091,198]),
                               ('<|im_start|>user\n', [151644,872,198]),
                               ('<|im_end|>', [151645])]:
            if tok.encode(text, add_special_tokens=False) != expected:
                raise ValueError('Unsupported Qwen tokenizer layout')
        self.engine = IncrementalEngine(self.model, self.processor, config)
        self.engine.preprocess_video = _spatial_resize_video
        self.native_video_budget = {key: _spatial_resize_video.__globals__[key] for key in (
            'VIDEO_MAX_PIXELS', 'VIDEO_MIN_PIXELS', 'VIDEO_TOTAL_PIXELS', 'FRAME_FACTOR', 'IMAGE_FACTOR')}
        self.reset()

    def reset(self):
        random.seed(self.config['seed'])
        self.np.random.seed(self.config['seed'])
        self.torch.manual_seed(self.config['seed'])
        self.torch.cuda.manual_seed(self.config['seed'])
        self.engine.reset()
        self.observed_frames = self.padding_frames = 0
        self.last_timestamp = None
        self._branch = False
        self._history = []
        self._answer_metadata = {}

    def observe(self, frames, timestamps):
        from .settings import input_requirements
        size = input_requirements(self.config)['chunk_frames']
        if not frames or len(frames) != len(timestamps) or len(frames) > size:
            raise ValueError('Invalid timestamped model chunk')
        if any(not math.isfinite(x) or x < 0 for x in timestamps) or timestamps != sorted(set(timestamps)):
            raise ValueError('Invalid timestamps')
        if self.last_timestamp is not None and timestamps[0] <= self.last_timestamp:
            raise ValueError('Observation must advance logical time')
        if len(frames) != size and not self._branch:
            raise ValueError('Incomplete chunk is allowed only in an isolated answer branch')
        padding = len(frames) % 2
        self.engine.observe(list(frames) + ([frames[-1]] if padding else []), timestamps)
        self.observed_frames += len(frames)
        self.padding_frames += padding
        self.last_timestamp = timestamps[-1]
        if not self._branch and self.engine.chunks % 128 == 0:
            stats = self.memory_stats()
            print(f'StreamingVLM observed chunks={self.engine.chunks}; '
                  f'kv_tokens={stats["kv_tokens"]}; cpu_rss_bytes={stats["cpu_rss_bytes"]}; '
                  f'gpu_allocated_bytes={stats["gpu_allocated_bytes"]}', flush=True)

    @contextmanager
    def answer_context(self):
        if self._branch:
            raise RuntimeError('Nested answer branches are unsupported')
        original = self.engine.export()
        auxiliary = auxiliary_state(self.engine.model)
        counters = (self.observed_frames, self.padding_frames, self.last_timestamp)
        rng = rng_state(self.torch, self.np, self.device)
        debug = self.config.get('debug_generation', False)
        if debug:
            from .diagnostics import emit
            emit('branch_before', observed_frames=self.observed_frames, last_timestamp=self.last_timestamp)
        self.engine.restore(self.engine.snapshot())
        self._branch, self._history = True, []
        self._answer_metadata = {}
        try:
            yield
        finally:
            self.engine.restore(original)
            restore_auxiliary(self.engine.model, auxiliary)
            self.observed_frames, self.padding_frames, self.last_timestamp = counters
            restore_rng(rng, self.torch, self.np, self.device)
            self._branch, self._history = False, []
            self._answer_metadata = {}
            if debug:
                emit('branch_restored', observed_frames=self.observed_frames, last_timestamp=self.last_timestamp)

    def answer_turn(self, question, options, history):
        if not self._branch or history != self._history:
            raise ValueError('Answer requires isolated branch and exact in-branch history')
        if self.config.get('debug_generation', False):
            from .diagnostics import emit
            emit('qa_begin', question=question, options=options,
                 round_index=len(history)+1, last_timestamp=self.last_timestamp)
        self._answer_metadata = {}
        if self.config['answer_mode'] == 'option_logits':
            raw, self._answer_metadata = self.engine.answer_options(mcq(question, options), len(options))
        else:
            raw = self.engine.answer(mcq(question, options))
            self._answer_metadata = {'answer_mode': 'free_generation'}
        if self.config.get('debug_generation', False):
            emit('qa_decoded', raw_output=raw, predicted_option_id=parse_option(raw, options))
        self._history.append({'question': question, 'options': copy.deepcopy(options), 'raw_output': raw})
        return AnswerResult(raw, parse_option(raw, options))

    def answer(self, question, options):
        return self.answer_turn(question, options, []).raw_output

    def answer_metadata(self):
        return copy.deepcopy(self._answer_metadata)

    def parse_answer(self, raw_output, options):
        return parse_option(raw_output, options)

    def save_checkpoint(self, directory):
        from .checkpoint import save
        return save(self, directory)

    def load_checkpoint(self, directory, metadata):
        from .checkpoint import load
        load(self, directory, metadata)

    def memory_stats(self):
        cache = self.engine.cache
        tensors = [] if cache is None else cache.key_cache+cache.value_cache
        rss = None
        status = Path('/proc/self/status')
        if status.is_file():
            for line in status.read_text().splitlines():
                if line.startswith('VmRSS:'):
                    rss = int(line.split()[1])*1024
        return {'observed_frames': self.observed_frames, 'padding_frames': self.padding_frames,
                'cpu_rss_bytes': rss,
                'retained_video_chunks': len(self.engine.recent_video),
                'native_grid_rows': (0 if self.engine.args.video_grid_thw is None else len(self.engine.args.video_grid_thw)),
                'native_previous_text_chars': len(self.engine.history[0]['content']) if self.engine.history else 0,
                'kv_tokens': cache.get_seq_length() if cache else 0,
                'kv_bytes': sum(x.numel()*x.element_size() for x in tensors),
                'commentary_tokens_total': self.engine.commentary_tokens,
                'gpu_allocated_bytes': self.torch.cuda.memory_allocated(self.device),
                'gpu_reserved_bytes': self.torch.cuda.memory_reserved(self.device),
                'gpu_peak_allocated_bytes': self.torch.cuda.max_memory_allocated(self.device)}

    def runtime_info(self):
        import transformers
        return {'adapter': 'streaming_vlm', 'torch': self.torch.__version__,
                'answer_mode': self.config['answer_mode'],
                'transformers': transformers.__version__, 'position_mode': self.config['streaming']['pos_mode'],
                'native_rope_fps': self.config['video_input']['fps'], 'explicit_time_text': True,
                'video_input': copy.deepcopy(self.config['video_input']),
                'native_video_budget': self.native_video_budget,
                'processor_pixels': {'min': self.processor.image_processor.min_pixels,
                                     'max': self.processor.image_processor.max_pixels},
                'clock_exposure': 'native_chunk_time',
                'gpu': self.torch.cuda.get_device_name(self.device),
                'window_size': self.config['streaming']['window_size'],
                'text_round': self.config['streaming']['text_round']}

    def close(self):
        if hasattr(self, 'engine'):
            self.engine.reset()
            del self.engine, self.model, self.processor
