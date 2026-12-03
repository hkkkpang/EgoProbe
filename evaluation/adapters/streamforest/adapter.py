"""Lifecycle adaptation of upstream generate_online; native memory stays untouched."""
import copy
from contextlib import contextmanager
from pathlib import Path
import math
import random

from evaluation.adapters.base import StreamingAdapter, AnswerResult
from . import checkpoint, native, prompt, settings, state


class StreamForestAdapter(StreamingAdapter):
    supports_multi_turn=True
    supports_checkpoint=True

    @classmethod
    def video_input_requirements(cls,model,protocol): return settings.input_requirements(model)

    @classmethod
    def additional_model_paths(cls,model):
        if not model.get('vision_checkpoint_path'):
            raise ValueError('Explicit local vision_checkpoint_path is required for weight identity tracking')
        return {'vision':model['vision_checkpoint_path']}

    @classmethod
    def prompt_version(cls,qa_format): return prompt.VERSION

    def load(self,config):
        import torch
        import numpy as np
        import transformers
        self.torch,self.np,self.config=torch,np,copy.deepcopy(config)
        self.device=torch.device(config['device'])
        if self.device!=torch.device('cuda:0') or not torch.cuda.is_available():
            raise ValueError('Initial StreamForest deployment requires cuda:0')
        if transformers.__version__!='4.46.0': raise ValueError('Use official StreamForest transformers==4.46.0 environment')
        import flash_attn
        self.native=native.load_modules(config['upstream_path'])
        if not Path(config['checkpoint_path']).is_dir(): raise ValueError('Missing local model weights')
        # Resolve auxiliary weights to a local directory before loading; no implicit downloads.
        from transformers import AutoConfig
        cfg=AutoConfig.from_pretrained(config['checkpoint_path'],local_files_only=True)
        settings.validate_native(cfg)
        vision=config.get('vision_checkpoint_path') or getattr(cfg,'mm_vision_tower',None)
        if not vision or not Path(vision).is_dir() or 'siglip' not in str(vision).lower():
            raise ValueError('Set vision_checkpoint_path to local official SigLIP weights (path must contain siglip)')
        self._vision_path=str(Path(vision).resolve())
        random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
        self.tokenizer,self.model,self.processor,self.context_len=self.native['builder'].load_pretrained_model(
            config['checkpoint_path'],None,'StreamForest-Qwen2-7B',multimodal=True,
            device_map={'':'cuda:0'},attn_implementation=config['attention_backend'],
            overwrite_config={'mm_vision_tower':self._vision_path},local_files_only=True)
        self.model.to(device=self.device,dtype=torch.float16).eval()
        if not isinstance(self.model,self.native['language'].LlavaQwenForCausalLM):
            raise ValueError('Expected official LlavaQwenForCausalLM')
        if self.model.get_vision_tower().__class__.__name__!='SigLipVisionTower':
            raise ValueError('Initial adapter requires frame-independent native SigLIP tower')
        settings.validate_native(self.model.config)
        if self.tokenizer.pad_token_id is None: self.tokenizer.pad_token_id=151643
        self._branch=False
        self.reset()

    def reset(self):
        if self._branch: raise ValueError('Cannot reset inside QA')
        cfg=self.model.get_vision_tower().config
        self.manager=self.native['memory'].MemoryManager(cfg.hidden_size,cfg.num_attention_heads,
                                                        **copy.deepcopy(settings.MEMORY))
        self.memory_tokens=self.latest_pixels=self.image_size=None
        self.observed_frames=0; self.last_timestamp=None

    def observe(self,frames,timestamps):
        if self._branch or len(frames)!=1 or len(timestamps)!=1: raise ValueError('Single-frame persistent observation required')
        stamp=timestamps[0]
        if not math.isfinite(stamp) or stamp<0 or (self.last_timestamp is not None and stamp<=self.last_timestamp):
            raise ValueError('Invalid observation time')
        frame=self.np.asarray(frames[0])
        if frame.ndim!=3 or frame.shape[-1]!=3 or frame.dtype!=self.np.uint8: raise ValueError('Expected RGB uint8')
        with self.torch.inference_mode():
            pixels=self.processor.preprocess([frame],return_tensors='pt')['pixel_values'].to(self.device,dtype=self.model.dtype)
            features=self.model.get_vision_tower()(pixels)
            if features.ndim!=3 or features.shape[0]!=1 or features.shape[-1]!=self.manager.hidden_size:
                raise ValueError('Unexpected native vision features')
            self.manager.update(features[0])
            self.memory_tokens=self.manager.get_memory_tokens()
        self.latest_pixels=pixels; self.image_size=tuple(int(x) for x in frame.shape[:2])
        self.observed_frames+=1; self.last_timestamp=stamp

    @contextmanager
    def answer_context(self):
        if self._branch: raise ValueError('Nested answer branch')
        original=state.export(self)
        saved_rng=state.rng(self.torch,self.np,self.device)
        rotary=state.rotary_state(self.model,self.torch)
        llm=self.model.get_model()
        names=('llm_compress_type','llm_compress_layer_list','llm_image_token_ratio_list')
        aux={k:copy.deepcopy(getattr(llm,k)) for k in names if hasattr(llm,k)}
        state.install(self,state.clone(original,self.torch))
        self._branch=True
        try: yield
        finally:
            state.install(self,original)
            state.restore_rng(saved_rng,self.torch,self.np,self.device)
            state.restore_rotary(self.model,rotary)
            for k in names:
                if k in aux: setattr(llm,k,aux[k])
                elif hasattr(llm,k): delattr(llm,k)
            self._branch=False

    def answer(self,question,options):
        return self.answer_turn(question,options,[]).raw_output

    def answer_turn(self,question,options,history):
        if not self._branch or self.memory_tokens is None: raise ValueError('Answer requires observed memory in isolated branch')
        with self.torch.inference_mode():
            raw=native.generate(self,prompt.render(self,question,options,history))
        return AnswerResult(raw,prompt.parse(raw,options))

    def parse_answer(self,raw_output,options): return prompt.parse(raw_output,options)
    def save_checkpoint(self,directory): return checkpoint.save(self,directory)
    def load_checkpoint(self,directory,metadata): return checkpoint.load(self,directory,metadata)

    def memory_stats(self):
        return dict(observed_frames=self.observed_frames,long_memory_tokens=self.manager.long_memory_current_tokens,
                    long_events=len(self.manager.memory_long),short_frames=len(self.manager.memory_short),
                    current_frames=len(self.manager.memory_now),
                    visual_tokens=0 if self.memory_tokens is None else self.memory_tokens.shape[1],
                    gpu_allocated_bytes=self.torch.cuda.memory_allocated(self.device),
                    gpu_peak_allocated_bytes=self.torch.cuda.max_memory_allocated(self.device))

    def runtime_info(self):
        import transformers
        return dict(torch=self.torch.__version__,transformers=transformers.__version__,
                    gpu=self.torch.cuda.get_device_name(self.device),native_path='generate_online',
                    memory_policy=copy.deepcopy(settings.MEMORY),vision_path=self._vision_path,
                    native_core_unmodified=True,sampling='causal_1fps_not_prefix_uniform',
                    answer_readout='native_greedy_generation',persistent_question_history=False)

    def close(self):
        for name in ('model','manager','memory_tokens','latest_pixels'):
            if hasattr(self,name): delattr(self,name)
        if hasattr(self,'torch'): self.torch.cuda.empty_cache()
