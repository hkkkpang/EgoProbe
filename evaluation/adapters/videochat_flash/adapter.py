"""Native processor, template, connector and generate; no model monkeypatch."""
import copy
import importlib
import random
import time
from evaluation.adapters.offline_base import OfflineAdapter
from evaluation.adapters.streaming_vlm.state import restore_auxiliary
from .sampling import sample
from .prompting import conversation
from .parsing import parse_answer, PARSER_VERSION

# Mutated by official multimodal preparation. Restore between independent QA.
MUTABLE = ('llm_compress_type','llm_compress_layer_list','llm_image_token_ratio_list',
    'first_image_token_position','text_prompt_lens','num_image_token_lens',
    'image_token_posi','prompt_len','image_tokens')


class VideoChatFlashAdapter(OfflineAdapter):
    def load(self, config):
        self.initialize(config)
        from transformers import AutoModel, AutoTokenizer
        self.model = AutoModel.from_pretrained(config['checkpoint_path'],trust_remote_code=True,
            local_files_only=True,torch_dtype=self.torch.bfloat16,
            attn_implementation='flash_attention_2').eval().to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(config['checkpoint_path'],
            trust_remote_code=True,local_files_only=True)
        self.native = importlib.import_module(type(self.model).__module__)
        self.mm_utils = importlib.import_module(self.native.__package__+'.mm_utils')
        cfg = self.model.config
        for k,v in {'mm_local_num_frames':4,'mm_projector_type':'tome16_mlp_hd64',
            'mm_patch_merge_type':'spatial_nopad','mm_newline_position':'nothing',
            'tokenizer_model_max_length':32768}.items():
            if getattr(cfg,k,None) != v: raise ValueError(f'Unexpected native config: {k}')
        cfg.mm_llm_compress = False
        if self.tokenizer.pad_token_id is None: self.tokenizer.pad_token_id = 151643
        self.finish_load()

    def prepare_prefix(self, media, query, seed, stop_check=lambda:None):
        self.release_prefix()
        restore_auxiliary(self.model,copy.deepcopy(self._initial_aux))
        random.seed(seed); self.np.random.seed(seed); self.torch.manual_seed(seed)
        if self.device.type == 'cuda': self.torch.cuda.manual_seed_all(seed)
        self.frames,self.audit = sample(media,query,self.config['offline']['num_frames'],
            self.mm_utils.get_frame_indices,stop_check)
        begin = time.perf_counter()
        if self.device.type == 'cuda': self.torch.cuda.reset_peak_memory_stats(self.device)
        self.preprocess()
        self.audit.update(preprocess_sec=time.perf_counter()-begin,
            preparation_resources=self.memory_stats(),prefix_seed=seed)
        stop_check()
        return copy.deepcopy(self.audit)

    def preprocess(self):
        pixels = self.np.stack([self.np.asarray(f) for f in self.frames])
        processor = self.model.get_vision_tower().image_processor
        self.visual = processor.preprocess(pixels,return_tensors='pt')['pixel_values'].to(
            self.device,self.model.model.dtype)
        self.audit.update(processed_shape=list(self.visual.shape),
            temporal_metadata='native_prefix_duration_and_frame_count',mm_llm_compress=False)

    def extra_state(self):
        return {k:copy.deepcopy(getattr(self.model.model,k)) for k in MUTABLE if hasattr(self.model.model,k)}

    def parse_answer(self, raw, options):
        return parse_answer(raw, options, truncated=self._metadata.get('truncated', False))

    def restore_extra(self, state):
        for k in MUTABLE:
            if k in state: setattr(self.model.model,k,state[k])
            elif hasattr(self.model.model,k): delattr(self.model.model,k)

    def generate_answer(self, question, options, history):
        n = self.native
        prompt,stop = conversation(n,self.audit['time_message'],question,options,history)
        ids = n.tokenizer_image_token(prompt,self.tokenizer,n.IMAGE_TOKEN_INDEX,
            return_tensors='pt').unsqueeze(0).to(self.device)
        # Pinned projector emits 16 tokens/frame. Fail before native silent truncation.
        if int((ids == n.IMAGE_TOKEN_INDEX).sum()) != 1: raise ValueError('Expected one video placeholder')
        count = int(ids.shape[-1])-1+16*len(self.frames)
        self.check_input_budget(count)
        mask = ids.ne(self.tokenizer.pad_token_id).long()
        criteria = n.KeywordsStoppingCriteria([stop],self.tokenizer,ids)
        kwargs = {'do_sample':False,'temperature':0.0,'top_p':0.1,'num_beams':1,
                  'max_new_tokens':self.config['max_new_tokens']}
        with self.torch.inference_mode():
            output = self.model.generate(inputs=ids,images=[self.visual.clone()],attention_mask=mask,
                modalities=['video'],image_sizes=[(self.frames[0].height,self.frames[0].width)],
                use_cache=True,stopping_criteria=[criteria],**kwargs)
        raw = self.tokenizer.batch_decode(output,skip_special_tokens=True)[0].strip()
        stop_ended = bool(stop and raw.endswith(stop))
        if stop_ended: raw = raw[:-len(stop)].strip()
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos,list) else [eos]
        generated = int(output.shape[-1])  # Official generate uses inputs_embeds, no input-id prefix.
        finished = stop_ended or bool(generated and int(output[0,-1]) in eos)
        return raw, {'rendered_prompt':prompt,'input_tokens':count,'visual_tokens':16*len(self.frames),
            'generated_tokens':generated,'truncated':generated >= kwargs['max_new_tokens'] and not finished,
            'generation':kwargs,'mm_llm_compress':False,'processor':'native',
            'parser_version':PARSER_VERSION}
