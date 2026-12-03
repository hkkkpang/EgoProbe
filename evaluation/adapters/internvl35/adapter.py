"""Official one-patch video preset and native chat/history API."""
import copy
import sys
from evaluation.adapters.offline_base import OfflineAdapter
from evaluation.adapters.offline_prompts import question_text
from evaluation.adapters.offline_settings import generation
from .parsing import PARSER_VERSION, parse_answer


class InternVL35Adapter(OfflineAdapter):
    @classmethod
    def prompt_version(cls, fmt):
        return cls.__name__+'-'+PARSER_VERSION+'-'+fmt

    def parse_answer(self, raw, options):
        return parse_answer(raw, options, truncated=self._metadata.get('truncated', False))

    def load(self, config):
        self.initialize(config)
        from transformers import AutoModel, AutoTokenizer
        self.model = AutoModel.from_pretrained(config['checkpoint_path'], torch_dtype=self.torch.bfloat16,
            low_cpu_mem_usage=True, trust_remote_code=True, local_files_only=True,
            use_flash_attn=config['attention_backend']=='flash_attention_2').eval().to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(config['checkpoint_path'],
            trust_remote_code=True, use_fast=False, local_files_only=True)
        # Native chat assigns this immutable token id during every call.
        self.model.img_context_token_id = self.tokenizer.convert_tokens_to_ids('<IMG_CONTEXT>')
        self.finish_load()

    def preprocess(self):
        from torchvision import transforms as T
        from torchvision.transforms.functional import InterpolationMode
        size = self.config['offline']['internvl_patch_size']
        transform = T.Compose([T.Resize((size,size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(), T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])
        self.visual = self.torch.stack([transform(f.convert('RGB')) for f in self.frames]).to(self.device,self.torch.bfloat16)
        self.audit.update(patches_per_frame=[1]*len(self.frames), resolution=[size,size],
                          temporal_metadata='frame_order_only_no_clock')

    def extra_state(self):
        return {'img_context_token_id':self.model.img_context_token_id,
                'system_message':self.model.system_message}

    def restore_extra(self, state):
        for k,v in state.items(): setattr(self.model,k,v)

    def generate_answer(self, question, options, history):
        prefix = ''.join(f'Frame{i+1}: <image>\n' for i in range(len(self.frames)))
        native_history = [(prefix+question_text(t['question'],t['options']) if i == 0 else
            question_text(t['question'],t['options']), t['raw_output']) for i,t in enumerate(history)]
        current = (prefix if not history else '')+question_text(question,options)
        # Render with the same official conversation helper for audit/budget checks.
        module = sys.modules[type(self.model).__module__]
        conv = module.get_conv_template(self.model.template)
        conv.system_message = self.model.system_message
        for q,a in native_history:
            conv.append_message(conv.roles[0],q); conv.append_message(conv.roles[1],a)
        conv.append_message(conv.roles[0],current); conv.append_message(conv.roles[1],None)
        rendered = conv.get_prompt()
        expanded = rendered.replace('<image>', '<img>'+'<IMG_CONTEXT>'*self.model.num_image_token+'</img>')
        tokens = len(self.tokenizer(expanded).input_ids)
        self.check_input_budget(tokens)
        kwargs = generation(self.config)
        # The official InternVL generate() sets use_cache=True itself.
        kwargs.pop('use_cache', None)
        with self.torch.inference_mode():
            raw, _ = self.model.chat(self.tokenizer, self.visual.clone(), current, copy.deepcopy(kwargs),
                history=copy.deepcopy(native_history) if native_history else None,
                num_patches_list=[1]*len(self.frames), return_history=True)
        # Native chat returns decoded text, not the generated token sequence.
        # Do not invent an exact token count/truncation flag from re-tokenization.
        return raw, {'rendered_prompt':rendered, 'input_tokens':tokens, 'generated_tokens':None,
            'parser_version':PARSER_VERSION,
            'truncated':None, 'truncation_detection':'native_chat_does_not_expose_token_ids',
            'generation':kwargs, 'visual_tokens':len(self.frames)*self.model.num_image_token}
