"""Native Qwen3.5 video processor/generate; no custom model or cache policy."""
import copy
import re
from evaluation.adapters.offline_base import OfflineAdapter, frame_clock
from evaluation.adapters.offline_prompts import messages
from evaluation.adapters.offline_settings import generation
from .parsing import PARSER_VERSION, parse_answer


def normalize_answer_text(raw):
    """Strip only trailing native terminators; retain reasoning and answer text."""
    return re.sub(r'(?:\s*<\|(?:im_end|endoftext)\|>)+\s*$', '', raw).rstrip()


def video_size(processor, frame_count, per_frame_pixels):
    """Qwen3VL longest_edge is a VIDEO pixel budget, despite its name."""
    temporal = processor.temporal_patch_size
    padded_frames = ((frame_count + temporal - 1) // temporal) * temporal
    return {'shortest_edge': processor.size['shortest_edge'],
            'longest_edge': padded_frames * per_frame_pixels}


class Qwen35Adapter(OfflineAdapter):
    def parse_answer(self, raw, options):
        return parse_answer(raw, options, thinking=self.config['offline']['thinking'],
                            truncated=self._metadata.get('truncated', False))

    @classmethod
    def prompt_version(cls, fmt):
        # Input semantics changed: reject resume into old low-resolution runs.
        return cls.__name__+'-offline-per-frame-pixels-final-mcq-v2-'+fmt

    def load(self, config):
        self.initialize(config)
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(config['checkpoint_path'], local_files_only=True)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(config['checkpoint_path'],
            dtype=self.torch.bfloat16, device_map=str(self.device),
            attn_implementation=config['attention_backend'], local_files_only=True).eval()
        self.finish_load()

    def preprocess(self):
        fps, indices = frame_clock(self.audit)
        if len({f.size for f in self.frames}) != 1:
            raise ValueError('Qwen video tensor requires consistent source resolution')
        self.visual = self.np.stack([self.np.asarray(f) for f in self.frames])
        self._video_metadata = {'total_num_frames':max(1, round(self.audit['recorded_duration_sec']*fps)),
            'fps':fps, 'duration':self.audit['recorded_duration_sec'], 'frames_indices':indices}
        self.audit.update(time_metadata='recorded_pts_in_source_fps_units',
            temporal_padding_policy='native_repeat_last', video_metadata=copy.deepcopy(self._video_metadata))

    def generate_answer(self, question, options, history):
        from transformers import LogitsProcessor, LogitsProcessorList
        rows = messages(question, options, history)
        text = self.processor.apply_chat_template(rows, tokenize=False, add_generation_prompt=True,
            enable_thinking=self.config['offline']['thinking'])
        size = video_size(self.processor.video_processor, len(self.frames), self.config['max_pixels'])
        inputs = self.processor(text=[text], videos=[self.visual.copy()], return_tensors='pt',
            videos_kwargs={'do_sample_frames':False, 'video_metadata':[copy.deepcopy(self._video_metadata)],
                           'size':size},
            padding=True).to(self.device)
        count = int(inputs['input_ids'].shape[-1])
        self.check_input_budget(count)
        penalty = self.config['offline']['presence_penalty']
        torch = self.torch
        class PresencePenalty(LogitsProcessor):
            # Matches generated-token presence penalty; does not penalize video/prompt tokens.
            def __call__(self, ids, scores):
                scores = scores.clone()
                for row in range(ids.shape[0]):
                    seen = torch.unique(ids[row, count:])
                    scores[row, seen] -= penalty
                return scores
        kwargs = generation(self.config)
        if penalty: kwargs['logits_processor'] = LogitsProcessorList([PresencePenalty()])
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, **kwargs)
        ids = output[0, count:]
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos,list) else [eos])
        finished = bool(len(ids) and int(ids[-1]) in eos)
        trimmed = ids[:-1] if finished else ids
        raw_decoded = self.processor.tokenizer.decode(trimmed, skip_special_tokens=False)
        raw = normalize_answer_text(raw_decoded)
        grid = inputs.get('video_grid_thw')
        return raw, {'parser_version':PARSER_VERSION,
            'rendered_prompt':text, 'expanded_prompt':self.processor.tokenizer.decode(inputs['input_ids'][0]),
            'raw_decoded_output':raw_decoded,
            'video_pixel_budget':size['longest_edge'], 'per_frame_max_pixels':self.config['max_pixels'],
            'processed_frame_hw':[int(grid[0,1])*self.processor.video_processor.patch_size,
                                  int(grid[0,2])*self.processor.video_processor.patch_size] if grid is not None else None,
            'input_tokens':count, 'generated_tokens':len(ids),
            'truncated':len(ids) >= self.config['max_new_tokens'] and not finished,
            'video_grid_thw':grid.tolist() if grid is not None else None,
            'temporal_padding_frames':int(grid[0,0])*self.processor.video_processor.temporal_patch_size-len(self.frames) if grid is not None else None,
            'generation':{**generation(self.config), 'presence_penalty':penalty}}
