"""Thin session around the official streaming loop; no custom KV algorithm.

Native KV helpers are extracted into this adapter's kv_management module.
Video I/O and QA scheduling belong to the harness. The time label reports only
observed frames; observation instructions occur in the first chunk only.
"""
import copy


class IncrementalEngine:
    def __init__(self, model, processor, config):
        import torch
        from streaming_vlm.inference.streaming_args import StreamingArgs
        from .kv_management import process_past_kv
        from streaming_vlm.utils.get_qwen_range import SYSTEM_PROMPT_OFFSET, TOKEN_IDS
        self.torch, self.Args, self.prune = torch, StreamingArgs, process_past_kv
        self.offset, self.token_ids = SYSTEM_PROMPT_OFFSET, TOKEN_IDS
        self.model, self.processor, self.config = model, processor, config
        self.device, self.settings = model.device, config['streaming']
        self.assistant_start_bias = len(processor(text="<|im_start|>assistant\n")['input_ids'][0])
        self.assistant_end_bias = len(processor(text=" ...<|im_end|>")['input_ids'][0])
        self.reset()

    def reset(self):
        self.ids = self.cache = None
        self.history = []
        self.recent_video = []
        self.recent_pixels = []
        self.chunks = 0
        self.last_commentary = ''
        self.commentary_tokens = 0
        self.args = self.Args(pos_mode=self.settings['pos_mode'], all_text=False)
        self.model.model.rope_deltas = None

    def _prune(self):
        self.cache, self.ids, self.recent_video, self.recent_pixels = self.prune(
            past_key_values=self.cache, i=self.chunks,
            text_round=self.settings['text_round'], visual_round=self.settings['window_size'],
            full_conversation_history=self.history, prev_generated_ids=self.ids,
            assistant_start_bias=self.assistant_start_bias,
            assistant_end_bias=self.assistant_end_bias,
            recent_video_window_clips=self.recent_video,
            recent_pixel_values_videos=self.recent_pixels,
            text_sink=self.settings['text_sink'], text_sliding_window=self.settings['text_sliding_window'])

    def _append_user(self, content):
        if self.ids is None:
            # No sports title, source metadata or GT previous text.
            self.history = [{'role': 'previous text', 'content': ''},
                            {'role': 'user', 'content': content}]
            return self.processor.apply_chat_template(self.history, tokenize=False, add_generation_prompt=True)
        self.history.append({'role': 'user', 'content': content})
        text = self.processor.apply_chat_template(
            [{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True)
        # Same serialization used by official inference.py.
        return '\n' + text[self.offset:]

    def _generate(self, inputs, observation):
        t = self.torch
        if self.ids is not None:
            if self.ids[:, -1].item() != self.token_ids["\n"]:
                inputs['input_ids'] = t.cat([self.ids, inputs['input_ids']], dim=1)
            else:
                inputs['input_ids'] = t.cat([self.ids, inputs['input_ids'][:, 1:]], dim=1)
            inputs['attention_mask'] = t.ones_like(inputs['input_ids'])
        if self.args.pos_mode == 'shrink':
            self.args.input_ids = inputs['input_ids']
            if observation:
                if self.chunks == 0:
                    self.args.video_grid_thw = inputs['video_grid_thw']
                    self.args.second_per_grid_ts = inputs.get('second_per_grid_ts')
                else:
                    self.args.video_grid_thw = t.cat([self.args.video_grid_thw, inputs['video_grid_thw']], dim=0)
                    self.args.second_per_grid_ts = (t.cat([
                        self.args.second_per_grid_ts, inputs['second_per_grid_ts']], dim=0)
                        if 'second_per_grid_ts' in inputs else None)
        n = inputs['input_ids'].shape[1]
        debug = self.config.get('debug_generation', False) and not observation
        debug_input = inputs['input_ids'].clone() if debug else None
        kwargs = {'do_sample': False, 'max_new_tokens': self.config['max_new_tokens']}
        if observation:
            kwargs.update(max_new_tokens=self.settings['observation_max_new_tokens'],
                          do_sample=self.settings['observation_do_sample'],
                          repetition_penalty=self.settings['observation_repetition_penalty'])
            if kwargs['do_sample']:
                kwargs['temperature'] = self.settings['observation_temperature']
        with t.inference_mode():
            output = self.model.generate(**inputs, past_key_values=self.cache,
                use_cache=True, return_dict_in_generate=True, streaming_args=self.args,
                pad_token_id=151645, **kwargs)
        generated_ids = output.sequences
        if debug:
            from .diagnostics import emit, generation_report
            emit('qa_generation', chunks=self.chunks,
                 **generation_report(self.processor, t, debug_input, generated_ids))
        if generated_ids[0, -1].item() != 151645:
            generated_ids = t.cat([generated_ids, t.tensor([[151645]], device=self.device)], dim=1)
        raw = self.processor.batch_decode(generated_ids[:, n:], skip_special_tokens=True)[0]
        self.cache = output.past_key_values
        self.ids = generated_ids.clone()
        self.history.append({'role': 'assistant', 'content': raw})
        if observation:
            self.commentary_tokens += generated_ids.shape[1]-n
            self.last_commentary = raw
        return raw

    def observe(self, frames, timestamps):
        import numpy as np
        from evaluation.adapters.streaming_vlm.prompt import OBSERVATION, time_label
        self._prune()
        # Native reader produces a [T,C,H,W] uint8 tensor; no whole-video load.
        video = self.torch.stack([self.torch.as_tensor(
            np.asarray(f).copy()).permute(2,0,1) for f in frames])
        video = self.preprocess_video(video)
        self.recent_video.append(video)
        content = [{'type': 'text', 'text': time_label(timestamps)},
                   {'type': 'video', 'video': 'observed_chunk'}]
        if self.chunks == 0:
            content.append({'type': 'text', 'text': OBSERVATION})
        text = self._append_user(content)
        inputs = self.processor(text=[text], videos=video,
                                return_tensors='pt', padding=True).to(self.device)
        self.recent_pixels.append(inputs['pixel_values_videos'])
        raw = self._generate(inputs, observation=True)
        self.chunks += 1
        return raw

    def answer(self, text):
        # Native chat/generate, but current QA lives only in an answer branch.
        rendered = self._append_user([{'type': 'text', 'text': text}])
        inputs = self.processor(text=[rendered], return_tensors='pt', padding=True).to(self.device)
        return self._generate(inputs, observation=False)

    def answer_options(self, text, count):
        from .option_logits import answer_options
        return answer_options(self, text, count)

    def export(self):
        cache = None if self.cache is None else {
            'key': self.cache.key_cache, 'value': self.cache.value_cache,
            'positions': self.cache.position_ids_cache, 'seen': self.cache._seen_tokens}
        return {'ids': self.ids, 'cache': cache,
                'history': self.history, 'recent_video': self.recent_video,
                'recent_pixels': self.recent_pixels, 'streaming_args': vars(self.args).copy(),
                'chunks': self.chunks, 'last_commentary': self.last_commentary,
                'commentary_tokens': self.commentary_tokens,
                'rope_deltas': self.model.model.rope_deltas}

    def restore(self, state):
        from streaming_vlm.inference.generate.streaming_cache import StreamingCache
        self.ids = state['ids']
        self.history, self.recent_video, self.recent_pixels = state['history'], state['recent_video'], state['recent_pixels']
        self.chunks = state['chunks']
        self.last_commentary, self.commentary_tokens = state['last_commentary'], state['commentary_tokens']
        self.model.model.rope_deltas = state['rope_deltas']
        self.args = self.Args(pos_mode=self.settings['pos_mode'], all_text=False)
        self.args.__dict__.update(state['streaming_args'])
        self.cache = None
        if state['cache'] is not None:
            self.cache = StreamingCache()
            c = state['cache']
            self.cache.key_cache, self.cache.value_cache = c['key'], c['value']
            self.cache.position_ids_cache, self.cache._seen_tokens = c['positions'], c['seen']

    def snapshot(self):
        return copy.deepcopy(self.export())
