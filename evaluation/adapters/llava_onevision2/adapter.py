"""Official frame preprocessing with explicit temporal metadata restoration.

Upstream accepts predecoded frames but assigns dense 0,1,... second timestamps.
The small processor wrapper replaces only those input coordinates with the
sampled recorded-time coordinates, using the upstream patch-position builder.
No codec path, video encoder, model forward, or generation algorithm is changed.
"""
import sys
import json
from evaluation.adapters.offline_base import OfflineAdapter, frame_clock
from evaluation.adapters.offline_prompts import messages
from evaluation.adapters.offline_settings import generation
from .parsing import PARSER_VERSION, parse_answer


def configure_pixel_budget(processor, max_pixels):
    """Synchronize legacy attributes and the Transformers 5.x resize size.

    Predecoded frames use video_processor.image_processor directly, bypassing
    the video-file resize path. Keep its actual resize budget in sync too.
    """
    max_pixels = int(max_pixels)
    if max_pixels <= 0:
        raise ValueError('LLaVA max_pixels must be positive')
    video = processor.video_processor
    seen = set()
    for image in (processor.image_processor, video.image_processor):
        if id(image) in seen:
            continue
        seen.add(id(image))
        size = dict(getattr(image, 'size', {}) or {})
        minimum = size.get('shortest_edge', getattr(image, 'min_pixels', None))
        if minimum is None or not 0 < minimum <= max_pixels:
            raise ValueError(f'LLaVA pixel budget incompatible with native min_pixels: {minimum}; max_pixels={max_pixels}')
        size.update(shortest_edge=minimum, longest_edge=max_pixels)
        image.size = size
        image.min_pixels = minimum
        image.max_pixels = max_pixels
    video.min_pixels = video.image_processor.min_pixels
    video.max_pixels = max_pixels


class TimestampedVideoProcessor:
    def __init__(self, native, fps, coordinates, timestamps):
        object.__setattr__(self, 'native', native)
        object.__setattr__(self, 'coordinates', coordinates)
        object.__setattr__(self, 'timestamps', timestamps)

    def __getattr__(self, name): return getattr(self.native, name)

    def __setattr__(self, name, value): setattr(self.native, name, value)

    def __call__(self, *args, **kwargs):
        result = self.native(*args, **kwargs)
        if result['video_grid_thw'].shape[0] != 1 or int(result['video_grid_thw'][0,0]) != len(self.timestamps):
            raise ValueError('Native processor altered selected frame count')
        module = sys.modules[type(self.native).__module__]
        result['frame_timestamps'] = [list(self.timestamps)]
        result['patch_positions'] = module.build_patch_positions(result['video_grid_thw'],
            spatial_merge_size=self.native.spatial_merge_size, frame_indices=[self.coordinates])
        return result


class LlavaOneVision2Adapter(OfflineAdapter):
    def parse_answer(self, raw, options):
        return parse_answer(raw, options, truncated=self._metadata.get('truncated', False))

    def load(self, config):
        self.initialize(config)
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.processor = AutoProcessor.from_pretrained(config['checkpoint_path'],
            trust_remote_code=True, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(config['checkpoint_path'],
            trust_remote_code=True, dtype=self.torch.bfloat16, device_map=str(self.device),
            attn_implementation=config['attention_backend'], local_files_only=True).eval()
        configure_pixel_budget(self.processor, config['max_pixels'])
        self.finish_load()

    def preprocess(self):
        fps, coordinates = frame_clock(self.audit)
        self._coordinates = [round(x) for x in coordinates]
        self._fps = fps
        self.audit.update(backend='frames', temporal_mapping='rounded_recorded_pts_in_source_fps_units',
            native_frame_coordinates=self._coordinates,
            max_temporal_rounding_sec=max(abs(a-b)/fps for a,b in zip(coordinates,self._coordinates)))

    def generate_answer(self, question, options, history):
        text = self.processor.apply_chat_template(messages(question,options,history),
            tokenize=False, add_generation_prompt=True)
        native = self.processor.video_processor
        self.processor.video_processor = TimestampedVideoProcessor(native, self._fps,
            self._coordinates, [r['recorded_sec'] for r in self.audit['samples']])
        try:
            inputs = self.processor(text=[text], videos=[[f.copy() for f in self.frames]],
                video_backend='frames', return_tensors='pt', padding=True)
        finally:
            self.processor.video_processor = native
        count = int(inputs['input_ids'].shape[-1])
        grid = inputs['image_grid_thw'].tolist()
        diagnostic = {'parser_version':PARSER_VERSION, 'input_tokens':count,
            'max_input_tokens':self.config['offline']['max_input_tokens'],
            'reserved_generation_tokens':self.config['max_new_tokens'],
            'image_grid_thw':grid,
            'effective_image_size':dict(native.image_processor.size),
            'per_frame_max_pixels':self.config['max_pixels'],
            'input_version':'llava-frame-pixel-budget-v2'}
        try:
            self.check_input_budget(count)
        except ValueError as exc:
            # Dialogue failures preserve the exception message even when no
            # answer metadata is returned. Check before transferring to GPU.
            raise ValueError(f'{exc}; llava_input={json.dumps(diagnostic, sort_keys=True)}') from exc
        inputs = {k:v.to(self.device) if hasattr(v,'to') else v for k,v in inputs.items()}
        kwargs = generation(self.config)
        with self.torch.inference_mode(): output = self.model.generate(**inputs, **kwargs)
        ids = output[0,count:]
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos,list) else [eos])
        finished = bool(len(ids) and int(ids[-1]) in eos)
        raw = self.processor.tokenizer.decode(ids, skip_special_tokens=True)
        return raw, {**diagnostic, 'rendered_prompt':text, 'expanded_prompt':self.processor.tokenizer.decode(inputs['input_ids'][0]),
            'input_tokens':count, 'generated_tokens':len(ids),
            'truncated':len(ids) >= self.config['max_new_tokens'] and not finished,
            'image_grid_thw':inputs['image_grid_thw'].tolist(), 'generation':kwargs}
