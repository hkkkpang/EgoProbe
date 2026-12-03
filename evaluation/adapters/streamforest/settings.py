"""Pinned online-demo policy, not the different bulk-evaluation projector policy."""
import math

MEMORY = dict(st_memory_windows=[1, 6], st_memory_tokens=[64, 16],
              event_split_window=4, long_memory_tokens_per_frame=16,
              long_memory_tokens_quota=800)
DEFAULTS = dict(dtype='float16', max_pixels=None, max_new_tokens=32,
                attention_backend='flash_attention_2', seed=0,
                vision_checkpoint_path=None,
                video_input=dict(fps=1.0, chunk_frames=1, preprocessing='native'),
                streamforest=dict(native_path='generate_online', time_msg='none'))


def input_requirements(model):
    v = model['video_input']
    if (set(v) != set(DEFAULTS['video_input']) or type(v['fps']) not in (int,float)
            or not math.isfinite(v['fps']) or v['fps'] != 1.0
            or type(v['chunk_frames']) is not int or v['chunk_frames'] != 1
            or v['preprocessing'] != 'native'):
        raise ValueError('StreamForest initial input policy: causal 1 FPS, native single-frame processing')
    return dict(sample_fps=v['fps'], chunk_frames=1)


def validate(model, protocol):
    input_requirements(model)
    if model['streamforest'] != DEFAULTS['streamforest']:
        raise ValueError('Keep official generate_online policy; initial adapter adds no clock text')
    if model['dtype'] != 'float16' or model['attention_backend'] != 'flash_attention_2':
        raise ValueError('StreamForest initial loader uses native FP16/FA2')
    if model['max_pixels'] is not None or protocol['clock_exposure'] != 'none':
        raise ValueError('Use native image processor and no clock text')


def validate_native(config):
    if (getattr(config, 'mm_projector_type', None) != 'tome729_fstw_pemf'
            or getattr(config, 'mm_patch_merge_type', 'flat') != 'flat'
            or 'anyres' in getattr(config, 'frame_aspect_ratio', 'square')
            or 'llava_ov' in getattr(config, 'transformers_version', '')
            or getattr(config, 'mm_local_num_frames', None) != 1
            or getattr(config, 'tune_mm_mlp_adapter', False)):
        raise ValueError('Unsupported StreamForest checkpoint: requires native FSTW/PEMF, flat, non-anyres, local_num_frames=1')
