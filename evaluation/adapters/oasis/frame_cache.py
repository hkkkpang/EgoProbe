"""OASIS-only lossless-in-input-space storage optimization; no native patches."""


def cache_frame(frame, policy, tokens_per_frame, previous):
    hw = list(frame.shape[-2:])
    if policy == 'original_uint8':
        return frame, {'source_hw': hw, 'cached_hw': hw}
    if policy != 'native_resized_uint8':
        raise ValueError('Unsupported OASIS frame cache policy')
    # Conservatively require constant source dimensions throughout this stream.
    # Otherwise pre-resizing could hide native concat failures across events.
    if previous is not None and hw != previous['source_hw']:
        raise ValueError('OASIS resized cache requires constant source dimensions per stream')
    from qwen_vl_utils import smart_resize
    from torchvision.transforms.functional import resize
    from torchvision.transforms import InterpolationMode
    target = list(smart_resize(*hw, factor=32, min_pixels=4*32*32,
                              max_pixels=tokens_per_frame*32*32))
    result = resize(frame, target, interpolation=InterpolationMode.BICUBIC, antialias=True)
    return result.contiguous(), {'source_hw': hw, 'cached_hw': target}


def validate_state(adapter, state, count, frames):
    if count == 0:
        if state is not None:
            raise ValueError('Nonempty frame cache metadata at zero frames')
        return
    if not isinstance(state, dict) or set(state) != {'source_hw', 'cached_hw'}:
        raise ValueError('Invalid frame cache metadata')
    for hw in state.values():
        if not isinstance(hw, list) or len(hw) != 2 or any(type(x) is not int or x <= 0 for x in hw):
            raise ValueError('Invalid frame cache dimensions')
    if adapter.config['frame_cache_policy'] == 'native_resized_uint8':
        from qwen_vl_utils import smart_resize
        expected = list(smart_resize(*state['source_hw'], factor=32, min_pixels=4096,
                        max_pixels=adapter.config['oasis']['tokens_per_frame']*1024))
        if expected != state['cached_hw'] or any(list(row['frame'].shape[-2:]) != expected for row in frames.values()):
            raise ValueError('Cached frames do not match resize policy')
    elif state['source_hw'] != state['cached_hw']:
        raise ValueError('Original cache dimensions mismatch')
