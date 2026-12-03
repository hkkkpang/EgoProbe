"""Container-backed visual-tail recovery for local offline model adapters.

Keep the shared sampler byte-for-byte unchanged: API preparation caches hash
that source. Normal/segmented inputs retain their existing sampling semantics.
"""
from pathlib import Path

from . import prefix_sampler
from .egolife_index import SegmentedVideo
from .media_bounds import media_bounds, validate_query


def probe_bounds(path):
    import av
    with av.open(str(path)) as container:
        return media_bounds(container, container.streams.video[0])


def sample(media, query, budget, stop_check=lambda: None):
    try:
        return prefix_sampler.sample(media, query, budget, stop_check)
    except ValueError as exc:
        if str(exc) != 'Query exceeds actual video duration' or isinstance(media, SegmentedVideo):
            raise
    stop_check()
    origin, visual_end, media_end = probe_bounds(Path(media))
    validate_query(query, media_end)
    # This changes only the sampling interval, never task/query time or QA seed.
    frames, audit = prefix_sampler.sample(media, visual_end, budget, stop_check)
    audit['query_time_sec'] = query
    audit['tail_adjustment'] = {
        'policy': 'local-offline-container-backed-tail-v1',
        'original_query_time_sec': query,
        'effective_sampling_end_sec': visual_end,
        'video_pts_origin_sec': origin,
        'media_end_relative_to_video_sec': media_end,
        'padded_frames': 0,
    }
    return frames, audit
