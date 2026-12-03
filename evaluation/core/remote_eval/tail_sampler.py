"""API-only, bounded handling of a query just past the video-track tail.

Normal inputs use the unchanged shared sampler. No QA time is rewritten and
no nonexistent frames are padded. Other model protocols are unaffected.
"""
import math
from pathlib import Path

from evaluation.data import prefix_sampler
from evaluation.data.egolife_index import SegmentedVideo

POLICY = 'api-container-backed-tail-v1'
MAX_TAIL_OVERRUN_SEC = 1.0


def probe_metadata(path):
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if (stream.duration is None or stream.start_time is None
                or container.duration is None or container.start_time is None):
            raise ValueError('Tail tolerance requires video and container timing metadata')
        origin = float(stream.start_time * stream.time_base)
        duration = float(stream.duration * stream.time_base)
        container_start = container.start_time / av.time_base
        container_duration = container.duration / av.time_base
        return {'video_pts_origin_sec': origin, 'video_duration_sec': duration,
                'container_start_sec': container_start,
                'container_duration_sec': container_duration,
                'container_end_relative_to_video_sec': container_start + container_duration - origin}


def sample(video, query, budget):
    try:
        return prefix_sampler.sample(video, query, budget)
    except ValueError as exc:
        if str(exc) != 'Query exceeds actual video duration' or isinstance(video, SegmentedVideo):
            raise
    meta = probe_metadata(Path(video))
    duration = meta['video_duration_sec']
    overrun = query - duration
    if (not all(math.isfinite(v) for v in meta.values()) or duration <= 0
            or meta['container_duration_sec'] <= 0
            or not 0.1 < overrun <= MAX_TAIL_OVERRUN_SEC + 1e-9
            or query > meta['container_end_relative_to_video_sec'] + 1e-9):
        raise ValueError(f'Query exceeds actual video duration outside bounded tail policy: '
                         f'query={query}, video_duration={duration}, '
                         f'container_end={meta["container_end_relative_to_video_sec"]}')
    # Same native frame grid/decoder, limited to the recorded visual interval.
    frames, audit = prefix_sampler.sample(video, duration, budget)
    audit['query_time_sec'] = query
    audit['tail_adjustment'] = {'policy': POLICY, 'original_query_time_sec': query,
                              'effective_sampling_end_sec': duration,
                              'tail_overrun_sec': overrun,
                              'max_tail_overrun_sec': MAX_TAIL_OVERRUN_SEC,
                              'padded_frames': 0, **meta}
    return frames, audit
