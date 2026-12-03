"""Single-file bounds in the harness's video-start-relative coordinates."""
import math


def media_bounds(container, stream):
    if stream.duration is None or stream.time_base is None:
        raise ValueError('Cannot verify video duration from stream metadata')
    origin = float((stream.start_time or 0) * stream.time_base)
    video_duration = float(stream.duration * stream.time_base)
    if not math.isfinite(origin) or not math.isfinite(video_duration) or video_duration <= 0:
        raise ValueError('Invalid video duration/origin')
    limit = video_duration
    # AVFormatContext duration is a span from container.start_time, in us.
    # Missing container start is not evidence for extending the video bounds.
    duration = getattr(container, 'duration', None)
    start = getattr(container, 'start_time', None)
    if duration is not None and start is not None:
        container_end = (float(start) + float(duration)) / 1_000_000 - origin
        if not math.isfinite(container_end) or float(duration) <= 0:
            raise ValueError('Invalid container timing')
        limit = max(video_duration, container_end)
    return origin, video_duration, limit


def validate_query(query, limit):
    if not math.isfinite(query) or query < 0:
        raise ValueError('Invalid query time')
    if query > limit + 1e-6:
        raise ValueError(f'Query {query} exceeds actual media end {limit} (video-start-relative)')
