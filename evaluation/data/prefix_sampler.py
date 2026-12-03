"""Bounded-pixel offline sampling. No question or annotations enter this module.

Sample interval midpoints on recorded-time union; seek backwards and select the
last presentation at/before each point. Never decode the entire prefix into RAM.
"""
from dataclasses import dataclass
from pathlib import Path
import math
from .egolife_index import SegmentedVideo


@dataclass(frozen=True)
class Interval:
    path: Path
    start: float
    end: float
    origin: float
    offset: float


def plan(media, query, budget, probe=None):
    if not math.isfinite(query) or query <= 0 or type(budget) is not int or budget < 1:
        raise ValueError('Positive query and frame budget required')
    intervals, offset = [], 0.
    if isinstance(media, SegmentedVideo):
        rows = []
        for s in media.segments:
            if s.start_sec >= query:
                break
            stat = s.path.stat()
            if (stat.st_size, stat.st_mtime_ns) != (s.size, s.mtime_ns):
                raise ValueError(f'Stale media index: {s.path}')
            rows.append((s.path, s.start_sec, min(query, s.effective_end_sec), s.pts_origin_sec))
    else:
        origin, duration = (probe or probe_video)(Path(media))
        if query > duration + 0.1:
            raise ValueError('Query exceeds actual video duration')
        rows = [(Path(media), 0., min(query, duration), origin)]
    previous_end = -math.inf
    for path, start, end, origin in rows:
        if start < previous_end:
            raise ValueError('Overlapping media intervals')
        previous_end = end
        if end > start:
            intervals.append(Interval(path, start, end, origin, offset))
            offset += end-start
    if not intervals:
        raise ValueError('No recorded video before query')
    points = [(i+0.5)*offset/budget for i in range(budget)]
    planned, j = [], 0
    for point in points:
        while j+1 < len(intervals) and point >= intervals[j].offset+intervals[j].end-intervals[j].start:
            j += 1
        s = intervals[j]
        planned.append((s, point-s.offset))
    return planned, offset


def probe_video(path):
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.duration is None or stream.start_time is None:
            raise ValueError('Video needs stream duration/start_time; create a verified media index')
        return float(stream.start_time*stream.time_base), float(stream.duration*stream.time_base)


def decode_point(interval, local, stop_check):
    import av
    with av.open(str(interval.path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 2
        tick = interval.origin+local
        container.seek(math.floor(tick/float(stream.time_base)), stream=stream, backward=True)
        chosen = None
        for frame in container.decode(stream):
            stop_check()
            if frame.pts is None:
                raise ValueError('Missing frame PTS')
            pts = float(frame.pts*frame.time_base)
            if pts > tick:
                break
            if pts >= interval.origin:
                chosen = frame
        if chosen is None:
            raise ValueError(f'No frame at/before sampling point: {interval.path} {local}')
        seconds = float(chosen.pts*chosen.time_base)-interval.origin
        source = interval.start+seconds
        if source > interval.end or seconds < 0:
            raise ValueError('Frame outside legal prefix')
        fps = float(stream.average_rate) if stream.average_rate else None
        return chosen.to_image(), {'path': str(interval.path), 'pts': int(chosen.pts),
            'time_base': str(chosen.time_base), 'source_sec': source,
            'recorded_sec': interval.offset+seconds, 'source_fps': fps}


def sample(media, query, budget, stop_check=lambda: None, decoder=None, probe=None):
    import time
    begin = time.perf_counter()
    planned, duration = plan(media, query, budget, probe)
    frames, rows, seen = [], [], set()
    for interval, local in planned:
        stop_check()
        frame, row = (decoder or decode_point)(interval, local, stop_check)
        if row['source_sec'] > query or not math.isfinite(row['source_sec']):
            raise ValueError('Future or invalid frame')
        key = (row['path'], row['pts'], row['time_base'])
        if key not in seen:
            seen.add(key); frames.append(frame); rows.append(row)
    if not frames:
        raise ValueError('No sampled frames')
    return frames, {'sampling_version': 'recorded-midpoints-previous-pts-v1',
        'query_time_sec': query, 'recorded_duration_sec': duration, 'requested_frames': budget,
        'sampled_frames': len(frames), 'duplicate_samples_removed': budget-len(frames),
        'samples': rows, 'decode_sec': time.perf_counter()-begin}
