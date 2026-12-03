"""Bounded sequential decoding with PTS-based, query-independent sampling."""
import math
from dataclasses import dataclass
from evaluation.data.egolife_index import SegmentedVideo


@dataclass(frozen=True)
class Chunk:
    frames: list
    timestamps: list


def sample_frames(decoded, end_sec, fps, resume_after=None):
    """Select first frame at/after each zero-origin tick, never after end.

    PTS remains the actual frame timestamp. Missed ticks at a low native FPS
    do not duplicate frames. One lookahead frame may be decoded, never exposed.
    """
    if not math.isfinite(end_sec) or end_sec < 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid sampling times')
    tick = 0 if resume_after is None else math.floor(resume_after*fps)+1
    previous = -1.0
    for timestamp, frame in decoded:
        if not math.isfinite(timestamp) or timestamp < 0 or timestamp <= previous:
            raise ValueError('Decoded PTS must be finite, nonnegative and strictly increasing')
        previous = timestamp
        if resume_after is not None and timestamp <= resume_after:
            continue
        if timestamp > end_sec:
            break
        if timestamp >= tick / fps:
            yield timestamp, frame
            tick = math.floor(timestamp * fps) + 1


def chunk_frames(sampled, size):
    frames, timestamps = [], []
    for timestamp, frame in sampled:
        frames.append(frame)
        timestamps.append(timestamp)
        if len(frames) == size:
            yield Chunk(frames, timestamps)
            frames, timestamps = [], []
    if frames:
        yield Chunk(frames, timestamps)


def iter_video(path, query_time_sec, fps, chunk_size, resume_after=None):
    """PyAV is loaded only for real decoding. No seek or full-video materialization."""
    if isinstance(path, SegmentedVideo):
        yield from iter_segmented_video(path, query_time_sec, fps, chunk_size, resume_after=resume_after)
        return
    if not path.is_file():
        raise FileNotFoundError(f'Video missing at runtime: {path}')
    try:
        import av
    except ImportError as exc:
        raise RuntimeError('Video decoding requires PyAV. Run: python -m pip install "av>=12,<17"') from exc
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        from .media_bounds import media_bounds, validate_query
        origin, _, query_limit = media_bounds(container, stream)
        validate_query(query_time_sec, query_limit)

        def decoded():
            previous = None
            for frame in container.decode(stream):
                if frame.pts is None:
                    raise ValueError('Frame without PTS; refusing fabricated timestamps')
                ts = float(frame.pts * frame.time_base) - origin
                if ts > query_time_sec:
                    break
                if ts == previous:
                    raise ValueError('Duplicate video PTS')
                previous = ts
                yield ts, frame.to_ndarray(format='rgb24')
        yield from chunk_frames(sample_frames(decoded(), query_time_sec, fps, resume_after), chunk_size)


def decode_segment(segment, local_end_sec):
    """Decode one indexed file, checking metadata and premature EOF. No seeking."""
    import av
    stat = segment.path.stat()
    if stat.st_size != segment.size or stat.st_mtime_ns != segment.mtime_ns:
        raise ValueError(f'Media changed since indexing: {segment.path}')
    with av.open(str(segment.path)) as container:
        stream = container.streams.video[0]
        if stream.duration is None or stream.time_base is None:
            raise ValueError('Missing video timing metadata')
        duration = float(stream.duration*stream.time_base)
        origin = float((stream.start_time or 0)*stream.time_base)
        if (not math.isclose(duration, segment.duration_sec, abs_tol=.01)
                or not math.isclose(origin, segment.pts_origin_sec, abs_tol=.01)):
            raise ValueError('Video timing differs from frozen index')
        rate = float(stream.average_rate) if stream.average_rate else 0
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError('Missing/invalid frame rate for EOF validation')
        tolerance = max(.1, 2/rate)
        last = None
        reached_boundary = False
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                raise ValueError('Frame without PTS')
            ts = float(frame.pts*frame.time_base)-origin
            if not math.isfinite(ts) or ts < 0 or (last is not None and ts <= last):
                raise ValueError('Invalid/non-increasing segment PTS')
            last = ts
            if ts > local_end_sec:
                reached_boundary = True
                break
            yield ts, frame.to_ndarray(format='rgb24')
        if not reached_boundary and (last is None or last+tolerance < local_end_sec):
            raise ValueError(f'Premature EOF in {segment.path}')


def iter_segmented_video(source, query_time_sec, fps, chunk_size, decoder=decode_segment, resume_after=None):
    if not math.isfinite(query_time_sec) or not 0 <= query_time_sec <= source.timeline_end_sec:
        raise ValueError('Query outside indexed seven-day timeline')

    def decoded():
        for segment in source.segments:
            if resume_after is not None and segment.effective_end_sec <= resume_after:
                continue
            if segment.start_sec > query_time_sec:
                break
            end = min(query_time_sec, segment.effective_end_sec)
            previous = -1.0
            frames = decoder(segment, end-segment.start_sec)
            try:
                for local_ts, frame in frames:
                    if not math.isfinite(local_ts) or local_ts < 0 or local_ts <= previous:
                        raise ValueError('Invalid local frame timestamp')
                    previous = local_ts
                    global_ts = segment.start_sec+local_ts
                    # Half-open file interval: at a shared boundary, later clip owns it.
                    if global_ts >= segment.effective_end_sec or global_ts > query_time_sec:
                        break
                    yield global_ts, frame
            finally:
                if hasattr(frames, 'close'):
                    frames.close()
    # Sampling and chunking live outside the file loop: neither resets per MP4/day.
    yield from chunk_frames(sample_frames(decoded(), query_time_sec, fps, resume_after), chunk_size)


class ResumableReader:
    """Cursor is the last delivered sampled PTS, including runner-only lookahead.

    Decode the containing file again, not earlier EgoLife files. No sampled
    frames <= cursor are returned, and the zero-origin grid never restarts.
    """
    def __init__(self, source, end, fps, factory=iter_video, state=None):
        self.cursor = None if state is None else state['last_delivered_sec']
        if self.cursor is not None and (not math.isfinite(self.cursor) or not 0 <= self.cursor <= end):
            raise ValueError('Invalid reader resume cursor')
        self.exhausted = False if state is None else state['exhausted']
        self.generator = None
        self.args = source, end, fps, factory

    def __iter__(self):
        return self

    def __next__(self):
        if self.exhausted:
            raise StopIteration
        if self.generator is None:
            source, end, fps, factory = self.args
            if factory is iter_video or getattr(factory, 'supports_resume_after', False):
                self.generator = iter(factory(source, end, fps, 1, resume_after=self.cursor))
            else:
                # Test/custom factories may replay sampled frames; never send the
                # replayed prefix to the model. Production uses the file cursor.
                self.generator = iter(factory(source, end, fps, 1))
        for chunk in self.generator:
            if len(chunk.frames) != 1 or len(chunk.timestamps) != 1:
                raise ValueError('Resumable reader requires single sampled frames')
            ts = chunk.timestamps[0]
            if self.cursor is not None and ts <= self.cursor:
                if self.args[3] is iter_video or getattr(self.args[3], 'supports_resume_after', False):
                    raise ValueError('Reader duplicated a delivered timestamp')
                continue
            self.cursor = ts
            return chunk
        self.exhausted = True
        raise StopIteration

    def state(self):
        return {'last_delivered_sec': self.cursor, 'exhausted': self.exhausted}

    def close(self):
        if self.generator is not None and hasattr(self.generator, 'close'):
            self.generator.close()
