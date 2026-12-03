"""Causally clipped virtual file; native builder still chooses frame indices.

No pixel resizing, query-dependent uniform sampling, or future pixels. Only one
physical decoder remains open. CFR/common resolution is required: native time is
frame_index / fps, so unsupported timestamps fail rather than silently drift.
"""
import math
import time
from pathlib import Path
from evaluation.data.egolife_index import SegmentedVideo


class PrefixReader:
    def __init__(self, media, query, stop_check=lambda: None, factory=None, progress=None):
        import numpy as np
        if not math.isfinite(query) or query <= 0: raise ValueError('Invalid query')
        if factory is None:
            from decord import VideoReader
            factory = lambda p: VideoReader(str(p), num_threads=2)
        self.factory, self.stop = factory, stop_check
        self.progress = progress
        self.plans, self.current, self.reader = [], None, None
        self.accesses = []
        self.count = 0
        segments = ([(s.path,s.start_sec,min(s.effective_end_sec,query)-s.start_sec,s.pts_origin_sec,s.size,s.mtime_ns)
                     for s in media.segments if s.start_sec < query]
                    if isinstance(media, SegmentedVideo) else [(Path(media),0.,query,None,None,None)])
        self.fps = None
        self.shape = None
        for path,start,span,origin,size,mtime in segments:
            stop_check()
            if span <= 0: continue
            if size is not None:
                st = path.stat()
                if (st.st_size,st.st_mtime_ns) != (size,mtime): raise ValueError(f'Stale media index: {path}')
            self._emit('decoder_metadata', 'start', path=str(path))
            vr = factory(path)
            fps = float(vr.get_avg_fps())
            if not math.isfinite(fps) or fps <= 0 or len(vr) == 0: raise ValueError('Invalid video')
            # Scan metadata in bounded blocks, not an all-stream timestamp array.
            valid_count = 0
            last_end = None
            first = float(vr.get_frame_timestamp(0)[0])
            if origin is not None and abs(first-origin) > .01:
                raise ValueError('Decord/index PTS origins disagree; verify media before inference')
            for a in range(0,len(vr),8192):
                stop_check()
                ids = np.arange(a,min(a+8192,len(vr)))
                ts = np.asarray(vr.get_frame_timestamp(ids),dtype=float)-first
                if not np.isfinite(ts).all() or (ts[:,1] < ts[:,0]).any(): raise ValueError('Invalid PTS')
                if not np.allclose(ts[:,0], ids/fps, atol=.002, rtol=0):
                    raise ValueError('Native frame-index clock requires CFR video')
                ok = ts[:,1] <= span + 1e-9
                n = int(ok.sum())
                if n and not ok[:n].all(): raise ValueError('Non-prefix timestamps')
                valid_count += n
                if n: last_end = float(ts[n-1,1])
                if n < len(ids): break
            if not valid_count: continue
            if self.fps is not None and abs(fps-self.fps) > 1e-5:
                raise ValueError('Mixed FPS requires a separately declared resampling policy')
            self.fps = fps
            self.plans.append({'path':str(path),'source_start_sec':start,
                'frame_count':valid_count,'offset_frames':self.count,
                'recorded_start_sec':self.count/fps,'recorded_duration_sec':valid_count/fps})
            self._plan_timing(self.plans[-1], first, last_end)
            self.count += valid_count
            del vr
            self._emit('decoder_metadata', 'end', path=str(path))
        if not self.count: raise ValueError('No complete frames before query')
        self.offsets = [p['offset_frames'] for p in self.plans]

    def __len__(self): return self.count

    def _plan_timing(self, plan, pts_origin, last_end):
        """Optional compact metadata for incremental readers; legacy audit unchanged."""
        pass
    def get_avg_fps(self): return self.fps

    def _emit(self, stage, state, **details):
        if self.progress:
            self.progress.emit(stage, state, **details)

    def __getitem__(self, index):
        self.stop()
        if not 0 <= index < self.count: raise IndexError(index)
        import bisect
        pidx = bisect.bisect_right(self.offsets, index)-1
        p = self.plans[pidx]
        begin = time.monotonic()
        self._emit('decode', 'start', source_part=pidx, frame_index=index)
        if self.current != pidx:
            self.close()
            self.reader = self.factory(p['path']); self.current = pidx
        local = index-p['offset_frames']
        frame = self.reader[local]
        # Decord NDArray exposes shape without copying image pixels.
        shape = tuple(frame.shape)
        if self.shape is not None and shape != self.shape: raise ValueError('Mixed source resolutions')
        self.shape = shape
        source_sec = p['source_start_sec']+local/self.fps
        self.accesses.append({'source_part':pidx,'frame_index':local,
                              'source_sec':source_sec,
                              'recorded_sec':index/self.fps})
        self._emit('decode', 'end', source_part=pidx, frame_index=index,
                   elapsed_sec=time.monotonic()-begin)
        return frame

    def close(self): self.reader = None; self.current = None

    def audit(self):
        return {'timeline':'recorded_video_time','raw_prefix_frames':self.count,
                'fps':self.fps,'parts':self.plans,'sampled_frames':len(self.accesses),
                'samples':self.accesses,'clock_exposure':'native_event_time',
                'gaps_removed':True,'sampling':'native integer frame stride',
                'cutoff':'frame end at or before query'}
