"""Official index selection over a causally clipped virtual CFR file.

Only metadata are inspected across the prefix; sampled pixels alone are decoded.
Reuse the existing read-only prefix reader, without changing its old consumers.
"""
import bisect
import time
from PIL import Image
from evaluation.adapters.eventmemagent.prefix_media import PrefixReader
from .settings import SAMPLING


class CausalReader(PrefixReader):
    def _plan_timing(self, plan, pts_origin, last_end):
        plan['pts_origin_sec'] = pts_origin


def sample(media, query, budget, get_indices, stop_check=lambda:None, factory=None):
    if factory is None:
        from decord import VideoReader
        factory = lambda path: VideoReader(str(path),num_threads=1)
    begin = time.perf_counter()
    reader = CausalReader(media,query,stop_check,factory=factory)
    try:
        indices = get_indices(num_frames=budget,vlen=len(reader),sample='dynamic_fps1',
            fix_start=None,input_fps=reader.fps,min_num_frames=64,max_num_frames=budget,
            local_num_frames=8)
        if not indices or len(indices)%4:
            raise ValueError('Native sampler must supply nonempty four-frame groups')
        frames, rows = [], []
        for index in indices:
            stop_check()
            index = int(index)
            if not 0 <= index < len(reader): raise ValueError('Invalid native sample index')
            part = bisect.bisect_right(reader.offsets,index)-1
            plan = reader.plans[part]
            frame = reader[index].asnumpy()
            local = index-plan['offset_frames']
            pts = reader.reader.get_frame_timestamp(local)
            origin = plan['pts_origin_sec']
            source = plan['source_start_sec']+float(pts[0])-origin
            end = plan['source_start_sec']+float(pts[1])-origin
            if end > query+1e-9: raise ValueError('Future frame rejected')
            frames.append(Image.fromarray(frame))
            rows.append({'path':plan['path'],'frame_index':local,'source_sec':source,
                'source_end_sec':end,'recorded_sec':index/reader.fps,'source_fps':reader.fps})
        duration = len(reader)/reader.fps
        return frames, {'sampling_version':SAMPLING,'query_time_sec':query,
            'recorded_duration_sec':duration,'requested_frames':budget,'sampled_frames':len(frames),
            'raw_prefix_frames':len(reader),'native_frame_indices':[int(i) for i in indices],
            'padding_frames':len(indices)-len(set(indices)), 'samples':rows,
            'parts':reader.plans,'decode_sec':time.perf_counter()-begin,
            'cutoff':'frame end at or before query','gaps_removed':True,
            'time_message':f'\nThe video lasts for {duration:.2f} seconds, and {len(indices)} frames are uniformly sampled from it. '}
    finally:
        reader.close()
