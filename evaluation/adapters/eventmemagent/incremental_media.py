"""Metadata-only planning to final query; decode only the next permitted frame."""
import bisect
from .prefix_media import PrefixReader


class IncrementalReader(PrefixReader):
    def _plan_timing(self, plan, pts_origin, last_end):
        plan['_pts_origin'] = pts_origin
        plan['_source_end_sec'] = plan['source_start_sec'] + last_end

    def _frame_end(self, part, local):
        self.stop()
        plan = self.plans[part]
        if self.current != part:
            self.close()
            self.reader = self.factory(plan['path'])
            self.current = part
        # Metadata only. __getitem__ subsequently reuses this same decoder.
        return (plan['source_start_sec'] + float(self.reader.get_frame_timestamp(local)[1])
                - plan['_pts_origin'])

    def permitted(self, index, query):
        if not 0 <= index < len(self):
            return False
        part = bisect.bisect_right(self.offsets, index)-1
        p = self.plans[part]
        return self._frame_end(part,index-p['offset_frames']) <= query + 1e-9

    def visible_audit(self, query, sampled_frames):
        parts = []
        for part, plan in enumerate(self.plans):
            if query >= plan['_source_end_sec'] - 1e-9:
                n = plan['frame_count']
            elif query <= plan['source_start_sec']:
                n = 0
            else:
                lo, hi = 0, plan['frame_count']
                while lo < hi:
                    mid = (lo+hi)//2
                    if self._frame_end(part,mid) <= query + 1e-9: lo = mid+1
                    else: hi = mid
                n = lo
            if n:
                public = {k:v for k,v in plan.items() if not k.startswith('_')}
                parts.append({**public, 'frame_count': n, 'recorded_duration_sec': n/self.fps})
        return {'timeline': 'recorded_video_time', 'fps': self.fps, 'parts': parts,
                'raw_prefix_frames': sum(p['frame_count'] for p in parts),
                'sampled_frames': sampled_frames, 'clock_exposure': 'native_event_time',
                'gaps_removed': True, 'sampling': 'native integer frame stride',
                'cutoff': 'frame end at or before query'}
