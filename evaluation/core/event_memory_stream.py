"""EventMemAgent-only incremental executor; legacy executors stay unchanged."""
import time
from pathlib import Path

from evaluation.core.event_memory_prefix import execute as execute_groups
from evaluation.core.records import FINAL_CASE_STATUSES


class StreamAdapter:
    """Reuse dialogue executor without releasing persistent memory per query."""
    def __init__(self, adapter, reader, engine, checkpoint, interval, restored):
        self.adapter, self.reader, self.engine = adapter, reader, engine
        self.checkpoint, self.interval = checkpoint, interval
        self.saved_at = time.monotonic()
        self.restored = restored
        self.last_query = None

    def __getattr__(self, name): return getattr(self.adapter, name)

    def save(self):
        if self.checkpoint:
            with self.adapter.progress.phase('stream_checkpoint'):
                self.checkpoint.save(self.engine.state())
            self.saved_at = time.monotonic()

    def prepare_prefix(self, media, query, seed, stop_check):
        e, reader = self.engine, self.reader
        if self.last_query is not None and query < self.last_query:
            raise ValueError('Incremental queries must be chronological')
        stride = max(1, int(reader.fps / self.adapter.builder.sample_fps))
        if e.frames_seen and not reader.permitted(e.next_index-stride,query):
            raise ValueError('Checkpoint contains frames beyond pending query')
        before, events = e.frames_seen, len(e.long)
        self.adapter.stop_check = stop_check
        self.adapter.progress.context = {'query_time_sec': query, 'construction': 'incremental_stream_v1'}
        with self.adapter.progress.phase('memory_construction'):
            while reader.permitted(e.next_index, query):
                stop_check()
                index = e.next_index
                array = reader[index].asnumpy()
                access = reader.accesses[-1]
                e.step(array, index, reader.fps, access['source_sec'])
                e.next_index += stride
                # Metadata samples need not grow with stream duration.
                reader.accesses.clear()
                if self.checkpoint and time.monotonic()-self.saved_at >= self.interval:
                    self.save()  # Only after a fully committed frame/event.
            if not e.frames_seen: raise ValueError('No sampled frames before query')
            self.save()  # Query boundary, before any answer branch.
            self.adapter.ltm, self.adapter.stm = e.snapshot()
        self.last_query = query
        return {**reader.visible_audit(query, e.frames_seen),
                'query_time_sec': query, 'construction': 'incremental_stream_v1', 'stream_seed': e.seed,
                'ltm_events': len(e.long), 'stm_frames': len(self.adapter.stm),
                'incremental': {'new_sampled_frames': e.frames_seen-before,
                    'total_sampled_frames': e.frames_seen, 'new_ltm_events': len(e.long)-events,
                    'new_event_descriptions': len(e.long)-events,
                    'new_change_descriptions': max(0,len(e.long)-1)-max(0,events-1),
                    'restored_checkpoint': self.restored, 'query_does_not_finalize_event': True}}

    def release_prefix(self):
        self.adapter.release_prefix()  # Dispose snapshot only; engine is separate.


def execute(adapter, tasks, config, stop, *, checkpoint_root, identity):
    from evaluation.adapters.eventmemagent.incremental_memory import IncrementalMemory
    from evaluation.adapters.eventmemagent.incremental_media import IncrementalReader
    from evaluation.adapters.eventmemagent.stream_checkpoint import StreamCheckpoint, stream_key as make_stream_key
    ordered = sorted(tasks, key=lambda t:(t.query_time_sec,t.sample_id))
    first = ordered[0]
    if any(t.stream_id != first.stream_id or t.video_path != first.video_path for t in ordered):
        raise ValueError('Incremental executor requires one consistent stream')
    stream_key = make_stream_key(first.stream_id,config['model']['seed'])
    checkpoint = (StreamCheckpoint(Path(checkpoint_root)/(stream_key+'.state'),
                    {'run': identity, 'stream': stream_key}) if config['checkpoint']['enabled'] else None)
    reader = None
    completed = False
    try:
        stop.check()
        adapter.stop_check = stop.check
        reader = IncrementalReader(first.video_path, max(t.query_time_sec for t in ordered),
                                   stop.check, progress=adapter.progress)
        engine = IncrementalMemory(adapter.builder, int(stream_key[:8],16))
        state = checkpoint.load() if checkpoint else None
        if state is not None:
            engine.restore(state)
            if engine.current['frames']:
                reader.shape = tuple(engine.current['frames'][0]['array_float'].shape)
        proxy = StreamAdapter(adapter,reader,engine,checkpoint,
                              config['checkpoint']['interval_sec'],state is not None)
        all_valid = True
        execution = execute_groups(proxy,ordered,config,stop)
        try:
            for row in execution:
                all_valid = all_valid and row['status'] in FINAL_CASE_STATUSES
                yield row
        finally:
            execution.close()
        completed = all_valid
    finally:
        adapter.release_prefix()
        if reader is not None: reader.close()
        # Reached only after caller consumed and persisted all successful rows.
        if completed and checkpoint and not config['checkpoint']['keep_final_for_audit']:
            checkpoint.clear()
