"""Atomically saved local state. Only load checkpoints from trusted storage."""
import os
import pickle
import tempfile
from pathlib import Path
from evaluation.core.records import signature


def stream_key(stream, seed):
    return signature({'stream': stream, 'seed': seed, 'construction': 'incremental_stream_v1'})


def cleanup_completed(root, tasks, done, config):
    """Journal is authoritative, including a crash after its last fsync."""
    if config['checkpoint']['keep_final_for_audit']:
        return
    for stream in {t.stream_id for t in tasks}:
        if all(t.sample_id in done for t in tasks if t.stream_id == stream):
            path = Path(root)/(stream_key(stream,config['model']['seed'])+'.state')
            path.unlink(missing_ok=True)


class StreamCheckpoint:
    def __init__(self, path, identity):
        self.path = Path(path)
        self.identity = identity

    def save(self, state):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Stream the pickle to disk: avoid duplicating a large float64 STM in RAM.
        fd, name = tempfile.mkstemp(prefix='.pending-', dir=self.path.parent)
        try:
            with os.fdopen(fd, 'wb') as f:
                pickle.dump({'version': 1, 'identity': self.identity, 'state': state}, f,
                            protocol=pickle.HIGHEST_PROTOCOL)
                f.flush(); os.fsync(f.fileno())
            os.replace(name, self.path)
            directory = os.open(self.path.parent, os.O_RDONLY)
            try: os.fsync(directory)
            finally: os.close(directory)
        finally:
            if os.path.exists(name): os.unlink(name)

    def load(self):
        if not self.path.exists(): return None
        with self.path.open('rb') as f:
            value = pickle.load(f)
        if value['version'] != 1 or value['identity'] != self.identity:
            raise ValueError('Incompatible EventMemAgent checkpoint')
        return value['state']

    def clear(self):
        self.path.unlink(missing_ok=True)
