"""Frozen stream ownership, separate from experiment/checkpoint identity.

Opt-in only. Existing runs retain their full selection and checkpoints.
Once bound, a run cannot accidentally resume without its ownership file.
"""
import json
import os
import tempfile
from pathlib import Path


def bind_scope(recorder, tasks, path):
    marker = recorder.output/'execution_scope.json'
    if path is None:
        if marker.exists():
            raise ValueError('This run requires its frozen --execution-scope')
        return tasks
    scope = json.loads(Path(path).read_text())
    if scope.get('schema') != 1 or not scope.get('stream_ids'):
        raise ValueError('Invalid execution scope')
    streams = set(scope['stream_ids'])
    if len(streams) != len(scope['stream_ids']) or not streams <= {t.stream_id for t in tasks}:
        raise ValueError('Unknown/duplicate scoped stream')
    owned = [t for t in tasks if t.stream_id in streams]
    if scope.get('run_id') and scope['run_id'] != recorder.run_id:
        raise ValueError('Scope belongs to another run')
    n = scope.get('baseline_count', 0)
    if type(n) is not int or not 0 <= n <= len(recorder.records):
        raise ValueError('Missing original journal prefix')
    owned_ids = {t.sample_id for t in owned}
    if any(r['sample_id'] not in owned_ids for r in recorder.records[n:]):
        raise ValueError('Run already executed tasks assigned to another worker')
    legacy_fields = {'sample_ids_sha256', 'baseline_hash'}
    scope = {k: v for k, v in scope.items() if k not in legacy_fields}
    binding = {'scope': scope, 'run_id': recorder.run_id}
    if marker.exists():
        previous = json.loads(marker.read_text())
        previous['scope'] = {k: v for k, v in previous['scope'].items() if k not in legacy_fields}
        if previous != binding:
            raise ValueError('Execution scope changed; cannot repartition on resume')
    else:
        fd, tmp = tempfile.mkstemp(prefix='.scope-', dir=recorder.output)
        try:
            with os.fdopen(fd, 'w') as f:
                json.dump(binding, f, sort_keys=True); f.flush(); os.fsync(f.fileno())
            os.replace(tmp, marker)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
    return owned
