"""Single-writer, crash-safe local state. Uncertain submissions are never retried."""
import fcntl
import hashlib
import json
import os
from pathlib import Path


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic(path, value):
    path = Path(path)
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n'
    temp = path.with_suffix(path.suffix+'.tmp')
    with temp.open('w') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Store:
    def __init__(self, root, state_name='api_state.json', lock_name='.api.lock'):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = (self.root/lock_name).open('a')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            raise RuntimeError('Another process owns this API run') from None
        self.path = self.root/state_name
        self.data = json.loads(self.path.read_text()) if self.path.exists() else None

    def save(self):
        atomic(self.path, self.data)

    def close(self):
        fcntl.flock(self.lock, fcntl.LOCK_UN)
        self.lock.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
