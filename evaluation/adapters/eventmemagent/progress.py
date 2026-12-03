"""EventMemAgent-only diagnostics; never modify model inputs."""
from contextlib import contextmanager
import faulthandler
import json
import os
from pathlib import Path
import signal
import time


class Progress:
    def __init__(self):
        value = os.environ.get('EVENTMEM_PROGRESS_PATH')
        self.path = Path(value) if value else None
        self.context = {}
        self.stack_file = None
        if self.path:
            self.stack_file = self.path.with_suffix('.stacks.log').open('a')
            faulthandler.register(signal.SIGUSR1, file=self.stack_file, all_threads=True)
        self.emit('adapter_load', 'start')

    def emit(self, stage, state, **details):
        if not self.path:
            return
        rss = None
        try:
            for line in Path('/proc/self/status').read_text().splitlines():
                if line.startswith('VmRSS:'):
                    rss = int(line.split()[1]) * 1024
        except OSError:
            pass
        row = dict(self.context, stage=stage, state=state, pid=os.getpid(),
                   time=time.time(), rss_bytes=rss, stack_signal_ready=True, **details)
        temporary = self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps(row)+'\n')
        temporary.replace(self.path)
        with self.path.with_suffix('.jsonl').open('a') as log:
            log.write(json.dumps(row)+'\n')

    @contextmanager
    def phase(self, stage, **details):
        start = time.monotonic()
        self.emit(stage, 'start', **details)
        try:
            yield
        except BaseException:
            self.emit(stage, 'error', elapsed_sec=time.monotonic()-start, **details)
            raise
        else:
            self.emit(stage, 'end', elapsed_sec=time.monotonic()-start, **details)

    def wrap(self, fn, stage):
        def wrapped(*args, **kwargs):
            with self.phase(stage):
                return fn(*args, **kwargs)
        return wrapped

    def close(self):
        if self.stack_file:
            faulthandler.unregister(signal.SIGUSR1)
            self.stack_file.close()
            self.stack_file = None
