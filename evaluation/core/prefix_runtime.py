"""Shared runtime helpers for prefix evaluation."""
import signal
import time
from contextlib import contextmanager


class PrefixStop(Exception): pass


class StopController:
    def __init__(self, seconds=None):
        self.deadline = None if seconds is None else time.monotonic()+seconds
        self.requested = False

    def check(self):
        if self.requested or (self.deadline is not None and time.monotonic() >= self.deadline):
            raise PrefixStop('Stopped at sampled-prefix safe boundary; pending prefix will be rebuilt')

    @contextmanager
    def signals(self):
        previous = {}
        def request(signum, frame): self.requested = True
        try:
            for sig in (signal.SIGTERM, signal.SIGINT):
                previous[sig] = signal.signal(sig, request)
            yield
        finally:
            for sig, handler in previous.items(): signal.signal(sig, handler)


def write_audit(root, value):
    """Compatibility hook: detailed prefix sidecars are no longer persisted.

    All local prefix executors share this hook. Keep preparation/statistics in
    memory and emit a null reference, without touching old files on resume.
    This storage policy is deliberately not part of inference/config identity.
    """
    return None
