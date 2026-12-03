"""Opaque adapter snapshots + scheduler state, atomically published per stream."""
import contextlib
import json
import os
import pickle
from pathlib import Path
import re
import shutil
import signal
import tempfile
import time
import zipfile

from evaluation.core.records import signature


class CheckpointStop(Exception):
    pass


class CheckpointFailure(Exception):
    pass


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def checkpoint_directory(output, explicit=None):
    """Separate standard results/ckpt trees; retain legacy layouts for old runs."""
    output = Path(output).resolve()
    if explicit is not None:
        root = Path(explicit).resolve()
        if root == output or root in output.parents or output in root.parents:
            raise ValueError('Explicit checkpoint_dir and output_dir must not overlap')
        return root
    if output.parent.parent.name == 'results' and output.parent.parent.parent.name == 'runs':
        return output.parent.parent.parent/'ckpt'/output.parent.name/output.name
    return output/'checkpoints'


class Checkpoints:
    def __init__(self, recorder, config):
        self.recorder, self.config = recorder, config
        self.root = checkpoint_directory(recorder.output, config.get('directory'))
        self.start = self.last = time.monotonic()
        self.stop_requested = False
        self.saved = 0

    def request_stop(self, *unused):
        self.stop_requested = True

    def stopping(self):
        budget = self.config['stop_after_sec']
        return self.stop_requested or (budget is not None and time.monotonic()-self.start >= budget)

    @contextlib.contextmanager
    def signals(self):
        old = {}
        try:
            for name in ('SIGTERM', 'SIGINT', 'SIGUSR1'):
                sig = getattr(signal, name, None)
                if sig is not None:
                    old[sig] = signal.signal(sig, self.request_stop)
            yield
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)

    def directory(self, stream):
        return self.root/signature(stream)[:24]

    def cleanup_incomplete(self, stream):
        """Single-writer run: reclaim only explicitly owned temporary snapshots."""
        directory = self.directory(stream)
        if self.root.is_symlink() or directory.is_symlink() or not directory.is_dir():
            return
        for path in directory.iterdir():
            if not path.name.startswith('.incomplete-') or path.is_symlink() or not path.is_dir():
                continue
            marker = path/'owner.json'
            try:
                if marker.is_symlink() or json.loads(marker.read_text()) != {
                        'run_id': self.recorder.run_id, 'stream_id': stream}:
                    continue
            except (OSError, ValueError):
                continue
            shutil.rmtree(path)
            print(f'Incomplete checkpoint removed (not recoverable): {path}', flush=True)
        sync_directory(directory)

    def remove_owned(self, path, stream):
        """Only reclaim a published snapshot of this exact run and stream."""
        if (path.parent != self.directory(stream) or not re.fullmatch(r'checkpoint_\d{8}', path.name)
                or self.root.is_symlink() or path.is_symlink() or not path.is_dir() or path.parent.is_symlink()
                or (path/'metadata.json').is_symlink() or (path/'complete.json').is_symlink()):
            return False
        try:
            if not isinstance(json.loads((path/'complete.json').read_text()), dict):
                return False
            metadata = json.loads((path/'metadata.json').read_text())
            if metadata['run_id'] != self.recorder.run_id or metadata['stream_id'] != stream:
                return False
        except (OSError, ValueError, KeyError):
            return False
        shutil.rmtree(path)
        print(f'Checkpoint removed (not recoverable): {path}', flush=True)
        return True

    def finish_stream(self, stream, keep_latest=False):
        """Caller has durably recorded every selected QA in this stream."""
        self.cleanup_incomplete(stream)
        directory = self.directory(stream)
        if not directory.is_dir() or directory.is_symlink():
            return
        latest = self.load(stream) if keep_latest else None
        retained = latest[0] if latest is not None else None
        for path in directory.iterdir():
            if re.fullmatch(r'checkpoint_\d{8}', path.name) and path != retained:
                self.remove_owned(path, stream)
        # Remove only a pointer whose published target was successfully removed.
        pointer = directory/'latest.json'
        if pointer.is_file() and not pointer.is_symlink():
            try:
                target = json.loads(pointer.read_text())['directory']
                if re.fullmatch(r'checkpoint_\d{8}', target) and not (directory/target).exists():
                    pointer.unlink()
            except (OSError, ValueError, KeyError):
                pass
        sync_directory(directory)
        if not any(directory.iterdir()):
            directory.rmdir()
            sync_directory(self.root)

    def save(self, stream, adapter, state, pending, lookahead):
        self.cleanup_incomplete(stream)
        try:
            return self._save(stream, adapter, state, pending, lookahead)
        finally:
            self.cleanup_incomplete(stream)

    def _save(self, stream, adapter, state, pending, lookahead):
        import numpy as np
        directory = self.directory(stream)
        directory.mkdir(parents=True, exist_ok=True)
        numbers = [int(p.name.split('_')[1]) for p in directory.iterdir() if re.fullmatch(r'checkpoint_\d{8}', p.name)]
        number = max(numbers, default=0)+1
        temp = Path(tempfile.mkdtemp(prefix='.incomplete-', dir=directory))
        write_json(temp/'owner.json', {'run_id': self.recorder.run_id, 'stream_id': stream})
        sync_directory(temp)
        (temp/'adapter').mkdir()
        adapter_metadata = adapter.save_checkpoint(temp/'adapter')
        arrays = {}
        for i, frame in enumerate(pending):
            arrays[f'pending_{i}'] = np.asarray(frame)
        if lookahead is not None:
            arrays['lookahead'] = np.asarray(lookahead.frames[0])
        if any(x.dtype.hasobject for x in arrays.values()):
            raise ValueError('Checkpoint frame arrays must not contain Python objects')
        np.savez(temp/'frames.npz', **arrays)
        write_json(temp/'runner_state.json', state)
        files = []
        for p in sorted(temp.rglob('*')):
            if p.is_symlink():
                raise ValueError('Checkpoint cannot contain symlinks')
            if p.is_file():
                with p.open('rb') as f:
                    os.fsync(f.fileno())
                files.append(p.relative_to(temp).as_posix())
        metadata = {'schema': 1, 'run_id': self.recorder.run_id, 'stream_id': stream,
                    'adapter': adapter_metadata, 'files': files,
                    'journal_count': len(self.recorder.records)}
        write_json(temp/'metadata.json', metadata)
        write_json(temp/'complete.json', {'complete': True})
        sync_directory(temp/'adapter')
        sync_directory(temp)
        destination = directory/f'checkpoint_{number:08d}'
        os.replace(temp, destination)
        sync_directory(directory)
        pointer = directory/f'.latest-{number}.json'
        write_json(pointer, {'directory': destination.name})
        os.replace(pointer, directory/'latest.json')
        sync_directory(directory)
        # Retention only touches complete numbered directories owned by this run.
        complete = sorted(p for p in directory.iterdir() if re.fullmatch(r'checkpoint_\d{8}', p.name))
        for p in complete[:-self.config['keep_last']]:
            self.remove_owned(p, stream)
        self.last = time.monotonic()
        self.saved += 1
        print(f'Checkpoint saved: {destination}', flush=True)

    def load(self, stream, restore=None, on_reject=None):
        import numpy as np
        self.cleanup_incomplete(stream)
        directory = self.directory(stream)
        if not directory.exists():
            return None
        candidates = sorted((p for p in directory.iterdir() if re.fullmatch(r'checkpoint_\d{8}', p.name)), reverse=True)
        if not candidates:
            return None
        for p in candidates:
            try:
                if p.is_symlink():
                    raise ValueError('Symlink checkpoint')
                if not isinstance(json.loads((p/'complete.json').read_text()), dict):
                    raise ValueError('Invalid checkpoint completion marker')
                m = json.loads((p/'metadata.json').read_text())
                if m['schema'] != 1 or m['run_id'] != self.recorder.run_id or m['stream_id'] != stream:
                    raise ValueError('Checkpoint identity mismatch')
                n = m['journal_count']
                if type(n) is not int or not 0 <= n <= len(self.recorder.records):
                    raise ValueError('Checkpoint journal count mismatch')
                actual = {f.relative_to(p).as_posix() for f in p.rglob('*') if f.is_file()}
                if actual != set(m['files']) | {'metadata.json', 'complete.json'} or not {'runner_state.json', 'frames.npz'} <= set(m['files']):
                    raise ValueError('Checkpoint file inventory mismatch')
                for name in m['files']:
                    rel = Path(name)
                    if rel.is_absolute() or '..' in rel.parts or not (p/rel).resolve().is_relative_to(p.resolve()):
                        raise ValueError('Unsafe checkpoint path')
                state = json.loads((p/'runner_state.json').read_text())
                with np.load(p/'frames.npz', allow_pickle=False) as arrays:
                    frames = [arrays[f'pending_{i}'].copy() for i in range(len(state['timestamps']))]
                    lookahead = arrays['lookahead'].copy() if state['lookahead_timestamp'] is not None else None
                result = p, m['adapter'], state, frames, lookahead
                if restore is not None:
                    restore(result)
                return result
            except (ValueError, KeyError, TypeError, IndexError, OSError, EOFError,
                    pickle.UnpicklingError, zipfile.BadZipFile) as exc:
                print(f'Checkpoint rejected: {p}: {exc}', flush=True)
                if on_reject is not None:
                    on_reject()
        raise ValueError('No valid checkpoint remains; preserve files and investigate')

    def boundary(self, stream, adapter, state, frames, lookahead, force=False):
        stop = self.stopping()
        if force or stop or time.monotonic()-self.last >= self.config['interval_sec']:
            try:
                self.save(stream, adapter, state, frames, lookahead)
            except Exception as exc:
                raise CheckpointFailure('Checkpoint write failed; previous snapshot retained') from exc
        if stop:
            raise CheckpointStop('Stopped at a safe checkpoint boundary')
