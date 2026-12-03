"""Append-only attempts and strict resume identities, no memory checkpoints."""
import copy
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

# Invalid answer text is a final evaluation outcome, not a runtime failure.
FINAL_CASE_STATUSES = frozenset({'success', 'parse_error'})
TIMEOUT_SKIP_SCHEMA = 'eventmemagent_repeated_ocr_timeout_v1'
STALL_SKIP_SCHEMA = 'eventmemagent_search_memory_stall_v1'


def skipped_failure(record):
    """Explicit operator recovery only; ordinary errors remain retryable."""
    if record['status'] != 'inference_error' or record.get('skip_on_resume') is not True:
        return False
    if (record.get('error') or {}).get('type') == 'SlurmOutOfMemory':
        return True
    stall = record.get('stall_skip') or {}
    error = record.get('error') or {}
    if (isinstance(stall, dict) and stall.get('schema') == STALL_SKIP_SCHEMA
            and stall.get('confirmed_by') == 'operator' and stall.get('tool') == 'search_memory'
            and type(stall.get('timeout_sec')) in (int, float) and stall['timeout_sec'] > 0
            and error.get('stage') == 'answer_branch' and error.get('type') == 'TimeoutError'
            and str(error.get('message', '')).startswith('EventMemAgent search_memory stalled;')):
        return True
    evidence = record.get('timeout_skip') or {}
    error = record.get('error') or {}
    return (isinstance(evidence, dict) and evidence.get('schema') == TIMEOUT_SKIP_SCHEMA
            and evidence.get('confirmed_by') == 'operator'
            and error.get('type') == 'RuntimeError'
            and str(error.get('message', '')).startswith('OCR error: TimeoutError:')
            and type(evidence.get('failed_attempts')) is int and evidence['failed_attempts'] >= 2)


def completed(record):
    return record['status'] in FINAL_CASE_STATUSES or skipped_failure(record)


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def code_identity(identity):
    """Code provenance used to label prediction records."""
    return {'harness_files': identity.get('harness_files', {}),
            'prompt_version': identity.get('prompt_version')}


def strict_identity(identity):
    result = copy.deepcopy({k:v for k,v in identity.items() if k not in ('harness_files','prompt_version')})
    # Operational time budget, not an inference parameter. Normalize both old
    # and new identities without mutating the original manifest.
    config = result.get('config')
    if isinstance(config, dict) and isinstance(config.get('checkpoint'), dict):
        config['checkpoint'].pop('stop_after_sec', None)
    # Older EventMemAgent checkpoints derive ownership from this stored identity.
    if 'upstream_files' in result:
        result['upstream_files'] = {k:v for k,v in result['upstream_files'].items()
                                    if Path(k).suffix not in ('.py','.sh')}
    return result


def read_attempts(path, repair_tail=False, expected_run_id=None):
    if not path.exists():
        return []
    with path.open('rb') as f:
        records = []
        valid_end = 0
        for n, line in enumerate(f, 1):
            try:
                records.append(json.loads(line))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                if repair_tail and not line.endswith(b'\n') and not f.read(1):
                    if expected_run_id is not None and any(r.get('run_id') != expected_run_id for r in records):
                        raise ValueError('Mixed run identities in predictions') from exc
                    # Preserve the exact original before removing only the torn tail.
                    fd, backup = tempfile.mkstemp(prefix=path.name+'.torn-tail-', suffix='.bak', dir=path.parent)
                    with os.fdopen(fd, 'wb') as out, path.open('rb') as original:
                        import shutil
                        shutil.copyfileobj(original, out)
                        out.flush()
                        os.fsync(out.fileno())
                    directory_fd = os.open(path.parent, os.O_RDONLY)
                    try:
                        os.fsync(directory_fd)
                    finally:
                        os.close(directory_fd)
                    with path.open('r+b') as out:
                        out.truncate(valid_end)
                        out.flush()
                        os.fsync(out.fileno())
                    print(f'Recovered incomplete journal tail; original saved: {backup}', flush=True)
                    return records
                raise ValueError(f'Corrupt prediction journal at line {n}; preserve it and start a new run') from exc
            valid_end = f.tell()
    return records


class Recorder:
    def __init__(self, output, identity, selection, resume=False):
        self.output = Path(output)
        if self.output.exists():
            if not resume:
                raise ValueError('Output already exists; use a fresh directory or explicit --resume')
            manifest = json.loads((self.output/'run_manifest.json').read_text())
            provenance = {'package_manifest_sha256', 'media_index_sha256', 'model_files', 'upstream_files'}
            previous = {k: v for k, v in manifest['identity'].items() if k not in provenance}
            current = {k: v for k, v in identity.items() if k not in provenance}
            if strict_identity(previous) != strict_identity(current):
                raise ValueError('Resume identity mismatch: config, selected tasks, or media inventory changed')
            # Keep the original run ID, journals and checkpoint ownership intact,
            # including runs created before advisory code tracking existed.
            self.run_id = manifest['run_id']
        else:
            self.run_id = signature(identity)
            self.output.mkdir(parents=True)
            manifest = {'run_id': self.run_id, 'identity': identity, 'selection': selection,
                        'result_stage': 'development_provisional', 'runtime': None}
            self._write_manifest(manifest)
        self.identity = manifest['identity']
        self.records = read_attempts(self.output/'predictions.jsonl', repair_tail=resume,
                                     expected_run_id=self.run_id)
        if any(r['run_id'] != self.run_id for r in self.records):
            raise ValueError('Mixed run identities in predictions')
        current_code = code_identity(identity)
        self.code_revision = signature(current_code)
        config = identity.get('config', {})
        checkpoint = config.get('checkpoint', {}) if isinstance(config, dict) else {}
        manifest.setdefault('execution_history', []).append({
            'timestamp_utc': datetime.now(timezone.utc).isoformat(),
            'resume': resume,
            'journal_count': len(self.records),
            'code_revision': self.code_revision,
            'stop_after_sec': checkpoint.get('stop_after_sec'),
            'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
        })
        self._write_manifest(manifest)

    def set_storage(self, results, checkpoints):
        manifest = json.loads((self.output/'run_manifest.json').read_text())
        storage = {'results_dir': str(Path(results).resolve()), 'checkpoint_dir': checkpoints}
        if manifest.get('storage') != storage:
            if 'storage' in manifest:
                manifest.setdefault('storage_history', []).append(manifest['storage'])
            manifest['storage'] = storage
            self._write_manifest(manifest)

    def _write_manifest(self, manifest):
        temp = self.output/'run_manifest.json.tmp'
        temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
        os.replace(temp, self.output/'run_manifest.json')

    def set_runtime(self, runtime):
        path = self.output/'run_manifest.json'
        manifest = json.loads(path.read_text())
        if manifest['runtime'] is not None:
            provenance = {'source_sha256', 'model_revision'}
            previous = {k: v for k, v in manifest['runtime'].items() if k not in provenance}
            current = {k: v for k, v in runtime.items() if k not in provenance}
            if previous != current:
                raise ValueError('Runtime changed during resume; use a new run directory')
        manifest['runtime'] = runtime
        self._write_manifest(manifest)

    def done_ids(self):
        # Both valid and unparseable answers are final; never retry to improve
        # model output. Runtime failures retry unless an operator explicitly
        # marks an OOM/OCR timeout/search stall to skip. These still score wrong.
        latest = {r['sample_id']: r for r in self.records}
        return {key for key, r in latest.items() if completed(r)}

    def save(self, record):
        record = {**record, 'run_id': self.run_id, 'code_revision':self.code_revision,
                  'attempt': 1 + sum(r['sample_id'] == record['sample_id'] for r in self.records)}
        with (self.output/'predictions.jsonl').open('a', encoding='utf-8') as f:
            # A complete final JSON value without a newline is still a valid result.
            path = self.output/'predictions.jsonl'
            if path.stat().st_size:
                with path.open('rb') as previous:
                    previous.seek(-1, os.SEEK_END)
                    if previous.read(1) != b'\n':
                        f.write('\n')
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
            f.flush()
            os.fsync(f.fileno())
        self.records.append(record)
