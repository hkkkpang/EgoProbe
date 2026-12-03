"""Logical-time protocol owner. No labels or source videos reach answer()."""
import copy
import time
from contextlib import contextmanager, nullcontext
import sys
from pathlib import Path

from evaluation.data.package import digest
from evaluation.adapters.factory import adapter_class
from evaluation.core.config import validate_config
from evaluation.data.tasks import prepare_tasks
from evaluation.data.video_reader import iter_video, ResumableReader, Chunk
from evaluation.core.records import Recorder, FINAL_CASE_STATUSES
from evaluation.data.egolife_index import SegmentedVideo, required_paths
from evaluation.core.dialogue import execute_dialogue
from evaluation.core.checkpoint import Checkpoints, CheckpointStop, CheckpointFailure, checkpoint_directory


def harness_inventory():
    """Hash executable sources only; generated runs/config copies cannot alter identity."""
    root = Path(__file__).resolve().parents[1]
    paths = list(root.glob('*.py'))
    remote = (root/'core/remote_eval', root/'adapters/gpt', root/'adapters/gemini')
    for package in ('core', 'data', 'adapters'):
        paths.extend(path for path in (root/package).rglob('*.py')
                     if not any(path.is_relative_to(folder) for folder in remote))
    return {str(p.relative_to(root.parent)): digest(p) for p in sorted(paths)}


def new_record(task):
    return {'sample_id': task.sample_id, 'turn_id': 'r1', 'stream_id': task.stream_id,
              'qa_format': 'multi_turn' if task.turns else 'single_turn',
              'query_time_sec': task.query_time_sec, 'raw_output': None,
              'predicted_option_id': None, 'status': 'inference_error', 'error': None,
              'observed_frames': 0, 'observed_chunks': 0, 'first_observed_sec': None,
              'last_observed_sec': None, 'observe_sec': 0.0, 'answer_sec': 0.0,
              'memory': {}}


def memory_stats(adapter):
    try:
        return adapter.memory_stats()
    except Exception as exc:
        return {'unavailable': type(exc).__name__}


class AnswerIsolationError(RuntimeError):
    """Branch setup/restoration failed; persistent state is no longer trusted."""


@contextmanager
def isolated_answer(adapter):
    # Distinguish an ordinary generation error from a failed __enter__/__exit__.
    # No changes to model-specific snapshots or native inference are required.
    try:
        branch = adapter.answer_context()
        branch.__enter__()
    except Exception as exc:
        raise AnswerIsolationError(f'Answer branch setup failed: {exc}') from exc
    try:
        yield
    except BaseException:
        error = sys.exc_info()
        try:
            branch.__exit__(*error)
        except Exception as exc:
            raise AnswerIsolationError(f'Answer branch restoration failed: {exc}') from exc
        # An adapter must not suppress generation failures or interrupts.
        raise
    else:
        try:
            branch.__exit__(None, None, None)
        except Exception as exc:
            raise AnswerIsolationError(f'Answer branch restoration failed: {exc}') from exc


def execute_stream(adapter, tasks, protocol, media_factory=iter_video, checkpoints=None):
    """Decode once; commit fixed chunks; answer against disposable state branches.

    Decoder lookahead stays runner-only. A partial chunk is retained in a bounded
    buffer and is never committed until full, regardless of query positions.
    Input tasks may omit completed questions during resume: the visual prefix is
    still rebuilt from zero and no prior QA is needed for that reconstruction.
    """
    tasks = sorted(tasks, key=lambda t: (t.query_time_sec, t.sample_id))
    if not tasks:
        return
    if any(t.turns for t in tasks) and not getattr(adapter, 'supports_multi_turn', False):
        raise ValueError('Adapter does not explicitly support multi-turn dialogue')
    first = tasks[0]
    if any(t.stream_id != first.stream_id or t.video_path != first.video_path for t in tasks):
        raise ValueError('execute_stream requires one stream and one full video')
    frames, timestamps = [], []
    count = chunks = 0
    first_ts = last_ts = None
    source = None
    lookahead = None
    exhausted = False
    failure = None
    stage = 'reset'
    reader_state = None
    def restore_candidate(candidate):
        nonlocal timestamps, count, chunks, first_ts, last_ts, reader_state, exhausted, frames, lookahead
        path, metadata, state, frames, ahead = candidate
        lookahead = None
        timestamps = state['timestamps']
        count, chunks = state['count'], state['chunks']
        first_ts, last_ts = state['first_ts'], state['last_ts']
        reader_state = state['reader']
        exhausted = reader_state['exhausted']
        if (type(count) is not int or type(chunks) is not int or chunks < 0
                or len(frames) != len(timestamps) or len(frames) >= protocol['chunk_frames']
                or count != chunks*protocol['chunk_frames']+len(frames)
                or (last_ts is not None and last_ts > first.query_time_sec)
                or timestamps != sorted(set(timestamps))):
            raise ValueError('Checkpoint is incompatible with pending query or chunk progress')
        if timestamps and timestamps[-1] != last_ts:
            raise ValueError('Checkpoint pending frames do not end at consumption cursor')
        if ahead is not None:
            ts = state['lookahead_timestamp']
            if ts != reader_state['last_delivered_sec'] or (last_ts is not None and ts <= last_ts):
                raise ValueError('Invalid checkpoint lookahead cursor')
            lookahead = Chunk([ahead], [ts])
        elif reader_state['last_delivered_sec'] != last_ts:
            raise ValueError('Reader cursor differs from consumed frame without lookahead')
        # Validate the decoder cursor before installing any model state.
        ResumableReader(first.video_path, tasks[-1].query_time_sec,
                        protocol['sample_fps'], media_factory, reader_state)
        adapter.load_checkpoint(path/'adapter', metadata)
        print(f'Checkpoint restored: {path}', flush=True)

    restored = checkpoints.load(first.stream_id, restore=restore_candidate,
                                on_reject=adapter.reset) if checkpoints is not None else None
    if checkpoints is not None and restored is None:
        print('No complete checkpoint for this stream; initializing from its beginning.', flush=True)

    def boundary(force=False):
        if checkpoints is not None:
            state = {'timestamps': timestamps, 'count': count, 'chunks': chunks,
                     'first_ts': first_ts, 'last_ts': last_ts, 'reader': source.state(),
                     'lookahead_timestamp': lookahead.timestamps[0] if lookahead is not None else None}
            checkpoints.boundary(first.stream_id, adapter, state, frames, lookahead, force)

    try:
        try:
            if restored is None:
                adapter.reset()
            # One sampled frame per yield lets the scheduler enforce query bounds
            # before any observation reaches the adapter.
            if checkpoints is not None:
                source = ResumableReader(first.video_path, tasks[-1].query_time_sec,
                                         protocol['sample_fps'], media_factory, reader_state)
                boundary(force=restored is None)
            else:
                source = iter(media_factory(first.video_path, tasks[-1].query_time_sec,
                                           protocol['sample_fps'], 1))
        except (CheckpointStop, CheckpointFailure):
            raise
        except Exception as exc:
            failure = (stage, exc)
        for task in tasks:
            record = new_record(task)
            start = time.perf_counter()
            if failure is None:
                try:
                    stage = 'observe'
                    while True:
                        if lookahead is None and not exhausted:
                            lookahead = next(source, None)
                            exhausted = lookahead is None
                            if lookahead is not None:
                                if len(lookahead.frames) != 1 or len(lookahead.timestamps) != 1:
                                    raise ValueError('Scheduler requires single-frame decoder yields')
                                ts = lookahead.timestamps[0]
                                if not (0 <= ts <= tasks[-1].query_time_sec and
                                        (last_ts is None or ts > last_ts)):
                                    raise ValueError('Noncausal or non-increasing observation timestamp')
                        if exhausted or lookahead.timestamps[0] > task.query_time_sec:
                            break
                        frames.extend(lookahead.frames)
                        timestamps.extend(lookahead.timestamps)
                        last_ts = timestamps[-1]
                        if first_ts is None:
                            first_ts = last_ts
                        count += 1
                        lookahead = None
                        if len(frames) == protocol['chunk_frames']:
                            adapter.observe(frames, timestamps)
                            chunks += 1
                            frames, timestamps = [], []
                            boundary()
                    if getattr(adapter, 'requires_query_boundary', False):
                        # Scheduler time only; preserve native same-frame ordering.
                        adapter.prepare_query(task.query_time_sec)
                    boundary()
                except (CheckpointStop, CheckpointFailure):
                    raise
                except Exception as exc:
                    # A failed persistent update invalidates later state. Do not
                    # keep answering from a possibly corrupted memory.
                    failure = (stage, exc)
            record.update(observed_frames=count, observed_chunks=chunks,
                          first_observed_sec=first_ts, last_observed_sec=last_ts,
                          pending_frames=len(frames), persistent_chunks=chunks,
                          observe_sec=time.perf_counter()-start)
            if failure is not None:
                stage, exc = failure
                record['error'] = {'stage': stage, 'type': type(exc).__name__, 'message': str(exc)}
                record['status'] = 'media_error' if isinstance(exc, FileNotFoundError) else 'inference_error'
                record['stream_state_invalid'] = True
                yield record
                continue
            record['persistent_memory'] = memory_stats(adapter)
            start = time.perf_counter()
            try:
                if not count:
                    raise ValueError('No video observations')
                with isolated_answer(adapter):
                    if frames:
                        adapter.observe(list(frames), list(timestamps))
                    if task.turns:
                        execute_dialogue(adapter, task, record)
                    else:
                        raw = adapter.answer(task.question, copy.deepcopy(task.options))
                        if not isinstance(raw, str):
                            raise TypeError('Adapter answer must be a string')
                        record['raw_output'] = raw
                        record['predicted_option_id'] = adapter.parse_answer(raw, task.options)
                        if record['predicted_option_id'] is not None and record['predicted_option_id'] not in {o['option_id'] for o in task.options}:
                            raise ValueError('Adapter returned an option outside current turn')
                        record['status'] = 'success' if record['predicted_option_id'] else 'parse_error'
                        metadata = adapter.answer_metadata()
                        if metadata:
                            record['answer_metadata'] = copy.deepcopy(metadata)
                    record['memory'] = memory_stats(adapter)
            except Exception as exc:
                record['status'] = 'inference_error'
                record['error'] = {'stage': 'answer_branch', 'type': type(exc).__name__, 'message': str(exc)}
                if isinstance(exc, AnswerIsolationError):
                    record['stream_state_invalid'] = True
                    record['isolation_failed'] = True
            record['answer_sec'] = time.perf_counter()-start
            # Includes branch creation, tail encoding and restoration, not just generation.
            yield record
            if record.get('isolation_failed'):
                # Never observe, answer, or checkpoint this possibly dirty state.
                return
            if checkpoints is not None:
                if record['status'] not in FINAL_CASE_STATUSES:
                    return
                # Caller has durably appended the result before resuming us.
                boundary(force=(getattr(checkpoints, 'audit_stream', None) == first.stream_id
                                and task.sample_id == tasks[-1].sample_id))
    finally:
        if source is not None and hasattr(source, 'close'):
            source.close()


def execute_task(adapter, task, protocol, media_factory=iter_video):
    """Independent-prefix debug mode, using the same causal branch policy."""
    records = execute_stream(adapter, [task], protocol, media_factory)
    try:
        return next(records)
    finally:
        records.close()


def run(config, resume=False, adapter=None, media_factory=iter_video, *, execution_scope=None):
    # Resolve before selection/identity, including callers bypassing load_config.
    # Legacy adapters return their unchanged protocol settings.
    config = copy.deepcopy(config)
    model_class = adapter_class(config['model']['adapter'])
    config['protocol'].update(model_class.video_input_requirements(config['model'], config['protocol']))
    validate_config(config)
    tasks, selection, _ = prepare_tasks(config)
    model_class = adapter_class(config['model']['adapter']) if adapter is None else type(adapter)
    if any(t.turns for t in tasks) and not getattr(model_class, 'supports_multi_turn', False):
        raise ValueError('Selected adapter does not support multi-turn tasks')
    if not config['output_dir']:
        raise ValueError('Set output_dir')
    test_only = adapter is not None
    if adapter is None:
        model = config['model']
        for key in ('upstream_path', 'checkpoint_path'):
            if not model[key] or not Path(model[key]).is_dir():
                raise ValueError(f'Set an existing local {key}; no automatic downloads')
        if not list(Path(model['checkpoint_path']).glob('*.safetensors')) and not list(Path(model['checkpoint_path']).glob('*.bin')):
            raise ValueError('No local checkpoint weight files found')
        for name, path in model_class.additional_model_paths(model).items():
            if not path or not Path(path).is_dir():
                raise ValueError(f'Set an existing local auxiliary model: {name}')
            if not list(Path(path).glob('*.safetensors')) and not list(Path(path).glob('*.bin')):
                raise ValueError(f'No auxiliary checkpoint weights found: {name}')
    media_inventory = {}
    for p in sorted(required_paths(tasks)):
        media_inventory[str(p)] = ({'size': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns}
                                  if p.is_file() else {'missing': True})
    # Output location is not an experimental parameter; selected IDs are frozen.
    resolved = copy.deepcopy(config)
    resolved.pop('output_dir')
    resolved.pop('checkpoint_dir', None)
    model_class = adapter_class(config['model']['adapter'])
    identity = {'config': resolved,
                'selected_ids': [t.sample_id for t in tasks],
                'prompt_version': ({fmt: model_class.prompt_version(fmt)
                                    for fmt in ('single_turn', 'multi_turn')}
                                   if config['selection']['qa_format'] == 'mixed'
                                   else model_class.prompt_version(config['selection']['qa_format'])),
                'harness_files': harness_inventory(),
                'media_inventory': media_inventory, 'media_identity_basis': 'path_size_mtime_not_content_hash',
                'test_only': test_only}
    for task in tasks:
        if isinstance(task.video_path, SegmentedVideo):
            identity['media_index_sha256'] = task.video_path.index_sha256
            break
    checkpoint_root = checkpoint_directory(config['output_dir'], config.get('checkpoint_dir'))
    if config['checkpoint']['enabled'] and not resume and checkpoint_root.exists() and any(checkpoint_root.iterdir()):
        raise ValueError('Checkpoint directory is not empty; choose a fresh run directory or explicit --resume')
    recorder = Recorder(config['output_dir'], identity, selection, resume)
    # Keep the original selection and checkpoint owner. Only execution
    # and checkpoint cleanup are scoped; other models/runs remain unchanged.
    from evaluation.core.execution_scope import bind_scope
    tasks = bind_scope(recorder, tasks, execution_scope)
    recorder.set_storage(config['output_dir'], None if config['protocol']['mode'] in ('native_event_memory_prefix', 'offline_prefix') else str(checkpoint_root))
    checkpoint_config = dict(config['checkpoint'], directory=str(checkpoint_root))
    # Legacy nested storage remains valid; only an explicit override forbids nesting.
    if checkpoint_root == Path(config['output_dir']).resolve()/'checkpoints':
        checkpoint_config.pop('directory')
    audit_stream = (max(t.stream_id for t in tasks)
                    if config.get('checkpoint', {}).get('keep_final_for_audit', False) else None)
    event_stream = config['protocol']['mode'] == 'native_event_memory_stream'
    if config.get('checkpoint', {}).get('enabled', False) and event_stream:
        from evaluation.adapters.eventmemagent.stream_checkpoint import cleanup_completed
        cleanup_completed(checkpoint_root, tasks, recorder.done_ids(), config)
    elif config.get('checkpoint', {}).get('enabled', False):
        # Covers a previous job ending immediately after its final journal write.
        cleanup = Checkpoints(recorder, checkpoint_config)
        done = recorder.done_ids()
        for stream in {t.stream_id for t in tasks}:
            if all(t.sample_id in done for t in tasks if t.stream_id == stream):
                cleanup.finish_stream(stream, keep_latest=(stream == audit_stream))
    pending = [t for t in tasks if t.sample_id not in recorder.done_ids()]
    if not pending:
        return {'selected': len(tasks), 'attempted': 0, 'output_dir': config['output_dir']}
    if adapter is None:
        adapter = model_class()
    enabled = config.get('checkpoint', {}).get('enabled', False)
    if enabled and not event_stream and not getattr(adapter, 'supports_checkpoint', False):
        raise ValueError('Selected adapter does not support checkpoint')
    checkpoints = Checkpoints(recorder, checkpoint_config) if enabled and not event_stream else None
    if checkpoints:
        checkpoints.audit_stream = audit_stream
    index = 0
    status = 'completed'
    from evaluation.core.prefix_runtime import StopController, PrefixStop
    execute_prefix = None
    if config['protocol']['mode'] == 'native_event_memory_prefix':
        from evaluation.core.event_memory_prefix import execute as execute_prefix
    elif event_stream:
        from functools import partial
        from evaluation.core.event_memory_stream import execute
        from evaluation.core.records import strict_identity, signature
        execute_prefix = partial(execute, checkpoint_root=checkpoint_root,
                                 identity=signature(strict_identity(recorder.identity)))
    elif config['protocol']['mode'] == 'offline_prefix':
        from evaluation.core.offline_prefix import execute as execute_prefix
    prefix_stop = StopController(config['checkpoint']['stop_after_sec']) if execute_prefix else None
    try:
        with checkpoints.signals() if checkpoints else prefix_stop.signals() if prefix_stop else nullcontext():
            adapter.load(config['model'])
            recorder.set_runtime(adapter.runtime_info())
            groups = {}
            for task in pending:
                key = task.sample_id if config['protocol']['reset_per_task'] else task.stream_id
                groups.setdefault(key, []).append(task)
            for key in sorted(groups):
                if prefix_stop:
                    records = execute_prefix(adapter, groups[key], config, prefix_stop)
                else:
                    records = execute_stream(adapter, groups[key], config['protocol'], media_factory, checkpoints)
                try:
                    for record in records:
                        recorder.save(record)
                        index += 1
                        print(f'{index}/{len(pending)} {record["sample_id"]}: {record["status"]}', flush=True)
                        if record.get('isolation_failed') or ((checkpoints or prefix_stop) and record['status'] not in FINAL_CASE_STATUSES):
                            status = 'stopped_on_failure'
                            break
                finally:
                    records.close()
                if status == 'stopped_on_failure':
                    break
                if checkpoints:
                    stream = groups[key][0].stream_id
                    checkpoints.finish_stream(stream, keep_latest=(stream == audit_stream))
    except PrefixStop:
        status = 'prefix_stopped'
    except CheckpointStop:
        status = 'checkpoint_stopped'
        # A stop signal can arrive just after the last result was fsynced.
        # Such a stream is already complete and no longer needs recovery copies.
        done = recorder.done_ids()
        for stream in {t.stream_id for t in tasks}:
            if all(t.sample_id in done for t in tasks if t.stream_id == stream):
                checkpoints.finish_stream(stream, keep_latest=(stream == audit_stream))
    finally:
        adapter.close()
    return {'selected': len(tasks), 'attempted': index, 'status': status,
            'output_dir': config['output_dir']}
