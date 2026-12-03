"""Offline references: shared video input, isolated conversations, journal resume."""
import copy
import time
from evaluation.core.prefix_runtime import PrefixStop, write_audit
from evaluation.core.records import signature, FINAL_CASE_STATUSES
from evaluation.core.dialogue import execute_dialogue


def execute(adapter, tasks, config, stop):
    from evaluation.core.runner import new_record, isolated_answer, AnswerIsolationError
    groups = {}
    for task in sorted(tasks, key=lambda t: (t.query_time_sec, t.sample_id)):
        groups.setdefault((task.stream_id, task.query_time_sec), []).append(task)
    for (stream, query), group in groups.items():
        stop.check()
        if any(t.video_path != group[0].video_path for t in group):
            raise ValueError('Conflicting prefix media')
        key = signature({'stream': stream, 'query': query, 'model': config['model']})
        seed = int(key[:8], 16)
        print(f'Offline prefix: {stream} query={query}; pending QA={len(group)}', flush=True)
        start = time.perf_counter()
        try:
            audit = adapter.prepare_prefix(group[0].video_path, query, seed, stop.check)
            elapsed = time.perf_counter()-start
            reference = write_audit(config['output_dir'], {**audit, 'prefix_id': key,
                'stream_id': stream, 'input_protocol': config['protocol'], 'model_config': config['model']})
        except PrefixStop:
            adapter.release_prefix()
            raise
        except Exception as exc:
            adapter.release_prefix()
            row = new_record(group[0])
            row['error'] = {'stage':'offline_prefix', 'type':type(exc).__name__, 'message':str(exc)}
            yield row
            return
        try:
            for index, task in enumerate(group):
                stop.check()
                row = new_record(task)
                row.update(prefix_id=key, prefix_audit=reference, prefix_prepare_sec=elapsed,
                    prefix_prepare_charged_sec=elapsed if index == 0 else 0.,
                    observed_frames=audit['sampled_frames'], observed_chunks=1,
                    first_observed_sec=audit['samples'][0]['source_sec'] if audit['samples'] else None,
                    last_observed_sec=audit['samples'][-1]['source_sec'] if audit['samples'] else None,
                    observation_semantics=audit.get('observation_semantics','offline_prefix'))
                begin = time.perf_counter()
                try:
                    with isolated_answer(adapter):
                        if task.turns:
                            execute_dialogue(adapter, task, row)
                        else:
                            raw = adapter.answer(task.question, copy.deepcopy(task.options))
                            if not isinstance(raw, str): raise TypeError('Answer must be text')
                            choice = adapter.parse_answer(raw, task.options)
                            if choice is not None and choice not in {o['option_id'] for o in task.options}:
                                raise ValueError('Answer outside current options')
                            row.update(raw_output=raw, predicted_option_id=choice,
                                status='success' if choice is not None else 'parse_error',
                                answer_metadata=copy.deepcopy(adapter.answer_metadata()))
                        row['memory'] = adapter.memory_stats()
                except Exception as exc:
                    row.update(status='inference_error', error={'stage':'answer_branch',
                        'type':type(exc).__name__, 'message':str(exc)})
                    if isinstance(exc, AnswerIsolationError):
                        row.update(isolation_failed=True, stream_state_invalid=True)
                row['answer_sec'] = time.perf_counter()-begin
                yield row
                if row['status'] not in FINAL_CASE_STATUSES: return
        finally:
            adapter.release_prefix()
