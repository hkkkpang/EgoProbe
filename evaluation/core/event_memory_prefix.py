"""Shared same-query native memory, isolated answers, result-level resume."""
import copy
import time
from evaluation.core.dialogue import execute_dialogue
from evaluation.core.prefix_runtime import PrefixStop, write_audit
from evaluation.core.records import signature, FINAL_CASE_STATUSES


def prefix_key(stream, query, config):
    return signature({'construction':config['model']['eventmemagent']['memory_construction'], 'stream':stream,
                      'query':query, 'seed':config['model']['seed']})


def execute(adapter, tasks, config, stop, *, preserve_order=False):
    from evaluation.core.runner import new_record, isolated_answer, AnswerIsolationError, memory_stats
    groups = {}
    ordered = tasks if preserve_order else sorted(tasks,key=lambda t:(t.query_time_sec,t.sample_id))
    for task in ordered:
        groups.setdefault((task.stream_id, task.query_time_sec), []).append(task)
    for (stream, query), group in groups.items():
        stop.check()
        if any(t.video_path != group[0].video_path for t in group):
            raise ValueError('Conflicting prefix media')
        key = prefix_key(stream, query, config)
        begin = time.perf_counter()
        try:
            print(f'EventMemAgent prefix: {stream}; query={query}; pending QA={len(group)}',flush=True)
            audit = adapter.prepare_prefix(group[0].video_path,query,int(key[:8],16),stop.check)
            elapsed = time.perf_counter()-begin
            audit = {**audit,'prefix_id':key,'stream_id':stream,
                     'input_protocol':config['protocol'],'model_config':config['model']}
            reference = write_audit(config['output_dir'],audit)
        except PrefixStop:
            adapter.release_prefix()
            raise
        except Exception as exc:
            adapter.release_prefix()
            row = new_record(group[0])
            row.update(status='inference_error',error={'stage':'prefix_preparation',
                'type':type(exc).__name__,'message':str(exc)})
            yield row
            return
        try:
            for index, task in enumerate(group):
                stop.check()
                # Operational attribution only; never passed into model prompts.
                if hasattr(adapter, 'progress'):
                    adapter.progress.context.update(sample_id=task.sample_id, stream_id=task.stream_id)
                row = new_record(task)
                row.update(prefix_id=key,prefix_audit=reference,
                    prefix_prepare_sec=elapsed,prefix_prepare_charged_sec=elapsed if index == 0 else 0.,
                    observed_frames=audit['sampled_frames'],observed_chunks=None,
                    observation_semantics=config['protocol']['mode'],persistent_memory=memory_stats(adapter))
                if 'incremental' in audit:
                    row['incremental'] = copy.deepcopy(audit['incremental'])
                begin = time.perf_counter()
                try:
                    with isolated_answer(adapter):
                        if task.turns:
                            execute_dialogue(adapter,task,row)
                        else:
                            raw = adapter.answer(task.question,copy.deepcopy(task.options))
                            if not isinstance(raw,str): raise TypeError('Answer must be text')
                            choice = adapter.parse_answer(raw,task.options)
                            if choice is not None and choice not in {x['option_id'] for x in task.options}:
                                raise ValueError('Answer outside options')
                            row.update(raw_output=raw,predicted_option_id=choice,
                                status='success' if choice else 'parse_error',answer_metadata=copy.deepcopy(adapter.answer_metadata()))
                        row['memory'] = memory_stats(adapter)
                except PrefixStop:
                    raise
                except Exception as exc:
                    row.update(status='inference_error',error={'stage':'answer_branch',
                        'type':type(exc).__name__,'message':str(exc)})
                    if isinstance(exc,AnswerIsolationError): row.update(isolation_failed=True,stream_state_invalid=True)
                row['answer_sec'] = time.perf_counter()-begin
                yield row
                if row['status'] not in FINAL_CASE_STATUSES: return
        finally:
            adapter.release_prefix()
