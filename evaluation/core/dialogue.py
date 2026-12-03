"""Model-independent, conditional two-turn dialogue execution. No GT access."""
import copy
import time
from evaluation.adapters.base import AnswerResult


def execute_dialogue(adapter, task, record):
    history = []
    record.update(qa_format='multi_turn', turns=[], end_reason=None)
    for i, turn in enumerate(task.turns):
        row = {'turn_id': f'r{i+1}', 'raw_output': None, 'predicted_option_id': None,
               'status': 'inference_error', 'error': None}
        record['turns'].append(row)
        start = time.perf_counter()
        try:
            result = adapter.answer_turn(turn['question'], copy.deepcopy(turn['options']), copy.deepcopy(history))
            if not isinstance(result, AnswerResult) or not isinstance(result.raw_output, str):
                raise TypeError('answer_turn must return AnswerResult with raw text')
            if result.predicted_option_id is not None and result.predicted_option_id not in {o['option_id'] for o in turn['options']}:
                raise ValueError('Adapter returned an option outside current turn')
            row.update(raw_output=result.raw_output, predicted_option_id=result.predicted_option_id,
                       status='success' if result.predicted_option_id is not None else 'parse_error')
            metadata = adapter.answer_metadata()
            if metadata:
                row['answer_metadata'] = copy.deepcopy(metadata)
        except Exception as exc:
            row['error'] = {'type': type(exc).__name__, 'message': str(exc)}
        row['answer_sec'] = time.perf_counter()-start
        if row['status'] != 'success':
            record.update(status=row['status'], end_reason=f'r{i+1}_{row["status"]}')
            break
        history.append({**copy.deepcopy(turn), 'raw_output': row['raw_output']})
        if i == 0 and row['predicted_option_id'] != task.yes_option_id:
            record.update(status='success', end_reason='r1_no')
            break
        if i == 1:
            record.update(status='success', end_reason='r2_completed')
    if len(record['turns']) == 1:
        record['turns'].append({'turn_id': 'r2', 'status': 'not_asked',
            'reason': record['end_reason'], 'raw_output': None, 'predicted_option_id': None})
