"""Schema builders copied from the benchmark exporter for synthetic test fixtures."""
import copy

from evaluation.data.package import require, sid


def question(source, record, source_qa, source_ref, stream, query, turns, parent=None):
    return {'sample_id': sid(source, record, parent is not None), 'source_dataset': source,
            'source_qa_id': str(source_qa), 'source_ref': source_ref, 'parent_id': parent,
            'qa_format': 'multi_turn' if parent is not None else 'single_turn',
            'stream_id': f'{source}:{"participant" if source == "egolife" else "video"}:{stream}',
            'query_time_sec': query,
            'coordinate_system': 'participant_global' if source == 'egolife' else 'video_relative',
            'turns': turns}


def annotation(q, context, answers, options, source_status, dialogue=None, flags=None):
    return {'sample_id': q['sample_id'], 'answers': answers, 'context': copy.deepcopy(context),
            'option_annotations': options, 'dialogue_occurrence_ids': dialogue or [],
            'review': {'source_status': source_status, 'qa_status': 'pending',
                       'temporal_status': 'pending', 'quality_flags': flags or []}}


def answer(t, i):
    require(isinstance(i, int) and not isinstance(i, bool), 'invalid answer index')
    return {'turn_id': t, 'correct_option_id': f'o{i}'}


def context(subset, basis, evidence, related, matching=None, completeness='partial'):
    return {'subset': subset, 'condition_review': 'pending', 'condition_basis': basis,
            'target_evidence': evidence, 'related_occurrences': related,
            'occurrence_completeness': completeness, 'control_matching': matching}
