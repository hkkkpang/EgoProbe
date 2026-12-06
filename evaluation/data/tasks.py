"""Frozen package loading and eligibility; annotations never go to the adapter."""
from dataclasses import dataclass
from collections import Counter
from pathlib import Path

from evaluation.data.package import PUBLIC_PACKAGE_FORMAT, indexed, load_package, model_turn
from evaluation.data.egolife_index import SegmentedVideo, load_index


@dataclass(frozen=True)
class Task:
    sample_id: str
    stream_id: str
    query_time_sec: float
    video_path: Path | SegmentedVideo | None
    declared_duration_sec: float
    question: str
    options: list
    turns: tuple = ()
    yes_option_id: str | None = None

    @property
    def qa_format(self):
        return 'multi_turn' if self.turns else 'single_turn'


def prepare_tasks(config):
    if not config['package_path']:
        raise ValueError('Set package_path in the deployment config')
    questions, annotations, streams, manifest = load_package(config['package_path'])
    ai, si = indexed(annotations, 'sample_id'), indexed(streams, 'stream_id')
    public_release = manifest.get('package_format') == PUBLIC_PACKAGE_FORMAT
    selection = config['selection']
    sources = ('qaego4d', 'egolife') if selection['source'] == 'all' else (selection['source'],)
    roots = config['media_roots']
    if not public_release:
        unknown_roots = set(roots) - set(manifest['media_roots'])
        if unknown_roots:
            raise ValueError(f'Unknown media root IDs: {sorted(unknown_roots)}')
        roots = {**manifest['media_roots'], **roots}
    subsets = ('clean', 'occurrence') if selection['subset'] == 'all' else (selection['subset'],)
    candidates = [q for q in questions if q['source_dataset'] in sources
                  and (selection['qa_format'] == 'mixed' or q['qa_format'] == selection['qa_format'])
                  and ai[q['sample_id']]['context']['subset'] in subsets]
    requested = set(selection['sample_ids'])
    if requested:
        missing = requested - {q['sample_id'] for q in candidates}
        if missing:
            raise ValueError(f'Requested IDs outside supported subset: {sorted(missing)}')
        candidates = [q for q in candidates if q['sample_id'] in requested]
    # Keep the original per-source ordering. The limit applies to the combined selection.
    candidates.sort(key=lambda q: (sources.index(q['source_dataset']),
                                    q['query_time_sec'] if q['source_dataset'] == 'egolife' else 0,
                                    q['sample_id']))
    if selection['limit'] is not None:
        candidates = candidates[:selection['limit']]
    candidate_sources = {q['source_dataset'] for q in candidates}
    if public_release:
        for source in sorted(candidate_sources):
            root_id = f'{source}_video'
            if not roots.get(root_id):
                raise ValueError(f'Set media_roots.{root_id} to the local source video directory')
    ego_source = index_report = None
    if 'egolife' in candidate_sources:
        root = Path(roots['egolife_video']).expanduser()
        if not root.is_absolute():
            root = Path(config['package_path'])/root
        ego_source, index_report = load_index(config['media_index_path'], root)
    tasks, excluded = [], []
    for q in candidates:
        a = ai[q['sample_id']]
        is_clean = a['context']['subset'] == 'clean'
        reason = None
        if not public_release and not is_clean:
            flags = set(a['review']['quality_flags'])
            if 'rejected' in (a['review']['qa_status'], a['context']['condition_review']):
                reason = 'review_rejected'
            elif 'duplicate_option_text' in flags or (
                    q['source_dataset'] != 'egolife' and 'identity_grounding_required' in flags):
                reason = 'requires_input_or_option_review'
            elif not selection['allow_provisional'] and (
                    a['review']['qa_status'] != 'accepted' or a['context']['condition_review'] != 'confirmed'):
                reason = 'provisional_not_allowed'
        multi = q['qa_format'] == 'multi_turn'
        turns = tuple(model_turn(q, tid) for tid in (('r1', 'r2') if multi else ('r1',)))
        projection = turns[0]
        yes_id = None
        for i, t in enumerate(turns):
            n = 2 if multi and i == 0 else 4
            if [o['option_id'] for o in t['options']] != [f'o{k}' for k in range(n)]:
                raise ValueError(f'Invalid turn options: {q["sample_id"]}')
            if not is_clean and len({o['text'].strip().casefold() for o in t['options']}) != n:
                reason = 'duplicate_option_text'
        if multi:
            binary = {o['text'].strip().casefold(): o['option_id'] for o in projection['options']}
            if set(binary) != {'yes', 'no'}:
                raise ValueError('Multi-turn R1 must have explicit Yes/No options')
            yes_id = binary['yes']
        if reason:
            excluded.append({'sample_id': q['sample_id'], 'reason': reason})
            continue
        stream = si[q['stream_id']]
        if q['source_dataset'] == 'egolife':
            if (stream['source_stream_id'] != 'A1_JAKE' or stream['time_origin'] != 'DAY1_00:00:00'
                    or stream['coordinate_system'] != 'participant_global'):
                raise ValueError('Initial EgoLife reader requires A1_JAKE participant-global time')
            if not 0 <= q['query_time_sec'] <= ego_source.timeline_end_sec:
                raise ValueError('Query outside EgoLife DAY1-DAY7 timeline')
            tasks.append(Task(q['sample_id'], q['stream_id'], q['query_time_sec'], ego_source,
                              ego_source.timeline_end_sec, projection['question'], projection['options'],
                              turns if multi else (), yes_id))
            continue
        if public_release:
            root_id = 'qaego4d_video'
            relative_path = f"{stream['source_stream_id']}.mp4"
            duration = stream['duration_sec']
        else:
            segment, = stream['segments']
            if segment['media_start_sec'] != 0 or segment['source_start_sec'] != 0:
                raise ValueError('Evaluation requires a zero-origin full-video mapping')
            root_id = segment['media_path']['root_id']
            relative_path = segment['media_path']['relative_path']
            duration = segment['source_end_sec']
        root = Path(roots[root_id]).expanduser()
        if not root.is_absolute():
            root = Path(config['package_path']) / root
        root = root.resolve()
        path = (root / relative_path).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Media path escapes its configured root')
        if public_release and not path.is_file():
            official_path = (root / 'v1' / 'full_scale' / relative_path).resolve()
            if official_path.is_file():
                if not official_path.is_relative_to(root):
                    raise ValueError('Media path escapes its configured root')
                path = official_path
        tasks.append(Task(q['sample_id'], q['stream_id'], q['query_time_sec'], path,
                          duration, projection['question'], projection['options'],
                          turns if multi else (), yes_id))
    if not tasks:
        raise ValueError(f'No eligible tasks; exclusions: {excluded}')
    report = {'candidate_count': len(candidates), 'eligible_count': len(tasks),
              'qa_format': selection['qa_format'],
              'dialogue_protocol': manifest['task_protocols']['multi_turn'] if selection['qa_format'] in ('multi_turn', 'mixed') else None,
              'excluded': excluded, 'allow_provisional': selection['allow_provisional'],
              'media_inventory_basis': 'runtime paths, not exported availability flags'}
    # Audit-only metadata; do not add labels, flags or matching references to Task.
    selected_ids = {t.sample_id for t in tasks}
    report['by_format'] = {}
    for fmt in ('single_turn', 'multi_turn'):
        members = [q for q in candidates if q['qa_format'] == fmt]
        admitted = sum(q['sample_id'] in selected_ids for q in members)
        report['by_format'][fmt] = {'candidate_count': len(members),
                                  'eligible_count': admitted,
                                  'excluded_count': len(members)-admitted}
    report['by_subset'] = {}
    for subset in subsets:
        group = [q for q in candidates if ai[q['sample_id']]['context']['subset'] == subset]
        selected = [ai[q['sample_id']] for q in group if q['sample_id'] in selected_ids]
        report['by_subset'][subset] = {
            'candidate_count': len(group), 'eligible_count': len(selected),
            'excluded_count': len(group)-len(selected),
            'admission_policy': 'frozen_public_selection',
        }
        if not public_release:
            report['by_subset'][subset].update(
                qa_status_counts=dict(Counter(a['review']['qa_status'] for a in selected)),
                condition_review_counts=dict(Counter(a['context']['condition_review'] for a in selected)),
                quality_flag_counts=dict(Counter(f for a in selected for f in a['review']['quality_flags'])),
                admission_policy='all_selected_no_quality_filter' if subset == 'clean' else 'existing_occurrence_quality_filter',
            )
    report['warnings'] = (['Clean review/quality flags are retained as metadata only; '
                           'allow_provisional applies to occurrence, not clean.']
                          if not public_release and 'clean' in subsets else [])
    if not public_release and ego_source is not None:
        report['warnings'].append('EgoLife identity_grounding_required is metadata only, not an admission gate; no additional identity input is supplied.')
    if selection['source'] == 'all':
        report['by_source'] = {}
        for source in sources:
            ids = [q['sample_id'] for q in candidates if q['source_dataset'] == source]
            admitted = sum(sid in selected_ids for sid in ids)
            report['by_source'][source] = {'candidate_count': len(ids), 'eligible_count': admitted,
                                           'excluded_count': len(ids) - admitted}
    ego_queries = [t.query_time_sec for t in tasks if isinstance(t.video_path, SegmentedVideo)]
    if ego_queries:
        end = max(ego_queries)
        required = [s for s in ego_source.segments if s.start_sec <= end]
        report['segmented_media'] = {
            'participant': 'A1_JAKE', 'index_sha256': ego_source.index_sha256,
            'indexed_segments': len(ego_source.segments), 'required_segments': len(required),
            'query_min_sec': min(ego_queries), 'query_max_sec': end,
            'first_recording_sec': ego_source.segments[0].start_sec,
            'wall_span_to_last_query_sec': max(0, end-ego_source.segments[0].start_sec),
            'recorded_prefix_sec': sum(max(0, min(end,s.effective_end_sec)-s.start_sec) for s in required),
            'inventory_completeness': index_report['inventory_completeness'],
            'gap_count': len(index_report['gaps']), 'small_overlap_count': len(index_report['small_overlaps']),
        }
        report['warnings'].append('Index gaps are unclassified; metadata probing does not verify all video frames.')
    return tasks, report, manifest
