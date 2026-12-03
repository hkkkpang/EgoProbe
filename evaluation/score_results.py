"""Score one EgoProbe run or aggregate compatible runs across the two video sources."""
import argparse
import json
from collections import Counter
from pathlib import Path

from evaluation.core.records import read_attempts
from evaluation.data.package import load_package


SOURCES = ('qaego4d', 'egolife')


def _score_multi(records, annotations, selected_ids):
    ai = {a['sample_id']: a for a in annotations}
    latest = {}
    for r in records:
        if r['sample_id'] not in selected_ids:
            raise ValueError('Prediction outside frozen run selection')
        latest[r['sample_id']] = r
    counts, endings = Counter(), Counter()
    r1_correct = triggered = r2_correct = joint = 0
    for sid in selected_ids:
        gt = {x['turn_id']: x['correct_option_id'] for x in ai[sid]['answers']}
        if set(gt) != {'r1', 'r2'}:
            raise ValueError('Multi-turn scoring requires both turn annotations')
        r = latest.get(sid)
        if r is None:
            counts['not_run'] += 1
            continue
        counts[r['status']] += 1
        endings[r.get('end_reason') or r['status']] += 1
        turns = r.get('turns', [])
        if len({t['turn_id'] for t in turns}) != len(turns):
            raise ValueError('Duplicate turn results')
        by_turn = {t['turn_id']: t for t in turns}
        if set(by_turn) - {'r1', 'r2'}:
            raise ValueError('Unexpected turn result')
        for tid, row in by_turn.items():
            allowed = {'o0', 'o1'} if tid == 'r1' else {'o0', 'o1', 'o2', 'o3'}
            if row['status'] == 'success' and row.get('predicted_option_id') not in allowed:
                raise ValueError('Successful turn has invalid normalized option')
        one, two = by_turn.get('r1', {}), by_turn.get('r2', {})
        # Package schema fixes R1 options to [Yes, No]. Check structural branch
        # consistency without re-parsing any model-specific output strings.
        if two and two['status'] != 'not_asked' and not (
                one.get('status') == 'success' and one.get('predicted_option_id') == 'o0'):
            raise ValueError('R2 executed without a successful Yes response')
        if r['status'] == 'success':
            valid_no = (r.get('end_reason') == 'r1_no' and one.get('status') == 'success'
                        and one.get('predicted_option_id') == 'o1' and two.get('status') == 'not_asked')
            valid_r2 = (r.get('end_reason') == 'r2_completed' and two.get('status') == 'success')
            if not (valid_no or valid_r2):
                raise ValueError('Inconsistent completed dialogue record')
        good1 = one.get('status') == 'success' and one.get('predicted_option_id') == gt['r1']
        asked2 = bool(two) and two['status'] != 'not_asked'
        good2 = two.get('status') == 'success' and two.get('predicted_option_id') == gt['r2']
        r1_correct += good1
        triggered += asked2
        r2_correct += good2
        joint += good1 and good2 and r['status'] == 'success'
    total = len(selected_ids)
    return {'qa_format': 'multi_turn', 'selected_tasks': total, 'correct': joint,
            'accuracy_over_selected': joint/total if total else None,
            'end_to_end_accuracy': joint/total if total else None,
            'r1_correct': r1_correct, 'r1_accuracy': r1_correct/total if total else None,
            'r2_triggered': triggered, 'r2_trigger_rate': triggered/total if total else None,
            'r2_correct': r2_correct, 'r2_conditional_accuracy': r2_correct/triggered if triggered else None,
            'status_counts': dict(counts), 'end_reason_counts': dict(endings),
            'complete': counts['not_run'] == 0,
            'all_cases_finished_successfully': counts['success'] == total,
            'note': 'R1 ground truth is Yes-only in current package; not balanced binary recognition. '
                    'R2 failures remain in triggered denominator; all cases remain in end-to-end denominator.'}


def _score_records(records, annotations, selected_ids):
    ai = {a['sample_id']: a for a in annotations}
    # Latest attempt wins; the writer preserves earlier attempts for audit.
    latest = {}
    for r in records:
        if r['sample_id'] not in selected_ids:
            raise ValueError('Prediction outside frozen run selection')
        latest[r['sample_id']] = r
    counts, correct = Counter(), 0
    for sample_id in selected_ids:
        if sample_id not in ai:
            raise ValueError('Missing scoring annotation')
        r = latest.get(sample_id)
        if r is None:
            counts['not_run'] += 1
            continue
        counts[r['status']] += 1
        if r['status'] == 'success':
            parsed = r.get('predicted_option_id')
            if parsed not in ('o0', 'o1', 'o2', 'o3'):
                raise ValueError('Successful prediction has invalid normalized option')
            correct += parsed == ai[sample_id]['answers'][0]['correct_option_id']
    total = len(selected_ids)
    return {'selected_tasks': total, 'correct': correct, 'status_counts': dict(counts),
            'accuracy_over_selected': correct / total if total else None,
            'complete': counts['not_run'] == 0,
            'note': 'All selected tasks remain in denominator, including runtime/parse failures; provisional development result.'}


def _progress(result):
    """Keep frozen-selection scores; additionally label provisional denominators."""
    counts = result['status_counts']
    attempted = result['selected_tasks'] - counts.get('not_run', 0)
    finished = counts.get('success', 0) + counts.get('parse_error', 0)
    result.update(attempted_tasks=attempted, finished_tasks=finished,
                  accuracy_over_attempted=result['correct']/attempted if attempted else None,
                  accuracy_over_finished=result['correct']/finished if finished else None)
    if result.get('qa_format') == 'multi_turn':
        result['r1_accuracy_over_attempted'] = result['r1_correct']/attempted if attempted else None
        result['r2_trigger_rate_over_attempted'] = result['r2_triggered']/attempted if attempted else None


def score_records(records, annotations, selected_ids, qa_format='single_turn', *, questions=None):
    if qa_format not in ('single_turn', 'multi_turn', 'mixed'):
        raise ValueError('Unsupported scoring format')
    if len(set(selected_ids)) != len(selected_ids):
        raise ValueError('Duplicate selected IDs')
    if questions is not None:
        qi = {q['sample_id']: q for q in questions}
        for sid in selected_ids:
            if sid not in qi or qi[sid]['qa_format'] not in ('single_turn', 'multi_turn'):
                raise ValueError('Unknown selected sample/format')
            if qa_format != 'mixed' and qi[sid]['qa_format'] != qa_format:
                raise ValueError('Selected sample format differs from run')
        for r in records:
            if r['sample_id'] not in selected_ids:
                raise ValueError('Prediction outside frozen run selection')
            # Old single-turn journals legitimately have no qa_format field.
            if r.get('qa_format', qi[r['sample_id']]['qa_format']) != qi[r['sample_id']]['qa_format']:
                raise ValueError('Prediction format differs from frozen question')
    if qa_format == 'mixed':
        if questions is None:
            raise ValueError('Mixed scoring requires frozen questions')
        groups = {}
        for fmt in ('single_turn', 'multi_turn'):
            ids = [sid for sid in selected_ids if qi[sid]['qa_format'] == fmt]
            members = set(ids)
            groups[fmt] = score_records([r for r in records if r['sample_id'] in members],
                                       annotations, ids, fmt, questions=questions)
        counts = Counter()
        for score in groups.values():
            counts.update(score['status_counts'])
        return {'qa_format': 'mixed', 'selected_tasks': len(selected_ids),
                'attempted_tasks': sum(s['attempted_tasks'] for s in groups.values()),
                'finished_tasks': sum(s['finished_tasks'] for s in groups.values()),
                'status_counts': dict(counts), 'complete': counts['not_run'] == 0,
                'all_cases_finished_successfully': counts['success'] == len(selected_ids),
                'by_format': groups,
                'note': 'Shared observation, isolated QA episodes. No combined single/multi accuracy.'}
    scorer = _score_multi if qa_format == 'multi_turn' else _score_records
    result = scorer(records, annotations, selected_ids)
    _progress(result)
    ai = {a['sample_id']: a for a in annotations}
    has_review_metadata = any('review' in a for a in annotations)
    result['by_subset'] = {}
    for subset in ('clean', 'occurrence'):
        ids = [sid for sid in selected_ids if ai[sid]['context']['subset'] == subset]
        members = set(ids)
        group = scorer([r for r in records if r['sample_id'] in members], annotations, ids)
        _progress(group)
        if has_review_metadata:
            group['qa_status_counts'] = dict(Counter(ai[sid]['review']['qa_status'] for sid in ids))
            group['condition_review_counts'] = dict(Counter(ai[sid]['context']['condition_review'] for sid in ids))
            group['quality_flag_counts'] = dict(Counter(f for sid in ids for f in ai[sid]['review']['quality_flags']))
        result['by_subset'][subset] = group
    return result


def score_run(run_dir, package_path=None, *, write=True):
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir/'run_manifest.json').read_text())
    identity = manifest['identity']
    package = Path(package_path or identity['config']['package_path'])
    questions, annotations, _, _ = load_package(package)
    records = read_attempts(run_dir/'predictions.jsonl')
    if any(r['run_id'] != manifest['run_id'] for r in records):
        raise ValueError('Mixed run identities')
    selection = identity['config']['selection']
    qa_format = selection.get('qa_format', 'single_turn')
    selected_ids = identity['selected_ids']
    scores = score_records(records, annotations, selected_ids, qa_format, questions=questions)
    if selection.get('source') == 'all':
        source_by_id = {q['sample_id']: q['source_dataset'] for q in questions}
        by_source = {}
        for source in SOURCES:
            ids = [sid for sid in selected_ids if source_by_id[sid] == source]
            members = set(ids)
            source_records = [row for row in records if row['sample_id'] in members]
            by_source[source] = score_records(source_records, annotations, ids, qa_format, questions=questions)
        scores.update(by_source=by_source, macro=macro(by_source, qa_format),
                      macro_by_subset=macro_by_subset(by_source, qa_format))
    scores.update({'run_id': manifest['run_id'], 'test_only': identity['test_only']})
    revisions = {entry['revision']: entry for entry in manifest.get('code_revisions', [])}
    for entry in manifest.get('execution_history', []):
        if 'code_revision' in entry:
            revisions.setdefault(entry['code_revision'], {
                'revision': entry['code_revision'], 'timestamp_utc': entry['timestamp_utc'],
                'journal_count': entry['journal_count'],
            })
    revision_ids = set(revisions) | {record['code_revision'] for record in records if 'code_revision' in record}
    scores['code_changed_during_run'] = len(revision_ids) > 1
    scores['code_revision_history'] = list(revisions.values())
    if write:
        (run_dir/'scores.json').write_text(json.dumps(scores, indent=2, ensure_ascii=False)+'\n')
    return scores


def compatibility(identity):
    config = identity['config']
    # Deployment paths/device placement and checkpoint scheduling may differ.
    model = {k: v for k, v in config['model'].items()
             if k not in ('upstream_path', 'checkpoint_path', 'device')}
    return {'model': model, 'protocol': config['protocol'],
            'qa_format': config['selection']['qa_format'],
            'subset': config['selection']['subset'],
            'allow_provisional': config['selection']['allow_provisional'],
            **{k: identity[k] for k in ('prompt_version', 'test_only')}}


def macro(scores, qa_format):
    if qa_format == 'mixed':
        return {'by_format': {fmt: macro({s: v['by_format'][fmt] for s, v in scores.items()}, fmt)
                              for fmt in ('single_turn', 'multi_turn')}}
    fields = ['accuracy_over_selected']
    if qa_format == 'multi_turn':
        fields += ['r1_accuracy', 'r2_trigger_rate', 'r2_conditional_accuracy', 'end_to_end_accuracy']
    result = {}
    for field in fields:
        defined = {s: value[field] for s, value in scores.items() if value[field] is not None}
        result[field] = sum(defined.values())/len(defined) if defined else None
        result[field+'_sources'] = list(defined)
    return result


def macro_by_subset(scores, qa_format):
    if qa_format == 'mixed':
        return {fmt: macro_by_subset({s: v['by_format'][fmt] for s, v in scores.items()}, fmt)
                for fmt in ('single_turn', 'multi_turn')}
    return {subset: macro({s: v['by_subset'][subset] for s, v in scores.items()}, qa_format)
            for subset in ('clean', 'occurrence')}


def journal_stamp(path):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def aggregate_runs(qaego4d_run, egolife_run, package_path=None):
    directories = dict(zip(SOURCES, map(lambda p: Path(p).resolve(), (qaego4d_run, egolife_run))))
    manifests, identities, records, scores, journal_stamps = {}, {}, [], {}, {}
    selected, seen, reference = [], set(), None
    for source, path in directories.items():
        manifest = json.loads((path/'run_manifest.json').read_text())
        identity = manifest['identity']
        if identity['config']['selection']['source'] != source:
            raise ValueError(f'{source} argument does not contain a {source} run')
        contract = compatibility(identity)
        if reference is not None and contract != reference:
            changed = [k for k in contract if contract[k] != reference[k]]
            raise ValueError(f'Incompatible source runs: {changed}')
        reference = contract
        ids = identity['selected_ids']
        if not ids or len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError('Empty/duplicate/overlapping selected sample IDs')
        seen.update(ids); selected.extend(ids)
        journal = path/'predictions.jsonl'
        journal_stamps[source] = journal_stamp(journal)
        scores[source] = score_run(path, package_path, write=False)
        # Never trust an outdated scores.json after resume; recompute from journal.
        records.extend(read_attempts(journal))
        if journal_stamps[source] != journal_stamp(journal):
            raise ValueError('Prediction journal changed during aggregation; retry after the run pauses or finishes')
        manifests[source], identities[source] = manifest, identity
    package = Path(package_path or identities['qaego4d']['config']['package_path'])
    questions, annotations, _, pm = load_package(package)
    qi = {q['sample_id']: q for q in questions}
    ai = {a['sample_id']: a for a in annotations}
    qa_format = reference['qa_format']
    for source, identity in identities.items():
        subsets = ('clean', 'occurrence') if reference['subset'] == 'all' else (reference['subset'],)
        for sid in identity['selected_ids']:
            if (sid not in qi or qi[sid]['source_dataset'] != source
                    or (qa_format != 'mixed' and qi[sid]['qa_format'] != qa_format)
                    or ai[sid]['context']['subset'] not in subsets):
                raise ValueError('Selected sample does not match declared source/format/subset')
    micro = score_records(records, annotations, selected, qa_format, questions=questions)
    status = micro['status_counts']
    warnings = []
    for source in SOURCES:
        if scores[source].get('code_changed_during_run'):
            warnings.append(f'{source}: code changed during resume; inspect source code_revision_history before comparing results.')
    if status.get('not_run', 0):
        warnings.append('Some selected cases have no prediction; retained in denominator.')
    if any(n and k not in ('success', 'not_run') for k, n in status.items()):
        warnings.append('Runtime/parse failures remain in denominators; success is not correctness.')
    for source, identity in identities.items():
        selection = identity['config']['selection']
        if selection['sample_ids'] or selection['limit'] is not None:
            warnings.append(f'{source}: explicit/limited selection; not a full-source evaluation.')
        if manifests[source]['selection'].get('excluded'):
            warnings.append(f'{source}: admission exclusions exist; see source selection report.')
    # Report software/hardware differences without treating different GPU allocations as a protocol change.
    if manifests['qaego4d']['runtime'] != manifests['egolife']['runtime']:
        warnings.append('Runtime environments differ; inspect the preserved runtime records.')
    return {'schema_version': 'source-aggregate-v2' if qa_format == 'mixed' else 'source-aggregate-v1', 'qa_format': qa_format,
            'package_version': pm['package_version'], 'test_only': reference['test_only'],
            'compatibility': reference, 'by_source': scores, 'micro': micro,
            'macro': macro(scores, qa_format),
            'macro_by_subset': macro_by_subset(scores, qa_format),
            'all_selected_attempted': status.get('not_run', 0) == 0,
            'all_selected_executed_successfully': status.get('success', 0) == len(selected),
            'runs': {s: {'run_dir': str(directories[s]), 'run_id': manifests[s]['run_id'],
                        'journal_file': journal_stamps[s],
                        'selection': manifests[s]['selection'], 'config': identities[s]['config'],
                        'runtime': manifests[s]['runtime']} for s in SOURCES},
            'warnings': warnings,
            'note': 'Micro is pooled counts, macro is equal source weighting. Undefined source metrics are null and excluded from macro with explicit source lists. No causal clean/occurrence claim.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    score = commands.add_parser('score', help='Score one prediction run')
    score.add_argument('--run-dir', required=True)
    score.add_argument('--package-path', help='Local path to the evaluation package')
    aggregate = commands.add_parser('aggregate', help='Combine QaEgo4D and EgoLife runs')
    aggregate.add_argument('--qaego4d-run', required=True)
    aggregate.add_argument('--egolife-run', required=True)
    aggregate.add_argument('--package-path', help='Relocated copy of the same frozen merged package')
    aggregate.add_argument('--output', help='New summary JSON; existing files are never overwritten')
    args = parser.parse_args()
    if args.command == 'score':
        print(json.dumps(score_run(args.run_dir, args.package_path), ensure_ascii=False, indent=2))
        return

    result = aggregate_runs(args.qaego4d_run, args.egolife_run, args.package_path)
    encoded = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if args.output:
        with Path(args.output).open('x', encoding='utf-8') as file:
            file.write(encoded)
        print(f'Aggregate written: {args.output}')
    else:
        print(encoded)


if __name__ == '__main__':
    main()
