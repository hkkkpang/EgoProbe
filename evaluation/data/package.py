"""Package I/O, provenance audit, validation and model-safe turn projection."""
import copy
import hashlib
import json
import math
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

PUBLIC_PACKAGE_FORMAT = 'egoprobe_release'
PUBLIC_TO_INTERNAL_SUBSET = {'base': 'clean', 'echo': 'occurrence'}
JSONL_RECORD_FILES = ('questions.jsonl', 'annotations.jsonl', 'streams.jsonl')

PROTOCOLS = {
    'multi_turn': {'on_yes': 'r2', 'on_no': 'end', 'new_video_between_rounds': False},
    'target_grounding_turns': {'single_turn': 'r1', 'multi_turn': 'r2'},
    'pending': ['viewing_start', 'memory_reset', 'clock_exposure', 'grounding_metric'],
}

def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rows(path):
    with Path(path).open(encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            require(bool(line.strip()), f'{path}:{n}: empty row')
            yield json.loads(line)


def indexed(items, key):
    out = {}
    for row in items:
        value = row[key]
        require(value not in out, f'duplicate {key}: {value}')
        out[value] = row
    return out


def ref(artifact, record, pointer=None):
    result = {'artifact_id': artifact, 'record_id': record}
    if pointer is not None:
        result['pointer'] = pointer
    return result


def pointer_get(row, pointer):
    if not pointer:
        return row
    require(pointer.startswith('/'), f'invalid JSON Pointer: {pointer}')
    for token in pointer[1:].split('/'):
        token = token.replace('~1', '/').replace('~0', '~')
        row = row[int(token)] if isinstance(row, list) else row[token]
    return row


class Sources:
    def __init__(self):
        self.artifacts = {}

    def register(self, name, path, id_field=None):
        path = Path(path).resolve()
        value = {'artifact_id': name, 'path': str(path), 'id_field': id_field,
                 'sha256': digest(path)}
        require(name not in self.artifacts or self.artifacts[name] == value,
                f'artifact collision: {name}')
        self.artifacts[name] = value
        return path

    def read(self, name, path, id_field):
        return indexed(rows(self.register(name, path, id_field)), id_field)

    def audit(self, questions, annotations):
        references = []
        def walk(value):
            if isinstance(value, dict):
                if 'artifact_id' in value and 'record_id' in value:
                    references.append(value)
                else:
                    for v in value.values():
                        walk(v)
            elif isinstance(value, list):
                for v in value:
                    walk(v)
        walk(questions)
        walk(annotations)
        grouped = {}
        for r in references:
            require(r['artifact_id'] in self.artifacts, f'unknown artifact: {r}')
            grouped.setdefault(r['artifact_id'], {}).setdefault(r['record_id'], []).append(r)
        for name, artifact in self.artifacts.items():
            requested = grouped.get(name, {})
            if artifact['id_field'] is None:
                require(not requested, f'non-indexed source: {name}')
                continue
            seen = set()
            for row in rows(artifact['path']):
                key = row[artifact['id_field']]
                require(key not in seen, f'duplicate source ID: {name}/{key}')
                seen.add(key)
                for r in requested.get(key, []):
                    pointer_get(row, r.get('pointer'))
            require(set(requested) <= seen, f'missing source records: {name}')
        return len(references)


def temporal(start, end=None):
    end = start if end is None else end
    require(all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                for v in (start, end)), 'nonfinite/invalid time')
    require(0 <= start <= end, f'invalid time range: {start}, {end}')
    return ({'type': 'point', 'time_sec': start} if start == end else
            {'type': 'interval', 'start_sec': start, 'end_sec': end})


def bounds(e):
    if e['type'] == 'point':
        require(set(e) == {'type', 'time_sec'}, 'invalid point fields')
        start = end = e['time_sec']
    else:
        require(e['type'] == 'interval' and set(e) == {'type', 'start_sec', 'end_sec'},
                'invalid interval fields')
        start, end = e['start_sec'], e['end_sec']
        require(start < end, 'interval must have positive duration')
    temporal(start, end)
    return start, end


def sid(source, record, multi=False):
    return f'{source}:{"multi_turn" if multi else "single_turn"}:{record}'


def oid(source, target, candidate):
    return f'{source}:{target}:{candidate}'


def turn(turn_id, question, choices):
    return {'turn_id': turn_id, 'question': question,
            'options': [{'option_id': f'o{i}', 'text': text} for i, text in enumerate(choices)]}


def model_turn(question, turn_id):
    """Explicit allowlist; excludes IDs, provenance, answers and all annotations."""
    t = next(t for t in question['turns'] if t['turn_id'] == turn_id)
    return {'question': t['question'], 'options': copy.deepcopy(t['options'])}


def fields(value, expected, label):
    require(isinstance(value, dict) and set(value) == set(expected.split()), f'{label}: unexpected/missing fields')


def validate(questions, annotations, streams, manifest, check_parents=True):
    qi, ai, si = (indexed(items, key) for items, key in
                  [(questions, 'sample_id'), (annotations, 'sample_id'), (streams, 'stream_id')])
    require(set(qi) == set(ai), 'questions/annotations mismatch')
    require(manifest['schema_version'] == '1.0', 'unsupported schema version')
    require(isinstance(manifest['package_version'], str) and bool(manifest['package_version'].strip()), 'empty package version')
    require(manifest['task_protocols'] == PROTOCOLS, 'incompatible task protocols')
    registry = manifest['source_artifacts']
    def check_ref(r):
        require(r['artifact_id'] in registry and isinstance(r['record_id'], str), 'bad source ref')
        require(set(r) <= {'artifact_id', 'record_id', 'pointer'}, 'unexpected ref fields')
    for s in streams:
        fields(s, 'stream_id source_dataset source_stream_id coordinate_system time_origin segments media_status', 'stream')
        require(s['coordinate_system'] in {'video_relative', 'participant_global'}, 'bad coordinate')
        require(s['media_status'] in {'complete', 'partial', 'unverified'}, 'bad media status')
        indexed(s['segments'], 'segment_id')
        for g in s['segments']:
            fields(g, 'segment_id media_path source_start_sec source_end_sec media_start_sec media_end_sec availability', 'segment')
            fields(g['media_path'], 'root_id relative_path', 'media_path')
            require(g['availability'] in {'available', 'missing', 'unverified'}, 'bad availability')
            require(g['media_path']['root_id'] in manifest['media_roots'], 'missing media root')
            p = Path(g['media_path']['relative_path'])
            require(not p.is_absolute() and '..' not in p.parts, 'unsafe media relative path')
            temporal(g['source_start_sec'], g['source_end_sec'])
            temporal(g['media_start_sec'], g['media_end_sec'])
            require(g['source_end_sec'] > g['source_start_sec'], 'empty media segment')
            require(math.isclose(g['source_end_sec'] - g['source_start_sec'],
                                 g['media_end_sec'] - g['media_start_sec'], abs_tol=1e-6),
                    'inconsistent media mapping')
    for key, q in qi.items():
        a = ai[key]
        fields(q, 'sample_id source_dataset source_qa_id source_ref parent_id qa_format stream_id query_time_sec coordinate_system turns', 'question')
        fields(a, 'sample_id answers context option_annotations dialogue_occurrence_ids review', 'annotation')
        require(q['source_dataset'] in {'egolife', 'qaego4d'}, 'bad dataset')
        check_ref(q['source_ref'])
        require(q['qa_format'] in {'single_turn', 'multi_turn'}, 'bad QA format')
        require(isinstance(q['source_qa_id'], str) and bool(q['source_qa_id']), 'missing source QA')
        require(q['stream_id'] in si, f'missing stream: {key}')
        s = si[q['stream_id']]
        require(q['coordinate_system'] == s['coordinate_system'] and
                q['source_dataset'] == s['source_dataset'], 'stream coordinate/source mismatch')
        temporal(q['query_time_sec'])
        # QaEgo4D declares one full-video segment even when its file is missing.
        # EgoLife's visualization inventory does not define a stream upper bound.
        if q['source_dataset'] == 'qaego4d':
            require(len(s['segments']) == 1 and s['segments'][0]['source_start_sec'] == 0,
                    'QaEgo4D requires a declared full-video segment')
            require(q['query_time_sec'] <= s['segments'][0]['source_end_sec'],
                    f'query exceeds declared video duration: {key}')
        multi = q['qa_format'] == 'multi_turn'
        require([t['turn_id'] for t in q['turns']] == (['r1', 'r2'] if multi else ['r1']), 'bad turns')
        expected = set()
        for t in q['turns']:
            fields(t, 'turn_id question options', 'turn')
            for o in t['options']:
                fields(o, 'option_id text', 'option')
            n = 2 if multi and t['turn_id'] == 'r1' else 4
            require(isinstance(t['question'], str) and bool(t['question'].strip()), 'empty question')
            require([o['option_id'] for o in t['options']] == [f'o{i}' for i in range(n)], 'bad options')
            require(all(isinstance(o['text'], str) and o['text'].strip() for o in t['options']), 'bad option text')
            expected.update((t['turn_id'], o['option_id']) for o in t['options'])
        require(len(a['answers']) == len(q['turns']), 'missing answers')
        require({x['turn_id'] for x in a['answers']} == {t['turn_id'] for t in q['turns']}, 'answer turns')
        require(all((x['turn_id'], x['correct_option_id']) in expected for x in a['answers']), 'invalid answer')
        for x in a['answers']:
            fields(x, 'turn_id correct_option_id', 'answer')
        c = a['context']
        fields(c, 'subset condition_review condition_basis target_evidence related_occurrences occurrence_completeness control_matching', 'context')
        require(c['subset'] in {'occurrence', 'clean'}, 'bad subset')
        require(c['condition_review'] in {'pending', 'confirmed', 'rejected'}, 'bad condition review')
        require(c['occurrence_completeness'] in {'partial', 'verified_complete', 'unknown'}, 'bad completeness')
        require(bool(c['target_evidence']), 'missing target evidence')
        target_end = max(bounds(e)[1] for e in c['target_evidence'])
        require(target_end <= q['query_time_sec'], f'target after query: {key}')
        oi = indexed(c['related_occurrences'], 'occurrence_id')
        for o in oi.values():
            fields(o, 'occurrence_id source_ref window supporting_evidence answer contrastive relationship_type evidence_status', 'occurrence')
            require(o['answer'] is None or isinstance(o['answer'], str), 'bad occurrence answer')
            require(o['relationship_type'] is None or isinstance(o['relationship_type'], str), 'bad relationship')
            check_ref(o['source_ref'])
            require(isinstance(o['contrastive'], bool), 'bad contrastive flag')
            require(o['evidence_status'] in {'machine_provisional', 'human_verified'}, 'bad evidence status')
            lo, hi = bounds(o['window'])
            require(lo >= target_end and hi <= q['query_time_sec'], f'occurrence outside history: {key}')
            for e in o['supporting_evidence']:
                require(bounds(e)[1] <= q['query_time_sec'], f'support after query: {key}')
        actual = [(x['turn_id'], x['option_id']) for x in a['option_annotations']]
        require(len(actual) == len(set(actual)) and set(actual) == expected, 'option annotation mismatch')
        for o in a['option_annotations']:
            fields(o, 'turn_id option_id role occurrence_ids attribution_status', 'option annotation')
            require(o['role'] in {'target_answer', 'related_occurrence', 'source_distractor',
                                 'corpus_negative', 'generated_negative', 'binary_response'}, 'bad role')
            require(o['attribution_status'] in {'unique', 'ambiguous', 'unresolved', 'not_applicable'}, 'bad attribution')
            require(set(o['occurrence_ids']) <= set(oi), f'unknown option occurrence: {key}')
            require((o['role'] == 'related_occurrence') == bool(o['occurrence_ids']), 'role/occurrence mismatch')
        answer_by_turn = {x['turn_id']: x['correct_option_id'] for x in a['answers']}
        for t in q['turns']:
            options = [o for o in a['option_annotations'] if o['turn_id'] == t['turn_id']]
            if multi and t['turn_id'] == 'r1':
                require(all(o['role'] == 'binary_response' for o in options), 'R1 must use binary_response')
                require(answer_by_turn['r1'] == 'o0', 'factual R1 must answer Yes')
            else:
                require(all(o['role'] != 'binary_response' for o in options), 'binary_response outside R1')
                targets = [o['option_id'] for o in options if o['role'] == 'target_answer']
                require(targets == [answer_by_turn[t['turn_id']]], 'answer must match unique target_answer')
        require(set(a['dialogue_occurrence_ids']) <= set(oi), 'unknown dialogue occurrence')
        fields(a['review'], 'source_status qa_status temporal_status quality_flags', 'review')
        require(a['review']['source_status'] is None or isinstance(a['review']['source_status'], str), 'bad source status')
        require(all(isinstance(x, str) for x in a['review']['quality_flags']), 'bad quality flags')
        require(a['review']['qa_status'] in {'pending', 'accepted', 'rejected'} and
                a['review']['temporal_status'] in {'pending', 'accepted', 'rejected'}, 'bad review')
        m = c['control_matching']
        if m:
            fields(m, 'reference_sample_id reference_source_ref axes gap_mode', 'control matching')
            check_ref(m['reference_source_ref'])
            if m['reference_sample_id'] is not None and check_parents:
                require(m['reference_sample_id'] in qi, 'dangling control reference')
                require(ai[m['reference_sample_id']]['context']['subset'] == 'occurrence' and qi[m['reference_sample_id']]['qa_format'] == 'single_turn', 'invalid control reference task')
        if multi:
            require(bool(q['parent_id']), 'missing parent')
            require([o['text'] for o in q['turns'][0]['options']] == ['Yes', 'No'], 'bad binary options')
            if check_parents:
                require(q['parent_id'] in qi, 'missing parent')
                p = qi[q['parent_id']]
                require(p['qa_format'] == 'single_turn', 'parent must be single turn')
                parent_a = ai[q['parent_id']]
                require(c == parent_a['context'], 'parent context drift')
                require(answer_by_turn['r2'] == parent_a['answers'][0]['correct_option_id'],
                        'parent answer drift')
                r2_options = [{**o, 'turn_id': 'r1'} for o in a['option_annotations'] if o['turn_id'] == 'r2']
                require(sorted(r2_options, key=lambda o: o['option_id']) ==
                        sorted(parent_a['option_annotations'], key=lambda o: o['option_id']),
                        'parent option attribution drift')
                for field in ('stream_id', 'query_time_sec', 'coordinate_system', 'source_qa_id'):
                    require(q[field] == p[field], f'parent {field} drift')
        else:
            require(q['parent_id'] is None and not a['dialogue_occurrence_ids'], 'bad single-turn linkage')
    return {'tasks_validated': len(qi), 'streams_validated': len(si), 'parent_links_checked': check_parents}


def statistics(questions, annotations, streams):
    ai = indexed(annotations, 'sample_id')
    return {
        'task_count': len(questions),
        'single_turn_count': sum(q['qa_format'] == 'single_turn' for q in questions),
        'multi_turn_count': sum(q['qa_format'] == 'multi_turn' for q in questions),
        'by_source_format_subset': dict(sorted(Counter(
            f"{q['source_dataset']}/{q['qa_format']}/{ai[q['sample_id']]['context']['subset']}"
            for q in questions).items())),
        'media_status': dict(Counter(s['media_status'] for s in streams)),
        'segment_availability': dict(Counter(g['availability'] for s in streams for g in s['segments'])),
        'single_turn_condition_basis': dict(Counter(ai[q['sample_id']]['context']['condition_basis']
            for q in questions if q['qa_format'] == 'single_turn')),
        'quality_flags': dict(Counter(flag for a in annotations for flag in a['review']['quality_flags'])),
    }


def publish(output, questions, annotations, streams, manifest, sources=None, overwrite=False,
            *, readme_text=None, extra_files=None):
    output = Path(output)
    require(overwrite or not output.exists(), f'refusing to overwrite package: {output}')
    if output.exists():
        require(output.is_dir() and not output.is_symlink(), 'output must be a real package directory')
        load_package(output)
    questions = sorted(questions, key=lambda x: x['sample_id'])
    annotations = sorted(annotations, key=lambda x: x['sample_id'])
    streams = sorted(streams, key=lambda x: x['stream_id'])
    manifest = copy.deepcopy(manifest)
    manifest['validation_summary'] = validate(questions, annotations, streams, manifest)
    if sources:
        manifest['validation_summary']['source_references_audited'] = sources.audit(questions, annotations)
    manifest['counts'] = statistics(questions, annotations, streams)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'.{output.name}.staging-', dir=output.parent))
    try:
        manifest['output_files'] = {}
        for name, data in [('questions', questions), ('annotations', annotations), ('streams', streams)]:
            path = stage / f'{name}.jsonl'
            path.write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n' for r in data), encoding='utf-8')
            manifest['output_files'][path.name] = {'sha256': digest(path), 'record_count': len(data)}
        readme = stage / 'README.md'
        readme.write_text(readme_text if readme_text is not None else '# Evaluation package — Schema 1.0\n\n'
            'Join questions and annotations by sample_id; use streams and manifest for media mapping. '
            'Each multi-turn task carries its own full context. parent_id is provenance only.\n\n'
            'Labels remain provisional. Clean is a pending assignment, not verified absence of related events. '
            'Check counts, review flags and media status before evaluation. Viewing start, memory reset, '
            'clock exposure and grounding scoring remain pending. No media is copied. '
            'Available means an existing file, not a fresh decode/coverage verification.\n\n'
            'Only current-turn question and options should enter the model prompt; use '
            'evaluation.data.package.model_turn. Source artifacts are needed only for audit. '
            'Verify the package with python3 -m evaluation.data.validate_package PATH.\n', encoding='utf-8')
        stats = stage / 'statistics.json'
        stats.write_text(json.dumps(manifest['counts'], indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        for path in (readme, stats):
            manifest['output_files'][path.name] = {'sha256': digest(path)}
        for name, content in (extra_files or {}).items():
            require(Path(name).name == name and not (stage / name).exists()
                    and name != 'manifest.json', f'invalid extra package filename: {name}')
            extra = stage / name
            extra.write_text(content, encoding='utf-8')
            manifest['output_files'][name] = {'sha256': digest(extra)}
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
        if output.exists():
            require(overwrite, f'output appeared while exporting: {output}')
            backup = Path(tempfile.mkdtemp(prefix=f'.{output.name}.backup-', dir=output.parent))
            backup.rmdir()
            os.rename(output, backup)
            try:
                os.rename(stage, output)
            except BaseException:
                os.rename(backup, output)
                raise
            shutil.rmtree(backup)
        else:
            os.rename(stage, output)
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage)
        raise
    print(json.dumps({'output': str(output), 'counts': manifest['counts']}, ensure_ascii=False))
    return manifest


def public_counts(questions, annotations, streams):
    qi, ai, si = (indexed(records, key) for records, key in (
        (questions, 'sample_id'), (annotations, 'sample_id'), (streams, 'stream_id')))
    require(set(qi) == set(ai), 'questions/annotations mismatch')
    counts = {'base_single_turn': 0, 'echo_single_turn': 0, 'echo_multi_turn': 0}
    for q in questions:
        group = f"{q.get('subset')}_{q.get('qa_format')}"
        require(group in counts,
                'Invalid public question subset or format. Internal packages require manifest.json.')
        require(q['stream_id'] in si, f"missing stream: {q['sample_id']}")
        subset = q['subset']
        expected = PUBLIC_TO_INTERNAL_SUBSET[subset]
        require(ai[q['sample_id']]['context']['subset'] in (subset, expected),
                f"question/annotation subset mismatch: {q['sample_id']}")
        counts[group] += 1
    return {'tasks': len(qi), 'streams': len(si), **counts}


def package_record_paths(path, package_format):
    """Return the data files the evaluator reads, in package order."""
    path = Path(path)
    jsonl_paths = tuple(path / name for name in JSONL_RECORD_FILES)
    if package_format == PUBLIC_PACKAGE_FORMAT:
        json_paths = tuple(file.with_suffix('.json') for file in jsonl_paths)
        if any(file.exists() for file in json_paths):
            return json_paths
    return jsonl_paths


def load_package(path):
    path = Path(path)
    manifest_path = path / 'manifest.json'
    try:
        manifest_text = manifest_path.read_text(encoding='utf-8')
    except FileNotFoundError:
        manifest = {'package_format': PUBLIC_PACKAGE_FORMAT,
                    'package_version': 'egoprobe_release_v1',
                    'schema_version': '1.0',
                    'task_protocols': copy.deepcopy(PROTOCOLS)}
    else:
        manifest = json.loads(manifest_text)
        require(isinstance(manifest, dict), 'manifest.json must be an object')

    package_format = manifest.get('package_format')
    record_paths = package_record_paths(path, package_format)
    if package_format == PUBLIC_PACKAGE_FORMAT:
        if record_paths[0].suffix == '.json':
            data = []
            for file in record_paths:
                records = json.loads(file.read_text(encoding='utf-8'))
                require(isinstance(records, list), f'{file}: expected a JSON array')
                data.append(records)
        else:
            data = [list(rows(file)) for file in record_paths]
        questions, annotations, streams = data
        manifest['counts'] = public_counts(*data)
        # Task selection and scoring use internal subset names.
        for annotation in annotations:
            context = annotation['context']
            subset = context['subset']
            context['subset'] = PUBLIC_TO_INTERNAL_SUBSET.get(subset, subset)
        return questions, annotations, streams, manifest

    require(set(JSONL_RECORD_FILES) <= set(manifest['output_files']), 'missing package file records')
    for name in manifest['output_files']:
        require(Path(name).name == name, 'unsafe package filename')
        require((path/name).is_file(), f'missing package file: {name}')
    data = [list(rows(file)) for file in record_paths]
    for file, values in zip(record_paths, data):
        require(len(values) == manifest['output_files'][file.name]['record_count'], 'record count mismatch')
    validate(*data, manifest)
    require(statistics(*data) == manifest['counts'], 'statistics mismatch')
    return (*data, manifest)


def manifest_for(sources, media_roots, policy, package_version='v1'):
    require(isinstance(package_version, str) and bool(package_version.strip()), 'empty package version')
    return {'schema_version': '1.0', 'package_version': package_version,
            'source_artifacts': sources.artifacts, 'media_roots': media_roots,
            'inclusion_policy': policy, 'task_protocols': copy.deepcopy(PROTOCOLS)}
