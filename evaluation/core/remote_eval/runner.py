"""Result-level API execution; no interaction with GPU runners/checkpoints."""
import copy
import json
import os
import time
from collections import Counter
from pathlib import Path

from evaluation.data.package import digest, package_record_paths
from evaluation.data.tasks import prepare_tasks
from evaluation.data.egolife_index import SegmentedVideo, required_paths
from . import media
from .providers import build_body, normalize, error_metadata
from .state import atomic, signature
from .prompts import VERSION as PROMPT_VERSION


def code_inventory():
    base = Path(__file__).parent
    paths = list(base.glob('*.py'))
    evaluation = base.parents[1]
    paths += [evaluation/'data'/n for n in ('tasks.py', 'prefix_sampler.py', 'egolife_index.py')]
    paths += [evaluation/'adapters/offline_prompts.py', evaluation/'data/package.py']
    return {str(p.relative_to(evaluation.parent)): digest(p) for p in paths}


def record_runtime(store, config):
    """Freeze installed client versions on first network use, not preparation."""
    import importlib.metadata
    import platform
    runtime = {'python': platform.python_version()}
    if config['model']['provider'] == 'openai':
        runtime['openai'] = importlib.metadata.version('openai')
    manifest_path = store.root/'run_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    old = manifest['runtime'].get('api_environment')
    if old is not None and old != runtime:
        raise ValueError('API runtime changed; restore the original environment or use a new run')
    manifest['runtime']['api_environment'] = runtime
    atomic(manifest_path, manifest)


def identity(config, tasks, package_format):
    c = copy.deepcopy(config)
    c.pop('output_dir')
    record_paths = package_record_paths(c['package_path'], package_format)
    index_hash = next((task.video_path.index_sha256 for task in tasks
                       if isinstance(task.video_path, SegmentedVideo)), None)
    return {'config': c, 'selected_ids': [t.sample_id for t in tasks],
            'package_files': {p.name: digest(p) for p in record_paths},
            'api_code': code_inventory(), 'harness_files': code_inventory(),
            'model_files': {'api_input_contract': signature({'media': c['media'], 'model': c['model'],
                            'execution_mode': c['execution']['mode']})},
            'upstream_files': {}, 'test_only': False,
            'media_inventory': {str(p): {'size': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns}
                                for p in sorted(required_paths(tasks))},
            'media_index_sha256': index_hash,
            'prompt_version': PROMPT_VERSION}


def prepare(store, config):
    tasks, selection, manifest = prepare_tasks(config)
    if not tasks:
        raise ValueError('No eligible tasks selected')
    ident = identity(config, tasks, manifest.get('package_format'))
    if store.data is not None:
        saved = check(store, config, require_complete=False)
        if saved['selected_ids'] != ident['selected_ids'] or saved['media_inventory'] != ident['media_inventory']:
            raise ValueError('API resume identity mismatch: selected tasks or media inventory changed')
    else:
        run_id = signature(ident)
        if any(p.name != '.api.lock' for p in store.root.iterdir()):
            raise ValueError('Nonempty output without API state; choose a fresh output')
        atomic(store.root/'run_manifest.json', {'run_id': run_id, 'identity': ident, 'selection': selection,
               'result_stage': 'development_provisional', 'runtime': {'executor': 'api'}})
        store.data = {'run_id': run_id, 'tasks': {}, 'requests': {}}
        store.save()
    for task in tasks:
        if task.sample_id in store.data['tasks']:
            media.check_files(store.root, store.data['tasks'][task.sample_id]['audit'])
            continue
        print(f'Preparing images: {task.sample_id}', flush=True)
        audit = media.prepare(store.root, task, config['media'], cache_root=config['media_cache_root'])
        frozen = {k: copy.deepcopy(getattr(task, k)) for k in (
            'sample_id', 'stream_id', 'query_time_sec', 'question', 'options', 'turns', 'yes_option_id')}
        frozen['turns'] = list(frozen['turns'])
        frozen['audit'] = audit
        store.data['tasks'][task.sample_id] = frozen
        add_request(store, frozen, 0)
        store.save()
    return report(store)


def check(store, config, *, require_complete=True):
    if store.data is None:
        raise ValueError('Run prepare first')
    manifest = json.loads((store.root/'run_manifest.json').read_text())
    if manifest['run_id'] != store.data['run_id']:
        raise ValueError('Manifest and request state belong to different runs')
    identity = manifest['identity']
    expected = copy.deepcopy(config)
    expected.pop('output_dir')
    if expected != identity['config']:
        raise ValueError('API config changed; use a new output directory')
    if require_complete and set(store.data['tasks']) != set(identity['selected_ids']):
        raise ValueError('Preparation incomplete; rerun prepare before running')
    return identity


def request_id(store, sample_id, index):
    return signature([store.data['run_id'], sample_id, index])[:40]


def add_request(store, task, index):
    rid = request_id(store, task['sample_id'], index)
    store.data['requests'].setdefault(rid, {'sample_id': task['sample_id'], 'turn': index,
                                          'status': 'pending', 'attempt': 1, 'history': []})
    return rid


def advance(store):
    for t in store.data['tasks'].values():
        one = store.data['requests'][request_id(store, t['sample_id'], 0)]
        if t['turns'] and one['status'] == 'done':
            r = one['result']
            if r['status'] == 'success' and r['predicted_option_id'] == t['yes_option_id']:
                add_request(store, t, 1)
    store.save()


def body_for(store, config, rid):
    req = store.data['requests'][rid]
    t = store.data['tasks'][req['sample_id']]
    previous = store.data['requests'][request_id(store, t['sample_id'], 0)].get('result') if req['turn'] else None
    body = build_body(config, store.root, t, t['audit'], req['turn'], previous)
    size = len(json.dumps(body, ensure_ascii=False).encode())
    if size > config['execution']['max_request_bytes']:
        raise ValueError('Request exceeds configured byte budget; no silent image reduction')
    req['body_sha256'] = signature(body)
    req['body_bytes'] = size
    return body


def complete(store, config, rid, raw=None, error=None):
    req = store.data['requests'][rid]
    if req['status'] == 'done':
        raise ValueError('Refusing to overwrite a completed request')
    if error is not None or not isinstance(raw, dict):
        req.update(status='error', result={'status': 'inference_error', 'error': error or 'Missing API response',
                   'raw_output': None, 'predicted_option_id': None})
        return
    t = store.data['tasks'][req['sample_id']]
    opts = t['turns'][req['turn']]['options'] if t['turns'] else t['options']
    req.update(status='done', result=normalize(config['model']['provider'], raw, opts))


def run_sync(store, config, provider):
    limit = config['execution']['max_requests']
    count = 0
    while limit is None or count < limit:
        advance(store)
        pending = [k for k, v in store.data['requests'].items() if v['status'] == 'pending']
        if not pending:
            break
        # In sync mode finish a triggered dialogue immediately, before other QA.
        rid = max(pending, key=lambda k: store.data['requests'][k]['turn'])
        req = store.data['requests'][rid]
        body = body_for(store, config, rid)
        req['status'] = 'dispatching'
        store.save()  # Any crash from here is ambiguous, never an automatic retry.
        start = time.monotonic()
        try:
            raw = provider.sync(body)
        except Exception as exc:
            req['transport_error'] = error_metadata(exc)
            store.save()
            raise RuntimeError(f'Sync outcome unresolved for {rid}: {req["transport_error"]}; inspect provider before explicit retry') from None
        req['answer_sec'] = time.monotonic()-start
        complete(store, config, rid, raw=raw)
        store.save()
        count += 1
        print(f'Finished {req["sample_id"]} R{req["turn"]+1}: {req["result"]["status"]}', flush=True)
    advance(store)
    return export(store, config)


def tokens(config, task):
    e = config['estimate']
    return len(task['audit']['images'])*e['image_tokens']+e['text_tokens']


def retry(store, rid, allow_uncertain=False):
    req = store.data['requests'][rid]
    allowed = req['status'] == 'error' or (allow_uncertain and req['status'] == 'dispatching')
    if not allowed:
        raise ValueError('Retry requires a failed request or an explicit acknowledgment of an uncertain outcome')
    req['history'].append({k: v for k, v in req.items() if k != 'history'})
    req.pop('result', None)
    req.update(status='pending', attempt=req['attempt']+1)
    store.save()


def turn_row(req, index):
    r = req['result']
    return {'turn_id': f'r{index+1}', 'status': r['status'], 'raw_output': r['raw_output'],
            'predicted_option_id': r['predicted_option_id'], 'error': r.get('error'),
            'answer_sec': req.get('answer_sec'), 'answer_metadata': {
                'usage': r.get('usage', {}), 'finish_reason': r.get('finish_reason'),
                'request_body_sha256': req.get('body_sha256'), 'attempt': req['attempt']}}


def export(store, config):
    rows, usages = [], []
    for rid, req in store.data['requests'].items():
        for attempt in [*req['history'], req]:
            if 'result' in attempt:
                usages.append({'request_id': rid, 'attempt': attempt['attempt'],
                               'usage': attempt['result'].get('usage', {})})
    for sid, t in store.data['tasks'].items():
        one = store.data['requests'][request_id(store, sid, 0)]
        if one['status'] not in ('done', 'error'):
            continue
        first = turn_row(one, 0)
        row = {'run_id': store.data['run_id'], 'sample_id': sid, 'stream_id': t['stream_id'],
               'query_time_sec': t['query_time_sec'], 'qa_format': 'multi_turn' if t['turns'] else 'single_turn',
               'observation_semantics': 'api_sampled_prefix', 'observed_frames': len(t['audit']['images']),
               'prefix_audit': f'media/{t["audit"]["media_key"]}/audit.json', 'attempt': 1, **first}
        if t['turns']:
            yes = first['status'] == 'success' and first['predicted_option_id'] == t['yes_option_id']
            if yes:
                two = store.data['requests'].get(request_id(store, sid, 1))
                if two is None or two['status'] not in ('done', 'error'):
                    continue
                second = turn_row(two, 1)
                ending = 'r2_completed' if second['status'] == 'success' else 'r2_'+second['status']
                row['status'] = second['status']
            else:
                ending = 'r1_no' if first['status'] == 'success' else 'r1_'+first['status']
                second = {'turn_id': 'r2', 'status': 'not_asked', 'reason': ending,
                          'raw_output': None, 'predicted_option_id': None}
            row.update(turns=[first, second], end_reason=ending, raw_output=None, predicted_option_id=None)
        rows.append(row)
    path = store.root/'predictions.jsonl'
    temp = path.with_suffix('.jsonl.tmp')
    with temp.open('w') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False)+'\n')
        f.flush(); os.fsync(f.fileno())
    temp.replace(path)
    atomic(store.root/'usage_report.json', {'provider': config['model']['provider'], 'model': config['model']['id'],
           'requests': usages, 'note': 'Raw provider usage; includes known retry attempts, excludes unobserved uncertain charges.'})
    result = report(store)
    result['exported_tasks'] = len(rows)
    atomic(store.root/'completion_report.json', result)
    return result


def report(store):
    counts = Counter(r['status'] for r in store.data['requests'].values())
    manifest = json.loads((store.root/'run_manifest.json').read_text())
    prepared = len(store.data['tasks']) == len(manifest['identity']['selected_ids'])
    complete_flag = prepared and bool(counts) and set(counts) <= {'done'}
    for sid, t in store.data['tasks'].items():
        one = store.data['requests'][request_id(store, sid, 0)]
        r = one.get('result', {})
        if t['turns'] and r.get('status') == 'success' and r.get('predicted_option_id') == t['yes_option_id']:
            two = store.data['requests'].get(request_id(store, sid, 1), {})
            complete_flag &= two.get('status') == 'done'
    return {'run_id': store.data['run_id'], 'prepared_tasks': len(store.data['tasks']),
            'request_states': dict(counts), 'complete': bool(complete_flag)}


def estimate(store, config):
    e = config['estimate']
    total_requests = total_input = 0
    for t in store.data['tasks'].values():
        count = 1+e['r2_rate'] if t['turns'] else 1
        total_requests += count
        total_input += count*tokens(config, t)
    cost = (total_input*e['input_per_million']+total_requests*e['output_tokens']*e['output_per_million'])/1e6
    return {'expected_requests': total_requests, 'estimated_input_tokens': total_input,
            'estimated_usd': cost, 'assumptions': e,
            'note': 'Estimated from configured prices and token assumptions. Cache discounts are excluded.'}
