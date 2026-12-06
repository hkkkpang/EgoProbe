"""All fake-provider tests: no credentials, network, GPU, or billing."""
import base64
import copy
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from evaluation.core.remote_eval import runner, providers, media
from evaluation.core.remote_eval.config import DEFAULTS, validate, load
from evaluation.core.remote_eval.state import Store
from evaluation.data.package import load_package
from evaluation.tests.test_multi_turn import multi_package
from evaluation.score_results import score_run


def response(text='A', provider='openai', finish=None):
    if provider == 'openai':
        return {'choices': [{'message': {'role': 'assistant', 'content': text},
                              'finish_reason': finish or 'stop'}], 'usage': {'prompt_tokens': 100}}
    return {'candidates': [{'content': {'role': 'model', 'parts': [
        {'text': text, 'thoughtSignature': 'opaque-test-signature'}]}, 'finishReason': finish or 'STOP'}],
        'usageMetadata': {'promptTokenCount': 100}}


class FakeProvider:
    def __init__(self, provider='openai', answers=None):
        self.provider = provider
        self.answers = iter(answers or ['A']*100)
        self.bodies = []

    def sync(self, body):
        self.bodies.append(copy.deepcopy(body))
        value = next(self.answers)
        if isinstance(value, Exception):
            raise value
        return response(value, self.provider)


class APITests(unittest.TestCase):
    def test_request_hash_and_encoding_read_each_image_once(self):
        rid = next(iter(self.s.data['requests']))
        expected = len(self.s.data['tasks'][self.s.data['requests'][rid]['sample_id']]['audit']['images'])
        original = Path.read_bytes
        reads = []
        def read(path):
            if path.suffix == '.jpg':
                reads.append(str(path))
            return original(path)
        with patch.object(Path, 'read_bytes', read):
            runner.body_for(self.s, self.c, rid)
        self.assertEqual(len(reads), expected)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        multi_package(self.root)
        (self.root/'videos').mkdir(exist_ok=True)
        (self.root/'videos/video1.mp4').write_bytes(b'fixture-not-decoded')
        self.c = copy.deepcopy(DEFAULTS)
        self.c.update(package_path=str(self.root/'multi'), output_dir=str(self.root/'run'))
        self.c['model']['parameters'] = {'max_completion_tokens': 8192}
        self.c['media']['num_frames'] = 2
        self.quiet = redirect_stdout(io.StringIO())
        self.quiet.__enter__()
        self.addCleanup(self.quiet.__exit__, None, None, None)
        # No real video decoding. Everything after sample(), including JPEGs,
        # manifest hashes, request bodies, state and scoring, is real.
        sampler = patch.object(media, 'sample', return_value=([Image.new('RGB', (800, 400))]*2,
            {'sampled_frames': 2, 'samples': [{'source_sec': .2}, {'source_sec': 1.2}]}))
        sampler.start(); self.addCleanup(sampler.stop)
        self.s = Store(self.c['output_dir']); self.addCleanup(self.s.close)
        runner.prepare(self.s, self.c)

    def test_external_image_cache_payload_and_resume(self):
        c = copy.deepcopy(self.c)
        c['output_dir'] = str(self.root/'external_run')
        c['media_cache_root'] = str(self.root/'image_cache')
        with Store(c['output_dir']) as s:
            runner.prepare(s, c)
            self.assertFalse(list(s.root.rglob('*.jpg')))
            self.assertTrue(list(Path(c['media_cache_root']).rglob('*.jpg')))
            old_req = next(iter(self.s.data['requests']))
            new_req = next(iter(s.data['requests']))
            self.assertEqual(runner.body_for(self.s, self.c, old_req), runner.body_for(s, c, new_req))
            with patch.object(media, 'sample', side_effect=AssertionError('Must reuse images')):
                runner.prepare(s, c)
            audit = next(iter(s.data['tasks'].values()))['audit']
            self.assertTrue((s.root/'media'/audit['media_key']/'audit.json').exists())
            Path(audit['images'][0]['path']).unlink()
            with self.assertRaises(FileNotFoundError):
                runner.body_for(s, c, new_req)

    def test_sync_mixed_scoring_and_no_replay(self):
        p = FakeProvider(answers=['A', 'B', 'C'])
        r = runner.run_sync(self.s, self.c, p)
        self.assertTrue(r['complete'])
        self.assertEqual(len(p.bodies), 3)
        scores = score_run(self.s.root, write=False)
        self.assertTrue(scores['complete'])
        runner.run_sync(self.s, self.c, p)
        self.assertEqual(len(p.bodies), 3)
        for body in p.bodies:
            history = body['messages']
            self.assertIn(len(history), (1, 3))
            if len(history) == 3:
                self.assertEqual(history[1]['content'], 'A')
                self.assertIn('Did I pick up a cup?', history[0]['content'][0]['text'])
                self.assertNotIn('image_url', json.dumps(history[2]))
        self.assertNotIn('correct_option_id', json.dumps(p.bodies))
        self.assertNotIn('query_time', json.dumps(p.bodies))

    def test_run_manifest_records_legacy_package_files(self):
        package = Path(self.c['package_path'])
        files = [package / name for name in ('questions.jsonl', 'annotations.jsonl', 'streams.jsonl')]
        manifest = json.loads((self.s.root / 'run_manifest.json').read_text())
        self.assertEqual(manifest['identity']['package_files'],
                         {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files})

    def test_run_manifest_records_json_files_for_both_providers(self):
        questions, annotations, streams, _ = load_package(self.c['package_path'])
        for question in questions:
            question['subset'] = 'echo'
        for annotation in annotations:
            annotation['context']['subset'] = 'echo'
        streams[0]['duration_sec'] = 3
        package = self.root / 'public_package'
        package.mkdir()
        files = {}
        for name, records in zip(('questions', 'annotations', 'streams'), (questions, annotations, streams)):
            file = package / f'{name}.json'
            file.write_text(json.dumps(records), encoding='utf-8')
            (package / f'{name}.jsonl').write_text('unused old export\n', encoding='utf-8')
            files[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()

        for provider, parameters in (('openai', {'max_completion_tokens': 8192}),
                                     ('gemini', {'maxOutputTokens': 8192})):
            with self.subTest(provider=provider):
                c = copy.deepcopy(self.c)
                c.update(package_path=str(package), output_dir=str(self.root / provider),
                         media_roots={'qaego4d_video': str(self.root / 'videos')})
                c['model'].update(provider=provider, parameters=parameters)
                with Store(c['output_dir']) as store:
                    runner.prepare(store, c)
                    manifest = json.loads((store.root / 'run_manifest.json').read_text())
                    self.assertEqual(manifest['identity']['package_files'], files)

    def test_no_stops_and_parse_error_never_retries(self):
        p = FakeProvider(answers=['B', 'ambiguous'])
        r = runner.run_sync(self.s, self.c, p)
        self.assertTrue(r['complete'])
        self.assertEqual(len(p.bodies), 2)
        rows = [json.loads(x) for x in (self.s.root/'predictions.jsonl').read_text().splitlines()]
        multi = next(x for x in rows if x['qa_format'] == 'multi_turn')
        self.assertEqual(multi['end_reason'], 'r1_no')
        for rid in self.s.data['requests']:
            with self.assertRaises(ValueError):
                runner.retry(self.s, rid)

    def test_malformed_r1_does_not_create_r2(self):
        p = FakeProvider(answers=['A or B', 'A'])
        runner.run_sync(self.s, self.c, p)
        self.assertEqual(len(self.s.data['requests']), 2)

    def test_sync_uncertain_requires_explicit_ack(self):
        with self.assertRaises(RuntimeError):
            runner.run_sync(self.s, self.c, FakeProvider(answers=[TimeoutError()]))
        rid = next(k for k, r in self.s.data['requests'].items() if r['status'] == 'dispatching')
        with self.assertRaises(ValueError): runner.retry(self.s, rid)
        runner.retry(self.s, rid, allow_uncertain=True)
        self.assertEqual(self.s.data['requests'][rid]['attempt'], 2)

    def test_changed_input_blocks_resume(self):
        runner.check(self.s, self.c)
        self.c['model']['id'] = 'another-model'
        with self.assertRaises(ValueError): runner.check(self.s, self.c)

    def test_replaced_cache_image_is_used_in_payload(self):
        task = next(iter(self.s.data['tasks'].values()))
        path = self.s.root/task['audit']['images'][0]['path']
        Image.new('RGB', (800, 400), color='red').save(path)
        provider = FakeProvider()
        result = runner.run_sync(self.s, self.c, provider)
        self.assertTrue(result['complete'])
        self.assertIn(base64.b64encode(path.read_bytes()).decode(), json.dumps(provider.bodies))

    def test_lock(self):
        with self.assertRaises(RuntimeError): Store(self.s.root)

    def test_reload_state_resumes_without_replay(self):
        self.c['execution']['max_requests'] = 1
        p = FakeProvider(); runner.run_sync(self.s, self.c, p)
        loaded = json.loads(self.s.path.read_text())
        self.assertEqual(self.s.data, loaded)
        self.s.data = loaded
        self.c['execution']['max_requests'] = 100
        runner.run_sync(self.s, self.c, p)
        self.assertEqual(len(p.bodies), 3)

    def test_resize_preserves_aspect_ratio_and_cache(self):
        audits = [t['audit'] for t in self.s.data['tasks'].values()]
        self.assertEqual(audits[0]['media_key'], audits[1]['media_key'])
        self.assertEqual(audits[0]['images'][0]['size'], [448, 224])
        runner.prepare(self.s, self.c)

    def test_gemini_signature_and_native_history(self):
        c = copy.deepcopy(self.c)
        c['model'].update(provider='gemini', id='gemini-3.5-flash-lite', parameters={'maxOutputTokens': 8192})
        t = next(t for t in self.s.data['tasks'].values() if t['turns'])
        raw = response(provider='gemini')
        r = providers.normalize('gemini', raw, t['turns'][0]['options'])
        body = providers.build_body(c, self.s.root, t, t['audit'], 1, r)
        self.assertEqual(body['contents'][1], raw['candidates'][0]['content'])
        self.assertEqual(body['contents'][1]['parts'][0]['thoughtSignature'], 'opaque-test-signature')
        self.assertEqual(body['generationConfig']['mediaResolution'], 'MEDIA_RESOLUTION_HIGH')

    def test_gemini_sync_scores_and_preserves_signature(self):
        c = copy.deepcopy(self.c)
        c['output_dir'] = str(self.root/'gemini')
        c['model'].update(provider='gemini', id='gemini-3.5-flash-lite', parameters={'maxOutputTokens': 8192})
        c['execution']['max_requests'] = None
        with Store(c['output_dir']) as s:
            runner.prepare(s, c)
            p = FakeProvider('gemini')
            self.assertTrue(runner.run_sync(s, c, p)['complete'])
            self.assertEqual(len(p.bodies), 3)
            self.assertTrue(score_run(s.root, write=False)['complete'])
            follow_up = next(body for body in p.bodies if len(body['contents']) == 3)
            self.assertEqual(follow_up['contents'][1]['parts'][0]['thoughtSignature'], 'opaque-test-signature')

    def test_oversize_request_never_sent(self):
        self.c['execution']['max_request_bytes'] = 1
        p = FakeProvider()
        with self.assertRaises(ValueError): runner.run_sync(self.s, self.c, p)
        self.assertFalse(p.bodies)

    def test_model_receives_only_current_question_no_annotation(self):
        multi = next(t for t in self.s.data['tasks'].values() if t['turns'])
        body = runner.body_for(self.s, self.c, runner.request_id(self.s, multi['sample_id'], 0))
        text = json.dumps(body)
        self.assertNotIn(multi['turns'][1]['question'], text)
        self.assertNotIn(multi['stream_id'], text)
        self.assertNotIn('target_answer', text)
        self.assertNotIn('yes_option_id', text)

    def test_api_prompt_exact_text_and_provider_equivalence(self):
        from evaluation.core.remote_eval.prompts import VIDEO_CONTEXT, question_text, first_turn_text, VERSION
        options = [{'option_id': 'o0', 'text': 'Yes'}, {'option_id': 'o1', 'text': 'No'}]
        expected = ('Did I pick up a knife?\n\nA. Yes\nB. No\n\n'
                    'Select the best answer.\nRespond with only the option letter, without explanation.')
        self.assertEqual(question_text('Did I pick up a knife?', options), expected)
        self.assertEqual(first_turn_text('Did I pick up a knife?', options), VIDEO_CONTEXT+'\n\n'+expected)
        manifest = json.loads((self.s.root/'run_manifest.json').read_text())
        self.assertEqual(manifest['identity']['prompt_version'], VERSION)
        t = next(t for t in self.s.data['tasks'].values() if t['turns'])
        bodies = []
        for provider in ('openai', 'gemini'):
            c = copy.deepcopy(self.c)
            c['model']['provider'] = provider
            r = providers.normalize(provider, response(provider=provider), t['turns'][0]['options'])
            bodies.append(providers.build_body(c, self.s.root, t, t['audit'], 1, r))
        oa, ge = bodies
        self.assertEqual(oa['messages'][0]['content'][0]['text'], ge['contents'][0]['parts'][0]['text'])
        self.assertEqual(oa['messages'][2]['content'], ge['contents'][2]['parts'][0]['text'])
        self.assertNotIn(VIDEO_CONTEXT, oa['messages'][2]['content'])
        self.assertEqual(oa['messages'][2]['content'], question_text(t['turns'][1]['question'], t['turns'][1]['options']))

    def test_sync_provider_wrappers_offline(self):
        from unittest.mock import MagicMock
        # Exercise wrappers without importing OpenAI or touching either API.
        p = providers.OpenAIProvider.__new__(providers.OpenAIProvider)
        p.client = MagicMock()
        p.client.chat.completions.create.return_value.model_dump.return_value = response()
        body = runner.body_for(self.s, self.c, next(iter(self.s.data['requests'])))
        self.assertEqual(p.sync(body), response())
        p.client.chat.completions.create.assert_called_once_with(**body)
        c = copy.deepcopy(self.c)
        c['model'].update(provider='gemini', id='gemini-test', parameters={'maxOutputTokens': 8192})
        with patch.dict(providers.os.environ, {'GEMINI_API_KEY': 'test-fixture'}):
            g = providers.connect(c)
        payload = runner.body_for(self.s, c, next(iter(self.s.data['requests'])))
        expected = response(provider='gemini')
        with patch.object(providers, 'urlopen') as urlopen:
            urlopen.return_value.__enter__.return_value = io.BytesIO(json.dumps(expected).encode())
            self.assertEqual(g.sync(payload), expected)
        request = urlopen.call_args.args[0]
        self.assertEqual(request.get_method(), 'POST')
        self.assertTrue(request.full_url.endswith('/gemini-test:generateContent'))
        self.assertEqual(json.loads(request.data), payload)
        self.assertEqual(urlopen.call_args.kwargs['timeout'], c['execution']['timeout_sec'])

    def test_truncation_refusal_no_candidates_not_answer(self):
        opts = next(iter(self.s.data['tasks'].values()))['options']
        for name, raw in [('openai', response(finish='length')), ('gemini', response(provider='gemini', finish='MAX_TOKENS')),
                          ('openai', {}), ('gemini', {})]:
            self.assertEqual(providers.normalize(name, raw, opts)['status'], 'parse_error')

    def test_config_examples_validate(self):
        config_dir = Path(__file__).resolve().parents[1] / 'configs'
        for adapter, provider in (('gpt', 'openai'), ('gemini', 'gemini')):
            path = config_dir/f'{adapter}.json'
            with self.subTest(config=path):
                config = load(path)
                self.assertEqual(config['selection']['source'], 'all')
                self.assertEqual(set(config['media_roots']), {'qaego4d_video', 'egolife_video'})
                self.assertEqual(config['model']['provider'], provider)
                self.assertEqual(config['execution']['mode'], 'sync')
                self.assertIsNone(config['selection']['limit'])
                self.assertIsNone(config['execution']['max_requests'])
        c = copy.deepcopy(self.c); c['model']['parameters']['tools'] = []
        with self.assertRaises(ValueError): validate(c)

    def test_local_harness_inventory_excludes_gpt_and_gemini_sources(self):
        from evaluation.core.runner import harness_inventory
        remote = ('evaluation/core/remote_eval/', 'evaluation/adapters/gpt/', 'evaluation/adapters/gemini/')
        self.assertFalse(any(path.startswith(remote) for path in harness_inventory()))

    def test_estimate_r2_rate_not_execution_gate(self):
        self.c['estimate']['r2_rate'] = 0
        self.assertEqual(runner.estimate(self.s, self.c)['expected_requests'], 2)
        p = FakeProvider(); runner.run_sync(self.s, self.c, p)
        self.assertEqual(len(p.bodies), 3)


if __name__ == '__main__':
    unittest.main()
