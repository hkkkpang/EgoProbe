import contextlib
import copy
import importlib.util
import io
import json
import tempfile
import unittest
from unittest.mock import patch
from fractions import Fraction
from dataclasses import replace
from pathlib import Path

from evaluation.data.package import Sources, load_package, manifest_for, publish, ref, temporal, turn
from evaluation.tests.package_fixture import annotation, answer, context, question
from evaluation.adapters.base import StreamingAdapter
from evaluation.adapters.streaming_vlm.settings import DEFAULTS as STREAMING_DEFAULTS
from evaluation.core.config import DEFAULTS, load_config, validate_config
from evaluation.data.tasks import Task, prepare_tasks
from evaluation.data.video_reader import Chunk, chunk_frames, iter_video, sample_frames
from evaluation.core.records import Recorder, read_attempts
from evaluation.core.runner import execute_task, execute_stream, harness_inventory, run
from evaluation.score_results import score_records
from evaluation.adapters.streaming_vlm.prompt import mcq as mcq_prompt, parse_option
from evaluation.score_results import score_run


def make_streaming_config():
    config = copy.deepcopy(DEFAULTS)
    config['model'].update(copy.deepcopy(STREAMING_DEFAULTS))
    config['model']['video_input'].update(fps=1.0, chunk_duration_sec=2.0)
    config['protocol']['clock_exposure'] = 'native_chunk_time'
    return config


def make_package(root):
    q = question('qaego4d', 'test1', 'original1', ref('source', 'test1'),
                 'video1', 2.5, [turn('r1', 'Where was the cup?', ['Shelf', 'Table', 'Sink', 'Floor'])])
    c = context('occurrence', 'single_related_occurrence', [temporal(0.2)], [])
    oa = [{'turn_id': 'r1', 'option_id': f'o{i}',
           'role': 'target_answer' if i == 0 else 'corpus_negative',
           'occurrence_ids': [], 'attribution_status': 'not_applicable'} for i in range(4)]
    a = annotation(q, c, [answer('r1', 0)], oa, 'machine_provisional')
    stream = {'stream_id': q['stream_id'], 'source_dataset': 'qaego4d',
              'source_stream_id': 'video1', 'coordinate_system': 'video_relative',
              'time_origin': 'video_start', 'media_status': 'partial', 'segments': [
                  {'segment_id': 'full', 'media_path': {'root_id': 'video', 'relative_path': 'video1.mp4'},
                   'source_start_sec': 0, 'source_end_sec': 3, 'media_start_sec': 0,
                   'media_end_sec': 3, 'availability': 'missing'}]}
    sources = Sources()
    sources.artifacts = {'source': {'artifact_id': 'source', 'path': '/not-needed/source.jsonl',
                                  'id_field': 'sample_id', 'sha256': '0'*64}}
    manifest = manifest_for(sources, {'video': str(root/'videos')}, {})
    with contextlib.redirect_stdout(io.StringIO()):
        publish(root/'package', [q], [a], [stream], manifest)
    return q, a


class RecordingAdapter(StreamingAdapter):
    def parse_answer(self, raw_output, options):
        return parse_option(raw_output, options)

    def __init__(self, output='A'):
        self.output = output
        self.events = []
        self.state = []

    def load(self, config):
        self.events.append(('load',))

    def reset(self):
        self.state = []
        self.events.append(('reset',))

    def observe(self, frames, timestamps):
        self.state.extend(timestamps)
        self.events.append(('observe', list(timestamps)))

    def answer(self, question, options):
        self.events.append(('answer', list(self.state), question, copy.deepcopy(options)))
        return self.output

    @contextlib.contextmanager
    def answer_context(self):
        saved = copy.deepcopy(self.state)
        try:
            yield
        finally:
            self.state = saved


def fake_media(path, query, fps, size):
    yield from chunk_frames(sample_frames([(i/10, f'frame{i}') for i in range(31)], query, fps), size)


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.q, self.a = make_package(self.root)
        self.config = make_streaming_config()
        self.config['package_path'] = str(self.root/'package')
        self.config['output_dir'] = str(self.root/'run')

    def task(self):
        return prepare_tasks(self.config)[0][0]

    def mixed_package(self):
        questions, annotations, streams, manifest = load_package(self.config['package_path'])
        clean_q, clean_a = copy.deepcopy(questions[0]), copy.deepcopy(annotations[0])
        clean_q['sample_id'] = clean_a['sample_id'] = 'qaego4d:single_turn:clean_test'
        clean_q['query_time_sec'] = .5
        clean_a['context']['subset'] = 'clean'
        clean_a['review']['quality_flags'] = ['clean_requires_manual_review', 'control_reference_outside_export']
        return questions+[clean_q], annotations+[clean_a], streams, manifest

    def test_clean_all_in_bypasses_quality_flags_and_provisional_gate(self):
        package = self.mixed_package()
        q, a = package[0][-1], package[1][-1]
        a['review']['qa_status'] = a['context']['condition_review'] = 'rejected'
        a['review']['quality_flags'] += ['identity_grounding_required', 'duplicate_option_text',
                                         'clean_has_known_contrastive_occurrence']
        q['turns'][0]['options'][1]['text'] = q['turns'][0]['options'][0]['text']
        original = copy.deepcopy(package)
        self.config['selection'].update(subset='clean', allow_provisional=False)
        with patch('evaluation.data.tasks.load_package', return_value=package):
            tasks, report, _ = prepare_tasks(self.config)
        self.assertEqual(len(tasks), 1)
        self.assertEqual(report['excluded'], [])
        self.assertEqual(report['by_subset']['clean']['qa_status_counts'], {'rejected': 1})
        self.assertEqual(package, original)
        self.assertEqual(set(tasks[0].options[0]), {'option_id', 'text'})
        self.assertNotIn('subset', vars(tasks[0]))

    def test_mixed_selection_keeps_occurrence_gate_and_global_limit(self):
        package = self.mixed_package()
        self.config['selection'].update(subset='all', allow_provisional=False)
        with patch('evaluation.data.tasks.load_package', return_value=package):
            tasks, report, _ = prepare_tasks(self.config)
            self.assertEqual(len(tasks), 1)
            self.assertEqual(report['by_subset']['occurrence']['excluded_count'], 1)
            self.assertEqual(report['by_subset']['clean']['eligible_count'], 1)
            self.config['selection'].update(allow_provisional=True, limit=1)
            tasks, report, _ = prepare_tasks(self.config)
            self.assertEqual(report['candidate_count'], 1)
            self.config['selection'].update(limit=None, sample_ids=[self.q['sample_id']])
            self.assertEqual(len(prepare_tasks(self.config)[0]), 1)
            self.config['selection']['subset'] = 'clean'
            with self.assertRaisesRegex(ValueError, 'outside supported subset'):
                prepare_tasks(self.config)

    def test_clean_invalid_option_ids_fail_instead_of_filter(self):
        package = self.mixed_package()
        package[0][-1]['turns'][0]['options'][0]['option_id'] = 'invalid'
        self.config['selection']['subset'] = 'clean'
        with patch('evaluation.data.tasks.load_package', return_value=package):
            with self.assertRaises(ValueError):
                prepare_tasks(self.config)

    def test_subset_scoring_keeps_errors_not_run_and_ignores_prediction_labels(self):
        package = self.mixed_package()
        clean = package[1][-1]
        extra = copy.deepcopy(clean); extra['sample_id'] += '_not_run'
        annotations = package[1]+[extra]
        records = [dict(sample_id=self.q['sample_id'], status='success', raw_output='A',
                        predicted_option_id='o0', subset='clean'),
                   dict(sample_id=clean['sample_id'], status='media_error')]
        score = score_records(records, annotations, [a['sample_id'] for a in annotations])
        self.assertEqual(score['correct'], 1)
        self.assertEqual(score['by_subset']['occurrence']['correct'], 1)
        self.assertEqual(score['by_subset']['clean']['selected_tasks'], 2)
        self.assertEqual(score['by_subset']['clean']['status_counts'], {'media_error': 1, 'not_run': 1})
        self.assertFalse(score['by_subset']['clean']['complete'])
        self.assertEqual(score['by_subset']['clean']['accuracy_over_selected'], 0)
        empty = score_records([], annotations, [])
        self.assertIsNone(empty['by_subset']['clean']['accuracy_over_selected'])

    def test_mixed_package_run_scores_and_resume_without_extra_reset(self):
        package = self.mixed_package()
        output = self.root/'mixed_package'
        with contextlib.redirect_stdout(io.StringIO()):
            publish(output, *package)
        self.config['package_path'] = str(output)
        self.config['selection']['subset'] = 'all'
        adapter = RecordingAdapter()
        with contextlib.redirect_stdout(io.StringIO()):
            run(self.config, adapter=adapter, media_factory=fake_media)
            resumed = run(self.config, resume=True, adapter=RecordingAdapter(), media_factory=fake_media)
        self.assertEqual(sum(e[0] == 'reset' for e in adapter.events), 1)
        self.assertEqual([e[1] for e in adapter.events if e[0] == 'answer'], [[0], [0, 1, 2]])
        self.assertEqual(resumed['attempted'], 0)
        score = score_run(self.root/'run')
        self.assertEqual(score['by_subset']['clean']['correct'], 1)
        self.assertEqual(score['by_subset']['occurrence']['correct'], 1)

    def test_fixed_sampling_no_future_and_chunk_tail(self):
        frames = [(i/10, i) for i in range(41)]
        selected = list(sample_frames(frames, 2.95, 1))
        self.assertEqual([x[0] for x in selected], [0, 1, 2])
        self.assertEqual(selected, list(sample_frames(frames, 3.9, 1))[:3])
        self.assertEqual([len(c.frames) for c in chunk_frames(selected, 2)], [2, 1])
        self.assertEqual(list(sample_frames(frames, 0, 1)), [(0.0, 0)])

    def test_irregular_pts_keep_actual_timestamps(self):
        pts = [0.02, .6, 1.05, 1.8, 2.1, 3.3]
        selected = list(sample_frames([(t, None) for t in pts], 2.09, 1))
        self.assertEqual([x[0] for x in selected], [.02, 1.05])
        with self.assertRaises(ValueError):
            list(sample_frames([(0, None), (0, None)], 1, 1))

    def test_order_reset_and_question_isolation(self):
        adapter = RecordingAdapter()
        for _ in range(2):
            record = execute_task(adapter, self.task(), self.config['protocol'], fake_media)
            self.assertEqual(record['status'], 'success')
            self.assertEqual(record['observed_frames'], 3)
            self.assertEqual(record['last_observed_sec'], 2)
        self.assertEqual([e[0] for e in adapter.events], ['reset', 'observe', 'observe', 'answer']*2)
        for event in adapter.events:
            if event[0] == 'observe':
                self.assertEqual(len(event), 2)
            if event[0] == 'answer':
                self.assertEqual(event[1], [0, 1, 2])
                self.assertEqual(set(event[3][0]), {'option_id', 'text'})

    def test_stream_sorted_queries_share_memory_and_same_time_snapshot(self):
        task = self.task()
        tasks = [replace(task, sample_id='late', query_time_sec=3),
                 replace(task, sample_id='early_b', query_time_sec=.5),
                 replace(task, sample_id='early_a', query_time_sec=.5)]
        adapter = RecordingAdapter()
        records = list(execute_stream(adapter, tasks, self.config['protocol'], fake_media))
        self.assertEqual([r['sample_id'] for r in records], ['early_a', 'early_b', 'late'])
        answers = [e for e in adapter.events if e[0] == 'answer']
        self.assertEqual([e[1] for e in answers], [[0], [0], [0, 1, 2, 3]])
        self.assertEqual(sum(e[0] == 'reset' for e in adapter.events), 1)
        self.assertEqual(adapter.state, [0, 1, 2, 3])
        self.assertEqual([r['pending_frames'] for r in records], [1, 1, 0])
        self.assertTrue(all(r['status'] == 'success' for r in records))

    def test_model_specific_sampling_and_larger_chunks_remain_causal(self):
        protocol=copy.deepcopy(self.config['protocol'])
        protocol.update(sample_fps=4,chunk_frames=4)
        tasks=[replace(self.task(),sample_id=str(t),query_time_sec=t) for t in (.2,.5,.75,1.1)]
        adapter=RecordingAdapter()
        records=list(execute_stream(adapter,tasks,protocol,fake_media))
        self.assertTrue(all(r['status']=='success' for r in records))
        self.assertEqual([r['pending_frames'] for r in records],[1,3,3,1])
        answers=[e for e in adapter.events if e[0]=='answer']
        for event,task in zip(answers,tasks):
            self.assertTrue(all(ts<=task.query_time_sec for ts in event[1]))

    def test_adding_query_does_not_change_persistent_memory(self):
        task = self.task()
        early = replace(task, sample_id='early', query_time_sec=0)
        with_query, without_query = RecordingAdapter(), RecordingAdapter()
        a = list(execute_stream(with_query, [early, task], self.config['protocol'], fake_media))
        b = list(execute_stream(without_query, [task], self.config['protocol'], fake_media))
        self.assertEqual(with_query.state, without_query.state)
        self.assertEqual(with_query.state, [0, 1])
        self.assertEqual(a[-1]['last_observed_sec'], b[-1]['last_observed_sec'])

    def test_failed_mutating_answer_is_rolled_back(self):
        class MutatingAdapter(RecordingAdapter):
            def answer(self, question, options):
                result = super().answer(question, options)
                self.state.append('answer contamination')
                if question == 'fail':
                    raise RuntimeError('answer failed')
                return result
        adapter = MutatingAdapter()
        task = self.task()
        tasks = [replace(task, sample_id='early', question='fail', query_time_sec=0), task]
        records = list(execute_stream(adapter, tasks, self.config['protocol'], fake_media))
        self.assertEqual([r['status'] for r in records], ['inference_error', 'success'])
        self.assertEqual(adapter.state, [0, 1])
        self.assertEqual([e[1] for e in adapter.events if e[0] == 'answer'], [[0], [0, 1, 2]])

    def test_failed_persistent_update_blocks_remaining_stream(self):
        class BrokenAdapter(RecordingAdapter):
            def observe(self, frames, timestamps):
                raise RuntimeError('broken memory update')
        task = self.task()
        adapter = BrokenAdapter()
        records = list(execute_stream(adapter, [task, replace(task, sample_id='later', query_time_sec=3)],
                                      self.config['protocol'], fake_media))
        self.assertTrue(all(r['stream_state_invalid'] for r in records))
        self.assertFalse(any(e[0] == 'answer' for e in adapter.events))

    def test_run_resume_rebuilds_stream_without_reasking_completed_qa(self):
        task = self.task()
        tasks = [replace(task, sample_id='early', query_time_sec=0), task,
                 replace(task, sample_id='another', stream_id='other_stream')]
        class RetryAdapter(RecordingAdapter):
            def answer(self, question, options):
                super().answer(question, options)
                if len(self.state) != 1 and self.output == 'invalid':
                    raise RuntimeError('temporary inference failure')
                return 'A' if len(self.state) == 1 else self.output
        with patch('evaluation.core.runner.prepare_tasks', return_value=(tasks, {}, {})):
            with contextlib.redirect_stdout(io.StringIO()):
                first = RetryAdapter('invalid')
                run(self.config, adapter=first, media_factory=fake_media)
                second = RetryAdapter('A')
                run(self.config, resume=True, adapter=second, media_factory=fake_media)
        self.assertEqual(sum(e[0] == 'reset' for e in first.events), 2)
        self.assertEqual(sum(e[0] == 'reset' for e in second.events), 2)
        self.assertEqual([e[1] for e in second.events if e[0] == 'answer'], [[0, 1, 2], [0, 1, 2]])
        records = read_attempts(self.root/'run/predictions.jsonl')
        self.assertEqual(sum(r['sample_id'] == 'early' for r in records), 1)

    def test_future_chunk_never_reaches_adapter(self):
        def bad_media(*args):
            yield Chunk(['past', 'future'], [0, 3])
        adapter = RecordingAdapter()
        record = execute_task(adapter, self.task(), self.config['protocol'], bad_media)
        self.assertEqual(record['status'], 'inference_error')
        self.assertEqual(adapter.events, [('reset',)])

    def test_nonmonotonic_and_empty_history_fail(self):
        for chunks in [[], [Chunk(['a', 'b'], [1, .5])]]:
            record = execute_task(RecordingAdapter(), self.task(), self.config['protocol'], lambda *args: iter(chunks))
            self.assertEqual(record['status'], 'inference_error')

    def test_runtime_missing_media_is_not_silently_dropped(self):
        record = execute_task(RecordingAdapter(), self.task(), self.config['protocol'])
        self.assertEqual(record['status'], 'media_error')
        score = score_records([record], [self.a], [self.q['sample_id']])
        self.assertEqual(score['accuracy_over_selected'], 0)

    def test_deployment_root_overrides_stale_availability(self):
        self.config['media_roots'] = {'video': str(self.root/'server')}
        task = self.task()
        self.assertEqual(task.video_path, self.root/'server/video1.mp4')
        self.assertFalse(task.video_path.exists())
        self.config['media_roots']['typo'] = '/somewhere'
        with self.assertRaisesRegex(ValueError, 'Unknown media root'):
            self.task()

    def test_explicit_selection_and_provisional_gate(self):
        self.config['selection']['sample_ids'] = ['missing']
        with self.assertRaisesRegex(ValueError, 'outside supported subset'):
            self.task()
        self.config['selection']['sample_ids'] = []
        self.config['selection']['allow_provisional'] = False
        with self.assertRaisesRegex(ValueError, 'No eligible tasks'):
            self.task()

    def test_config_relative_paths_and_protocol_rejection(self):
        path = self.root/'config.json'
        path.write_text(json.dumps({'package_path': 'package', 'media_roots': {'video': 'server'}}))
        cfg = load_config(path)
        self.assertEqual(cfg['package_path'], str(self.root/'package'))
        self.assertEqual(cfg['media_roots']['video'], str(self.root/'server'))
        self.assertEqual(cfg['model']['adapter'], 'streaming_vlm')
        self.assertEqual(cfg['protocol']['sample_fps'], 2.0)
        for section, key, value in [('selection', 'source', 'egolife'), ('protocol', 'sample_fps', 0),
                                    ('protocol', 'chunk_frames', 3), ('protocol', 'reset_per_task', 'false'),
                                    ('model', 'max_new_tokens', 0)]:
            cfg = make_streaming_config(); cfg[section][key] = value
            with self.assertRaises(ValueError):
                validate_config(cfg)
        path.write_text('{"typo": 1}')
        with self.assertRaises(ValueError):
            load_config(path)

    def test_mcq_parser_does_not_guess(self):
        task = self.task()
        for text in ('A', ' A. ', 'A!'):
            self.assertEqual(parse_option(text, task.options), 'o0')
        for text in ('A or B', 'The answer might be A.', '', 'Shelf', 'o0', 'ABCDE'):
            self.assertIsNone(parse_option(text, task.options))
        prompt = mcq_prompt(task.question, task.options)
        self.assertIn('A. Shelf', prompt)
        self.assertNotIn('target_answer', prompt)

    def test_end_to_end_fake_run_resume_and_offline_scoring(self):
        with contextlib.redirect_stdout(io.StringIO()):
            run(self.config, adapter=RecordingAdapter(), media_factory=fake_media)
        score = score_run(self.root/'run')
        self.assertTrue(score['test_only'])
        self.assertEqual(score['accuracy_over_selected'], 1)
        with contextlib.redirect_stdout(io.StringIO()):
            result = run(self.config, resume=True, adapter=RecordingAdapter(), media_factory=fake_media)
        self.assertEqual(result['attempted'], 0)
        self.config['model']['video_input']['fps'] = 2
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            run(self.config, resume=True, adapter=RecordingAdapter(), media_factory=fake_media)

    def _public_package_fixture(self, *, public_labels=False, json_array=False):
        package = Path(self.config['package_path'])
        questions, annotations, streams, metadata = load_package(package)
        questions[0]['subset'] = 'echo'
        if public_labels:
            annotations[0]['context']['subset'] = 'echo'
            del annotations[0]['context']['condition_basis']
        streams[0]['duration_sec'] = 3
        for name, data in zip(('questions', 'annotations', 'streams'), (questions, annotations, streams)):
            jsonl = package / f'{name}.jsonl'
            if json_array:
                (package / f'{name}.json').write_text(json.dumps(data))
                jsonl.unlink()
            else:
                jsonl.write_text(json.dumps(data[0])+'\n')

        manifest_path = package/'manifest.json'
        manifest_path.write_text(json.dumps({**metadata, 'package_format': 'egoprobe_release',
                                             'counts': {'tasks': 999}}))
        self.config['media_roots'] = {'qaego4d_video': str(self.root/'videos')}
        return manifest_path

    def test_public_package_without_manifest_can_run_resume_and_score(self):
        manifest_path = self._public_package_fixture(public_labels=True, json_array=True)
        package = manifest_path.parent
        with contextlib.redirect_stdout(io.StringIO()):
            run(self.config, adapter=RecordingAdapter(), media_factory=fake_media)
        run_manifest_path = self.root/'run/run_manifest.json'
        run_id = json.loads(run_manifest_path.read_text())['run_id']

        manifest_path.unlink()
        _, _, _, computed = load_package(package)
        self.assertEqual(computed['counts'], {'tasks': 1, 'streams': 1, 'base_single_turn': 0,
                                              'echo_single_turn': 1, 'echo_multi_turn': 0})
        with contextlib.redirect_stdout(io.StringIO()):
            result = run(self.config, resume=True, adapter=RecordingAdapter(), media_factory=fake_media)
        self.assertEqual(result['attempted'], 0)
        self.assertEqual(json.loads(run_manifest_path.read_text())['run_id'], run_id)
        self.assertEqual(score_run(self.root/'run', write=False)['correct'], 1)

    def test_public_qaego4d_finds_flat_and_official_video_layouts(self):
        self._public_package_fixture().unlink()
        root = self.root/'videos'
        flat = root/'video1.mp4'
        official = root/'v1/full_scale/video1.mp4'
        self.assertEqual(self.task().video_path, flat)
        official.parent.mkdir(parents=True)
        official.touch()
        self.assertEqual(self.task().video_path, official)
        flat.touch()
        self.assertEqual(self.task().video_path, flat)

    def test_public_qaego4d_rejects_official_paths_outside_the_media_root(self):
        self._public_package_fixture().unlink()
        official = self.root/'videos/v1/full_scale/video1.mp4'
        official.parent.mkdir(parents=True)
        outside = self.root/'outside.mp4'
        outside.touch()
        official.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, 'Media path escapes its configured root'):
            self.task()

    def test_local_run_does_not_read_model_files_for_identity(self):
        upstream, weights, auxiliary = (self.root/name for name in ('upstream', 'weights', 'auxiliary'))
        for path in (upstream, weights, auxiliary):
            path.mkdir()
        (upstream/'model.py').write_text('# fixture')
        (weights/'model.safetensors').touch()
        (auxiliary/'embedding.safetensors').touch()
        self.config['model'].update(upstream_path=str(upstream), checkpoint_path=str(weights))
        manifest_path = self.root/'run/run_manifest.json'

        original_open = Path.open

        def reject_model_file_reads(path, *args, **kwargs):
            self.assertTrue(all(not path.is_relative_to(root) for root in (upstream, weights, auxiliary)),
                            f'Unexpected model file read: {path}')
            return original_open(path, *args, **kwargs)

        class InstalledAdapter(RecordingAdapter):
            @staticmethod
            def prompt_version(qa_format):
                return f'test-{qa_format}'

            @classmethod
            def additional_model_paths(cls, model):
                return {'embedding': auxiliary}

        with patch('evaluation.core.runner.adapter_class', return_value=InstalledAdapter), \
             patch.object(Path, 'open', reject_model_file_reads), contextlib.redirect_stdout(io.StringIO()):
            result = run(self.config, media_factory=fake_media)
            manifest = json.loads(manifest_path.read_text())
            resumed = run(self.config, resume=True, media_factory=fake_media)
        self.assertEqual(result['attempted'], 1)
        self.assertEqual(resumed['attempted'], 0)
        self.assertEqual(json.loads(manifest_path.read_text())['run_id'], manifest['run_id'])

    def test_parse_error_is_final_on_resume(self):
        with contextlib.redirect_stdout(io.StringIO()):
            run(self.config, adapter=RecordingAdapter('A or B'), media_factory=fake_media)
        self.assertEqual(score_run(self.root/'run')['status_counts'], {'parse_error': 1})
        adapter = RecordingAdapter('A')
        with contextlib.redirect_stdout(io.StringIO()):
            run(self.config, resume=True, adapter=adapter, media_factory=fake_media)
        records = read_attempts(self.root/'run/predictions.jsonl')
        self.assertEqual([r['attempt'] for r in records], [1])
        self.assertEqual(adapter.events, [])
        self.assertEqual(score_run(self.root/'run')['correct'], 0)

    def test_runtime_change_is_not_resumed(self):
        rec = Recorder(self.root/'journal', {'version': 1}, {})
        rec.set_runtime({'torch': 'a'})
        with self.assertRaisesRegex(ValueError, 'Runtime changed'):
            rec.set_runtime({'torch': 'b'})

    def test_corrupt_journal_fails_closed(self):
        path = self.root/'broken.jsonl'; path.write_text('{"sample_id":')
        with self.assertRaisesRegex(ValueError, 'Corrupt prediction'):
            read_attempts(path)

    def test_harness_identity_contains_only_executable_sources(self):
        inventory = harness_inventory()
        self.assertIn('evaluation/data/package.py', inventory)
        self.assertIn('evaluation/core/runner.py', inventory)
        self.assertIn('evaluation/adapters/streaming_vlm/adapter.py', inventory)
        for name in ('core/checkpoint.py', 'data/tasks.py', 'data/video_reader.py',
                     'score_results.py', 'core/records.py', 'adapters/factory.py',
                     'adapters/streaming_vlm/prompt.py',
                     'adapters/streaming_vlm/checkpoint.py'):
            self.assertIn('evaluation/'+name, inventory)
        self.assertTrue(all(p.endswith('.py') for p in inventory))
        self.assertFalse(any('/models/' in p or '/tests/' in p for p in inventory))

    def test_score_keeps_not_run_tasks(self):
        result = score_records([], [self.a], [self.q['sample_id']])
        self.assertEqual(result['accuracy_over_selected'], 0)
        self.assertFalse(result['complete'])

    def test_score_uses_normalized_prediction_not_model_specific_text(self):
        row = {'sample_id': self.q['sample_id'], 'status': 'success',
               'raw_output': '<model-specific answer>', 'predicted_option_id': 'o0'}
        result = score_records([row], [self.a], [self.q['sample_id']])
        self.assertEqual(result['correct'], 1)
        row['predicted_option_id'] = 'o4'
        with self.assertRaisesRegex(ValueError, 'invalid normalized option'):
            score_records([row], [self.a], [self.q['sample_id']])

    @unittest.skipUnless(importlib.util.find_spec('av') and importlib.util.find_spec('numpy'), 'PyAV/NumPy not installed')
    def test_real_encoded_video_pts_roundtrip(self):
        import av
        import numpy as np
        path = self.root/'synthetic.mp4'
        with av.open(str(path), 'w') as container:
            stream = container.add_stream('mpeg4', rate=10)
            stream.width = stream.height = 32
            stream.pix_fmt = 'yuv420p'
            for i in range(30):
                frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), i*5, dtype=np.uint8), format='rgb24')
                frame.pts = i
                frame.time_base = Fraction(1, 10)
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        chunks = list(iter_video(path, 2.5, 1, 2))
        self.assertEqual([t for c in chunks for t in c.timestamps], [0, 1, 2])
        with self.assertRaisesRegex(ValueError, 'exceeds actual'):
            list(iter_video(path, 10, 1, 2))


if __name__ == '__main__':
    unittest.main()
