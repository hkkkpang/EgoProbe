import contextlib
import copy
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from evaluation.data.package import load_package, publish, turn
from evaluation.adapters.base import AnswerResult
from evaluation.adapters.streaming_vlm.prompt import parse_option
from evaluation.data.tasks import prepare_tasks
from evaluation.data.egolife_index import build_index
from evaluation.data.video_reader import iter_segmented_video
from evaluation.core.records import read_attempts
from evaluation.core.runner import execute_stream, run
from evaluation.score_results import score_run
from evaluation.score_results import score_records
from evaluation.tests.test_harness import make_package, RecordingAdapter, fake_media, make_streaming_config


class DialogueAdapter(RecordingAdapter):
    supports_multi_turn = True

    def __init__(self, outputs=('A', 'A')):
        super().__init__()
        self.outputs = iter(outputs)
        self.dialogues = []

    def answer_turn(self, question, options, history):
        self.dialogues.append((question, copy.deepcopy(history), list(self.state)))
        raw = next(self.outputs)
        if isinstance(raw, Exception):
            self.state.append('polluted')
            raise raw
        return AnswerResult(raw, parse_option(raw, options))


def multi_package(root):
    make_package(root)
    qs, anns, streams, manifest = load_package(root/'package')
    q, a = copy.deepcopy(qs[0]), copy.deepcopy(anns[0])
    q.update(sample_id='qaego4d:multi_turn:test', parent_id=qs[0]['sample_id'], qa_format='multi_turn')
    q['turns'] = [turn('r1', 'Did I pick up a cup?', ['Yes', 'No']),
                  {**q['turns'][0], 'turn_id': 'r2'}]
    a.update(sample_id=q['sample_id'], answers=[{'turn_id': 'r1', 'correct_option_id': 'o0'},
                                              {'turn_id': 'r2', 'correct_option_id': 'o0'}])
    a['option_annotations'] = [{'turn_id': 'r1', 'option_id': f'o{i}', 'role': 'binary_response',
        'occurrence_ids': [], 'attribution_status': 'not_applicable'} for i in range(2)] + [
        {**o, 'turn_id': 'r2'} for o in a['option_annotations']]
    with contextlib.redirect_stdout(io.StringIO()):
        publish(root/'multi', qs+[q], anns+[a], streams, manifest)
    return q, a


class MultiTurnTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.q, self.a = multi_package(self.root)
        self.config = make_streaming_config()
        self.config.update(package_path=str(self.root/'multi'), output_dir=str(self.root/'run'))
        self.config['selection']['qa_format'] = 'multi_turn'
        self.task = prepare_tasks(self.config)[0][0]

    def execute(self, adapter, tasks=None):
        return list(execute_stream(adapter, tasks or [self.task], self.config['protocol'], fake_media))

    def test_yes_immediately_follows_up_without_new_observations(self):
        adapter = DialogueAdapter()
        record, = self.execute(adapter)
        self.assertEqual(record['end_reason'], 'r2_completed')
        self.assertEqual(adapter.dialogues[0][1], [])
        self.assertEqual(adapter.dialogues[1][1], [{**self.task.turns[0], 'raw_output': 'A'}])
        self.assertEqual(adapter.dialogues[0][2], adapter.dialogues[1][2])
        self.assertEqual(adapter.state, [0., 1.])  # odd tail remains branch-local
        self.assertEqual([e for e in adapter.events if e[0] == 'observe'],
                         [('observe', [0., 1.]), ('observe', [2.])])

    def test_no_and_invalid_stop(self):
        for raw, status, ending in [('B', 'success', 'r1_no'), ('C', 'parse_error', 'r1_parse_error')]:
            adapter = DialogueAdapter((raw,))
            r, = self.execute(adapter)
            self.assertEqual((r['status'], r['end_reason']), (status, ending))
            self.assertEqual(r['turns'][1]['status'], 'not_asked')
            self.assertEqual(len(adapter.dialogues), 1)

    def test_answer_metadata_saved_separately_for_each_turn(self):
        adapter = DialogueAdapter()
        adapter.answer_metadata = lambda: {'answer_mode': 'option_logits', 'round': len(adapter.dialogues)}
        record, = self.execute(adapter)
        self.assertEqual([r['answer_metadata']['round'] for r in record['turns']], [1,2])
        adapter = DialogueAdapter(('B',))
        adapter.answer_metadata = lambda: {'answer_mode': 'option_logits'}
        record, = self.execute(adapter)
        self.assertIn('answer_metadata', record['turns'][0])
        self.assertNotIn('answer_metadata', record['turns'][1])

    def test_single_turn_answer_metadata_is_preserved(self):
        config = copy.deepcopy(self.config)
        config['selection']['qa_format'] = 'single_turn'
        tasks = prepare_tasks(config)[0]
        adapter = RecordingAdapter()
        adapter.answer_metadata = lambda: {'answer_mode': 'option_logits', 'options': [{'logit': 1.}]}
        record, = list(execute_stream(adapter,tasks,config['protocol'],fake_media))
        self.assertEqual(record['answer_metadata']['options'], [{'logit':1.}])

    def test_r2_error_restores_memory_and_next_case_is_independent(self):
        later = replace(self.task, sample_id='later', query_time_sec=3.)
        adapter = DialogueAdapter(('A', RuntimeError('failed'), 'A', 'A'))
        records = self.execute(adapter, [self.task, later])
        self.assertEqual(records[0]['end_reason'], 'r2_inference_error')
        self.assertEqual(records[1]['status'], 'success')
        self.assertEqual(adapter.dialogues[2][1], [])
        self.assertNotIn('polluted', adapter.state)
        self.assertEqual(adapter.state, [0., 1., 2., 3.])

    def test_unsupported_adapter_fails_explicitly(self):
        with self.assertRaisesRegex(ValueError, 'support multi-turn'):
            self.execute(RecordingAdapter())

    def test_run_resume_no_is_complete_and_score_is_zero(self):
        with contextlib.redirect_stdout(io.StringIO()):
            run(self.config, adapter=DialogueAdapter(('B',)), media_factory=fake_media)
            result = run(self.config, resume=True, adapter=DialogueAdapter(()), media_factory=fake_media)
        self.assertEqual(result['attempted'], 0)
        scores = score_run(self.root/'run')
        self.assertEqual(scores['end_to_end_accuracy'], 0)
        self.assertEqual(scores['r2_triggered'], 0)
        self.assertIsNone(scores['r2_conditional_accuracy'])

    def test_resume_r2_failure_retries_whole_dialogue(self):
        adapter = DialogueAdapter(('A', 'A'))
        with contextlib.redirect_stdout(io.StringIO()):
            run(self.config, adapter=DialogueAdapter(('A', RuntimeError('failed'))), media_factory=fake_media)
            run(self.config, resume=True, adapter=adapter, media_factory=fake_media)
        self.assertEqual(adapter.dialogues[0][1], [])
        self.assertEqual(len(read_attempts(self.root/'run/predictions.jsonl')), 2)
        self.assertEqual(score_run(self.root/'run')['end_to_end_accuracy'], 1)

    def test_r2_failure_keeps_conditional_denominator(self):
        record, = self.execute(DialogueAdapter(('A', RuntimeError('failed'))))
        scores = score_records([record], [self.a], [self.q['sample_id']], 'multi_turn')
        self.assertEqual(scores['r1_accuracy'], 1)
        self.assertEqual(scores['r2_triggered'], 1)
        self.assertEqual(scores['r2_conditional_accuracy'], 0)
        self.assertEqual(scores['end_to_end_accuracy'], 0)

    def test_task_contains_no_answers_or_provenance(self):
        for t in self.task.turns:
            self.assertEqual(set(t), {'question', 'options'})
        self.assertEqual(self.task.yes_option_id, 'o0')

    def test_inserted_dialogue_does_not_change_persistent_memory(self):
        later = replace(self.task, sample_id='later', query_time_sec=3.)
        with_early, without = DialogueAdapter(('A', 'A', 'A', 'A')), DialogueAdapter(('A', 'A'))
        self.execute(with_early, [self.task, later])
        self.execute(without, [later])
        self.assertEqual(with_early.dialogues[-1][2], without.dialogues[-1][2])
        self.assertEqual(with_early.state, without.state)

    def test_egolife_multiturn_cross_day_uses_single_stream(self):
        qs, anns, streams, manifest = load_package(self.root/'multi')
        for q in qs:
            q.update(source_dataset='egolife', stream_id='egolife:participant:A1_JAKE',
                     coordinate_system='participant_global', query_time_sec=86400.5)
        streams[0].update(source_dataset='egolife', stream_id=qs[0]['stream_id'], source_stream_id='A1_JAKE',
                          coordinate_system='participant_global', time_origin='DAY1_00:00:00', segments=[])
        manifest['media_roots'] = {'egolife_video': str(self.root/'raw')}
        with contextlib.redirect_stdout(io.StringIO()):
            publish(self.root/'ego', qs, anns, streams, manifest)
        for day in range(1, 8):
            path = self.root/'raw'/'A1_JAKE'/f'DAY{day}'/f'DAY{day}_A1_JAKE_00000000.mp4'
            path.parent.mkdir(parents=True)
            path.write_bytes(b'fixture-not-video')
        index = self.root/'index.json'
        build_index(self.root/'raw', index, probe_fn=lambda p: {'duration_sec': 2., 'pts_origin_sec': 0.,
            'time_base': '1/30', 'avg_frame_rate': '30/1', 'width': 16, 'height': 16})
        config = copy.deepcopy(self.config)
        config.update(package_path=str(self.root/'ego'), media_index_path=str(index))
        config['selection']['source'] = 'egolife'
        tasks = prepare_tasks(config)[0]
        def decoder(segment, end):
            for t in (0., .5, 1., 1.5):
                if t <= end:
                    yield t, 'frame'
        def reader(source, query, fps, size):
            return iter_segmented_video(source, query, fps, size, decoder)
        adapter = DialogueAdapter()
        record, = list(execute_stream(adapter, tasks, config['protocol'], reader))
        self.assertEqual(record['end_reason'], 'r2_completed')
        self.assertEqual(record['last_observed_sec'], 86400.)
        self.assertEqual(adapter.events.count(('reset',)), 1)
        self.assertEqual(adapter.dialogues[0][2], adapter.dialogues[1][2])

    def test_scorer_rejects_illegal_r2_after_no(self):
        record, = self.execute(DialogueAdapter())
        record['turns'][0]['predicted_option_id'] = 'o1'
        with self.assertRaisesRegex(ValueError, 'without a successful Yes'):
            score_records([record], [self.a], [self.q['sample_id']], 'multi_turn')


if __name__ == '__main__':
    unittest.main()
