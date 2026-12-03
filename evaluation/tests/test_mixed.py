"""Mixed scheduling, frozen-format scoring, and same-time checkpoint contracts."""
import contextlib
import copy
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from evaluation.data.package import load_package
from evaluation.core.config import validate_config
from evaluation.core.runner import run, execute_stream, isolated_answer
from evaluation.core.checkpoint import Checkpoints
from evaluation.data.tasks import prepare_tasks
from evaluation.score_results import score_run
from evaluation.score_results import score_records
from evaluation.core.records import read_attempts
from evaluation.tests.test_multi_turn import multi_package
from evaluation.tests.test_checkpoint import StateDialogueAdapter
from evaluation.tests.test_harness import fake_media, make_streaming_config


class MixedTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        multi_package(self.root)
        self.c = make_streaming_config()
        self.c.update(package_path=str(self.root/'multi'), output_dir=str(self.root/'run'))
        self.c['selection']['qa_format'] = 'mixed'
        self.c['checkpoint'].update(enabled=True, interval_sec=100000)

    def run_quiet(self, adapter=None, resume=False):
        with contextlib.redirect_stdout(io.StringIO()):
            return run(self.c, resume=resume, adapter=adapter or StateDialogueAdapter(), media_factory=fake_media)

    def test_selection_is_union_and_prompt_versions_are_separate(self):
        mixed, report, _ = prepare_tasks(self.c)
        union = set()
        for fmt in ('single_turn', 'multi_turn'):
            config = copy.deepcopy(self.c); config['selection']['qa_format'] = fmt
            union.update(t.sample_id for t in prepare_tasks(config)[0])
            self.assertEqual(report['by_format'][fmt]['eligible_count'], 1)
        self.assertEqual({t.sample_id for t in mixed}, union)
        self.run_quiet()
        manifest = json.loads((self.root/'run/run_manifest.json').read_text())
        self.assertEqual(set(manifest['identity']['prompt_version']), {'single_turn', 'multi_turn'})
        self.assertEqual(self.run_quiet(resume=True)['attempted'], 0)

    def test_pair_order_and_subsequent_observation(self):
        tasks = prepare_tasks(self.c)[0]
        single = next(t for t in tasks if not t.turns)
        multi = next(t for t in tasks if t.turns)
        final_states = []
        for pair in ([single, multi], [multi, single]):
            # IDs determine deterministic ordering; test both pair orders explicitly.
            ordered = [replace(t, sample_id=f'{i}') for i, t in enumerate(pair)]
            later = replace(single, sample_id='later', query_time_sec=3.)
            adapter = StateDialogueAdapter()
            def answer(question, options):
                adapter.state.append('single answer MUST NOT LEAK')
                return 'A'
            adapter.answer = answer
            rows = list(execute_stream(adapter, ordered+[later], self.c['protocol'], fake_media))
            self.assertTrue(all(r['status'] == 'success' for r in rows))
            for _, history, state in adapter.dialogues:
                self.assertNotIn('single answer MUST NOT LEAK', state)
                self.assertEqual(state, [0., 1., 2.])
            self.assertEqual(adapter.dialogues[0][1], [])
            self.assertEqual(len(adapter.dialogues[1][1]), 1)
            self.assertEqual(sum(e == ('observe', [0., 1.]) for e in adapter.events), 1)
            final_states.append(adapter.state)
        self.assertEqual(final_states, [[0., 1., 2., 3.]]*2)

    def test_no_does_not_skip_single(self):
        self.run_quiet(StateDialogueAdapter(('B',)))
        rows = read_attempts(self.root/'run/predictions.jsonl')
        self.assertEqual(len(rows), 2)
        self.assertEqual(next(r for r in rows if r['qa_format']=='multi_turn')['end_reason'], 'r1_no')
        self.assertEqual(next(r for r in rows if r['qa_format']=='single_turn')['status'], 'success')

    def test_resume_between_same_time_pair(self):
        # Force single before multi without altering package identity/IDs.
        import evaluation.core.runner as runner
        original_execute = runner.execute_stream
        original_boundary = Checkpoints.boundary
        def reversed_ties(adapter, tasks, *args, **kwargs):
            # Sorting is internal, so execute single in a first generator, retaining
            # checkpoint, then let normal resume process the still-pending multi.
            return original_execute(adapter, [t for t in tasks if not t.turns], *args, **kwargs)
        def stop_after_record(manager, *args, **kwargs):
            if manager.recorder.records:
                manager.request_stop()
            return original_boundary(manager, *args, **kwargs)
        with patch.object(runner, 'execute_stream', reversed_ties), patch.object(Checkpoints, 'boundary', stop_after_record):
            self.assertEqual(self.run_quiet()['status'], 'checkpoint_stopped')
        before = read_attempts(self.root/'run/predictions.jsonl')
        self.assertEqual(len(before), 1); self.assertEqual(before[0]['qa_format'], 'single_turn')
        self.assertTrue(list((self.root/'run/checkpoints').rglob('complete.json')))
        adapter = StateDialogueAdapter()
        result = self.run_quiet(adapter, True)
        self.assertEqual(result['attempted'], 1)
        self.assertIn(('restore',), adapter.events)
        self.assertEqual(adapter.dialogues[0][1], [])
        self.assertEqual(adapter.dialogues[0][2], [0., 1., 2.])
        rows = read_attempts(self.root/'run/predictions.jsonl')
        self.assertEqual(len({r['sample_id'] for r in rows}), 2)
        self.assertFalse(list((self.root/'run/checkpoints').rglob('complete.json')))

    def test_failed_r2_retries_whole_episode(self):
        result = self.run_quiet(StateDialogueAdapter(('A', RuntimeError('R2 failed'))))
        self.assertEqual(result['status'], 'stopped_on_failure')
        adapter = StateDialogueAdapter()
        self.run_quiet(adapter, True)
        self.assertEqual(adapter.dialogues[0][1], [])
        rows = read_attempts(self.root/'run/predictions.jsonl')
        self.assertEqual(len(rows), 3)
        self.assertTrue(score_run(self.root/'run', self.root/'multi', write=False)['complete'])

    def test_mixed_scores_equal_separate_and_partial_denominators(self):
        self.run_quiet()
        qs, aa, _, _ = load_package(self.root/'multi')
        rows = read_attempts(self.root/'run/predictions.jsonl')
        ids = [q['sample_id'] for q in qs]
        score = score_records(rows, aa, ids, 'mixed', questions=qs)
        self.assertNotIn('accuracy_over_selected', score)
        for fmt in ('single_turn', 'multi_turn'):
            selected = [q['sample_id'] for q in qs if q['qa_format']==fmt]
            subset = [r for r in rows if r['sample_id'] in selected]
            self.assertEqual(score['by_format'][fmt], score_records(subset, aa, selected, fmt, questions=qs))
        partial = score_records(rows[:1], aa, ids, 'mixed', questions=qs)
        self.assertFalse(partial['complete']); self.assertEqual(partial['attempted_tasks'], 1)
        bad = copy.deepcopy(rows); bad[0]['qa_format'] = 'not-a-format'
        with self.assertRaisesRegex(ValueError, 'format differs'):
            score_records(bad, aa, ids, 'mixed', questions=qs)
        with self.assertRaisesRegex(ValueError, 'frozen questions'):
            score_records(rows, aa, ids, 'mixed')

    def test_mixed_rejects_per_task_reset(self):
        self.c['checkpoint']['enabled'] = False
        self.c['protocol']['reset_per_task'] = True
        with self.assertRaisesRegex(ValueError, 'continuous'):
            validate_config(self.c)

    def test_isolation_failure_stops_run_with_or_without_checkpoints(self):
        for enabled in (False, True):
            for stage in ('setup', 'restore'):
                with self.subTest(checkpoints=enabled, stage=stage):
                    class BrokenAdapter(StateDialogueAdapter):
                        inject_failure = True
                        @contextlib.contextmanager
                        def answer_context(self):
                            if not self.inject_failure:
                                with super().answer_context():
                                    yield
                                return
                            self.state.append('POISONED')
                            if stage == 'setup':
                                raise RuntimeError('injected setup failure')
                            try:
                                yield
                            finally:
                                raise RuntimeError('injected restoration failure')
                    self.c['checkpoint']['enabled'] = enabled
                    self.c['output_dir'] = str(self.root/f'broken_{enabled}_{stage}')
                    a = BrokenAdapter()
                    result = self.run_quiet(a)
                    self.assertEqual(result['status'], 'stopped_on_failure')
                    self.assertEqual(result['attempted'], 1)
                    out = Path(self.c['output_dir'])
                    rows = read_attempts(out/'predictions.jsonl')
                    self.assertEqual(len(rows), 1)
                    self.assertTrue(rows[0]['stream_state_invalid'])
                    self.assertTrue(rows[0]['isolation_failed'])
                    self.assertEqual(rows[0]['error']['type'], 'AnswerIsolationError')
                    for p in (out/'checkpoints').rglob('state.json'):
                        self.assertNotIn('POISONED', p.read_text())
                    fresh = BrokenAdapter()
                    fresh.inject_failure = False
                    resumed = self.run_quiet(fresh, resume=True)
                    self.assertEqual(resumed['status'], 'completed')
                    self.assertEqual(resumed['attempted'], 2)
                    for _, _, state in fresh.dialogues:
                        self.assertNotIn('POISONED', state)

    def test_direct_scheduler_stops_after_single_restore_failure(self):
        tasks = prepare_tasks(self.c)[0]
        single = next(t for t in tasks if not t.turns)
        multi = next(t for t in tasks if t.turns)
        class BrokenAdapter(StateDialogueAdapter):
            @contextlib.contextmanager
            def answer_context(self):
                try:
                    yield
                finally:
                    self.state.append('SINGLE ANSWER LEAK')
                    raise RuntimeError('restore failed')
        a = BrokenAdapter()
        rows = list(execute_stream(a, [replace(single, sample_id='0'),
                                      replace(multi, sample_id='1')],
                                   self.c['protocol'], fake_media))
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]['isolation_failed'])
        self.assertEqual(a.dialogues, [])

    def test_generation_failure_with_successful_restore_is_not_isolation_failure(self):
        a = StateDialogueAdapter()
        a.state = ['persistent']
        with self.assertRaisesRegex(ValueError, 'generation failed'):
            with isolated_answer(a):
                a.state.append('temporary')
                raise ValueError('generation failed')
        self.assertEqual(a.state, ['persistent'])


class PositionalIsolationTests(unittest.TestCase):
    def test_streaming_rotary_inplace_and_new_attrs_restore(self):
        import torch
        from evaluation.adapters.streaming_vlm.state import auxiliary_state, restore_auxiliary
        model = torch.nn.Module(); model.rotary_emb = torch.nn.Module()
        model.rotary_emb.register_buffer('inv_freq', torch.ones(2))
        model.rotary_emb.max_seq_len_cached = 8
        model.rope_deltas = torch.tensor([1])
        saved = auxiliary_state(model)
        model.rotary_emb.inv_freq.add_(9)
        model.rotary_emb.register_buffer('temporary', torch.ones(1))
        model.rotary_emb.max_seq_len_cached = 99
        model.rotary_emb.attention_scaling = 2.
        model.rope_deltas.add_(3)
        restore_auxiliary(model, saved)
        self.assertTrue(torch.equal(model.rotary_emb.inv_freq, torch.ones(2)))
        self.assertEqual(model.rotary_emb.max_seq_len_cached, 8)
        self.assertFalse(hasattr(model.rotary_emb, 'attention_scaling'))
        self.assertNotIn('temporary', model.rotary_emb._buffers)
        self.assertEqual(model.rope_deltas.item(), 1)
