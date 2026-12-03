import contextlib
import copy
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from evaluation.core.config import DEFAULTS, validate_config
from evaluation.core.runner import run
from evaluation.core.offline_prefix import execute
from evaluation.core.prefix_runtime import PrefixStop
from evaluation.adapters.offline_settings import defaults
from evaluation.core.records import Recorder, read_attempts
from evaluation.score_results import score_run
from evaluation.tests.test_multi_turn import multi_package, DialogueAdapter


class OfflineFake(DialogueAdapter):
    def __init__(self):
        super().__init__(('A',)*20)
        self.prepared = []
    def load(self, config): pass
    def prepare_prefix(self, media, query, seed, stop_check):
        stop_check(); self.prepared.append((query,seed)); self.state=['pixels']
        return {'sampled_frames':2, 'samples':[{'source_sec':0.},{'source_sec':query}]}
    def release_prefix(self): self.state=[]


class OfflineExecutionTests(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory();self.addCleanup(folder.cleanup)
        self.root=Path(folder.name);multi_package(self.root)
        self.c=copy.deepcopy(DEFAULTS)
        self.c.update(package_path=str(self.root/'multi'),output_dir=str(self.root/'run'))
        self.c['model'].update(defaults('qwen35'),adapter='qwen35')
        self.c['protocol'].update(mode='offline_prefix',clock_exposure='native_recorded_time',sample_fps=None,chunk_frames=None)
        self.c['selection']['qa_format']='mixed'

    def run_fake(self,a,resume=False):
        with contextlib.redirect_stdout(io.StringIO()): return run(self.c,adapter=a,resume=resume)

    def test_mixed_shared_input_and_scoring(self):
        a=OfflineFake();self.assertEqual(self.run_fake(a)['attempted'],2)
        self.assertEqual(len(a.prepared),1)
        rows=read_attempts(self.root/'run/predictions.jsonl')
        self.assertEqual(len({r['prefix_audit'] for r in rows}),1)
        self.assertIsNone(rows[0]['prefix_audit'])
        self.assertFalse((self.root/'run/prefix_audits').exists())
        self.assertEqual(sum(r['prefix_prepare_charged_sec']>0 for r in rows),1)
        self.assertTrue(score_run(self.root/'run',self.root/'multi',write=False)['complete'])
        self.assertEqual(a.dialogues[0][1],[])
        self.assertEqual(len(a.dialogues[1][1]),1)
        self.assertEqual(self.run_fake(OfflineFake(),True)['attempted'],0)

    def test_resume_between_pair_same_seed(self):
        original=Recorder.save
        def stop(recorder,row): original(recorder,row);raise PrefixStop()
        a=OfflineFake()
        with patch.object(Recorder,'save',stop):
            self.assertEqual(self.run_fake(a)['status'],'prefix_stopped')
        b=OfflineFake();self.assertEqual(self.run_fake(b,True)['attempted'],1)
        self.assertEqual(a.prepared,b.prepared)
        self.assertFalse((self.root/'run/checkpoints').exists())

    def test_old_audit_preserved_on_resume_without_new_sidecars(self):
        legacy = self.root/'run/prefix_audits/legacy.json'
        def old_writer(root, audit):
            legacy.parent.mkdir(parents=True, exist_ok=True)
            legacy.write_text('{"legacy": true}')
            return 'prefix_audits/legacy.json'
        original = Recorder.save
        def stop(recorder, row):
            original(recorder, row)
            raise PrefixStop()
        with patch('evaluation.core.offline_prefix.write_audit', old_writer), \
                patch.object(Recorder, 'save', stop):
            self.assertEqual(self.run_fake(OfflineFake())['status'], 'prefix_stopped')
        old_bytes = legacy.read_bytes()
        self.assertEqual(self.run_fake(OfflineFake(), True)['attempted'], 1)
        rows = read_attempts(self.root/'run/predictions.jsonl')
        self.assertEqual(rows[0]['prefix_audit'], 'prefix_audits/legacy.json')
        self.assertIsNone(rows[1]['prefix_audit'])
        self.assertEqual(list(legacy.parent.iterdir()), [legacy])
        self.assertEqual(legacy.read_bytes(), old_bytes)
        self.assertTrue(score_run(self.root/'run', self.root/'multi', write=False)['complete'])

    def test_budget_change_rejects_resume(self):
        self.run_fake(OfflineFake())
        self.c['model']['offline']['num_frames']=128
        with self.assertRaises(ValueError):self.run_fake(OfflineFake(),True)

    def test_old_qwen_input_version_rejects_resume(self):
        version=self.c['model']['offline'].pop('input_version')
        # Simulate a manifest produced by the old runner, before v2 validation.
        with patch('evaluation.core.runner.validate_config'):
            self.run_fake(OfflineFake())
        self.c['model']['offline']['input_version']=version
        with self.assertRaisesRegex(ValueError,'Resume identity mismatch'):
            self.run_fake(OfflineFake(),True)

    def test_parse_error_is_final_and_does_not_stop(self):
        a=OfflineFake();a.outputs=iter(('not an answer',)*20)
        # Force parser failure for both single and multi responses.
        a.parse_answer=lambda *args:None
        result=self.run_fake(a)
        self.assertEqual(result['attempted'],2)
        self.assertEqual({r['status'] for r in read_attempts(self.root/'run/predictions.jsonl')},{'parse_error'})
        self.assertEqual(self.run_fake(OfflineFake(),True)['attempted'],0)

    def test_failure_stops_and_can_retry(self):
        a=OfflineFake()
        def fail(*args):raise RuntimeError('decode failed')
        a.prepare_prefix=fail
        self.assertEqual(self.run_fake(a)['status'],'stopped_on_failure')
        self.assertEqual(self.run_fake(OfflineFake(),True)['attempted'],2)

    def test_restore_failure_stops(self):
        a=OfflineFake()
        @contextlib.contextmanager
        def bad():
            yield
            raise RuntimeError('restore failure')
        a.answer_context=bad
        self.assertEqual(self.run_fake(a)['status'],'stopped_on_failure')
        self.assertTrue(read_attempts(self.root/'run/predictions.jsonl')[0]['isolation_failed'])

    def test_validation(self):
        validate_config(self.c)
        self.c['checkpoint']['enabled']=True
        with self.assertRaises(ValueError):validate_config(self.c)
        self.c['checkpoint']['enabled']=False
        self.c['model']['offline']['backend']='codec'
        with self.assertRaisesRegex(ValueError,'Codec'):validate_config(self.c)
