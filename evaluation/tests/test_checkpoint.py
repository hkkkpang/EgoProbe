import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from dataclasses import replace

from evaluation.core.checkpoint import Checkpoints, CheckpointStop, CheckpointFailure, checkpoint_directory
from evaluation.core.config import validate_config
from evaluation.data.tasks import prepare_tasks
from evaluation.data.video_reader import sample_frames, iter_segmented_video
from evaluation.data.egolife_index import Segment, SegmentedVideo
from evaluation.core.records import Recorder, read_attempts
from evaluation.core.runner import execute_stream, run
from evaluation.tests.test_harness import make_package, RecordingAdapter, fake_media, make_streaming_config
from evaluation.tests.test_multi_turn import multi_package, DialogueAdapter


class StateAdapter(RecordingAdapter):
    supports_checkpoint = True
    def save_checkpoint(self, directory):
        Path(directory, 'state.json').write_text(json.dumps(self.state))
        return {'version': 'fake-v1'}
    def load_checkpoint(self, directory, metadata):
        if metadata != {'version': 'fake-v1'}:
            raise ValueError('version')
        self.state = json.loads(Path(directory, 'state.json').read_text())
        self.events.append(('restore',))


class StateDialogueAdapter(DialogueAdapter):
    supports_checkpoint = True
    save_checkpoint = StateAdapter.save_checkpoint
    load_checkpoint = StateAdapter.load_checkpoint


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        make_package(self.root)
        self.config = make_streaming_config()
        self.config.update(package_path=str(self.root/'package'), output_dir=str(self.root/'run'))
        self.config['checkpoint'].update(enabled=True, interval_sec=100000)

    def stop_boundary(self, predicate):
        original = Checkpoints.boundary
        def boundary(manager, stream, adapter, state, frames, lookahead, force=False):
            if predicate(state):
                manager.request_stop()
            return original(manager, stream, adapter, state, frames, lookahead, force)
        return patch.object(Checkpoints, 'boundary', boundary)

    def run_quiet(self, adapter, resume=False):
        with contextlib.redirect_stdout(io.StringIO()):
            return run(self.config, resume=resume, adapter=adapter, media_factory=fake_media)

    def test_resume_inside_history_does_not_reset_or_reobserve_prefix(self):
        with self.stop_boundary(lambda s: s['count'] == 2):
            first = self.run_quiet(StateAdapter())
        self.assertEqual(first['status'], 'checkpoint_stopped')
        self.assertEqual(first['attempted'], 0)
        adapter = StateAdapter()
        result = self.run_quiet(adapter, True)
        self.assertEqual(result['status'], 'completed')
        self.assertIn(('restore',), adapter.events)
        self.assertNotIn(('reset',), adapter.events)
        self.assertEqual([e for e in adapter.events if e[0] == 'observe'], [('observe', [2.])])
        answer_event = next(e for e in adapter.events if e[0] == 'answer')
        self.assertEqual(answer_event[1], [0., 1., 2.])

    def test_longer_time_budget_restores_old_checkpoint(self):
        self.config['checkpoint']['stop_after_sec'] = 39600
        with self.stop_boundary(lambda s: s['count'] == 2):
            self.assertEqual(self.run_quiet(StateAdapter())['status'], 'checkpoint_stopped')
        path = Path(self.config['output_dir'])/'run_manifest.json'
        original = json.loads(path.read_text())
        self.config['checkpoint']['stop_after_sec'] = 84600
        adapter = StateAdapter()
        self.assertEqual(self.run_quiet(adapter, True)['status'], 'completed')
        self.assertIn(('restore',), adapter.events)
        self.assertNotIn(('reset',), adapter.events)
        self.assertEqual([e for e in adapter.events if e[0] == 'observe'], [('observe', [2.])])
        updated = json.loads(path.read_text())
        self.assertEqual(updated['identity'], original['identity'])
        self.assertEqual(updated['run_id'], original['run_id'])
        self.assertEqual(updated['execution_history'][-1]['stop_after_sec'], 84600)

    def test_separate_storage_resume_and_relocation(self):
        output = self.root/'runs/results/fake/run01'
        self.config['output_dir'] = str(output)
        with self.stop_boundary(lambda s: s['count'] == 2):
            self.run_quiet(StateAdapter())
        root = self.root/'runs/ckpt/fake/run01'
        self.assertTrue(list(root.rglob('complete.json')))
        self.assertFalse((output/'checkpoints').exists())
        manifest = json.loads((output/'run_manifest.json').read_text())
        self.assertEqual(manifest['storage']['checkpoint_dir'], str(root.resolve()))
        self.assertNotIn('checkpoint_dir', manifest['identity']['config'])
        moved = self.root/'relocated'
        root.rename(moved)
        self.config['checkpoint_dir'] = str(moved)
        adapter = StateAdapter()
        self.assertEqual(self.run_quiet(adapter, True)['status'], 'completed')
        self.assertIn(('restore',), adapter.events)
        self.assertEqual([e for e in adapter.events if e[0] == 'observe'], [('observe', [2.])])
        self.assertTrue((output/'predictions.jsonl').is_file())

    def test_checkpoint_path_layout_and_overlap(self):
        self.assertEqual(checkpoint_directory(self.root/'old_run'), self.root.resolve()/'old_run/checkpoints')
        output = self.root/'runs/results/fake/run01'
        self.assertEqual(checkpoint_directory(output), self.root.resolve()/'runs/ckpt/fake/run01')
        for explicit in (output, output.parent, output/'nested'):
            with self.assertRaisesRegex(ValueError, 'overlap'):
                checkpoint_directory(output, explicit)

    def test_new_run_refuses_existing_checkpoint_files(self):
        self.config['output_dir'] = str(self.root/'runs/results/fake/run01')
        root = self.root/'runs/ckpt/fake/run01'
        root.mkdir(parents=True)
        (root/'do_not_overwrite').write_text('existing state')
        with self.assertRaisesRegex(ValueError, 'not empty'):
            self.run_quiet(StateAdapter())
        self.assertFalse(Path(self.config['output_dir']).exists())

    def test_pending_odd_tail_roundtrip(self):
        with self.stop_boundary(lambda s: s['count'] == 3):
            self.run_quiet(StateAdapter())
        adapter = StateAdapter()
        self.run_quiet(adapter, True)
        self.assertEqual(adapter.state, [0., 1.])
        record = read_attempts(self.root/'run/predictions.jsonl')[0]
        self.assertEqual((record['observed_frames'], record['pending_frames']), (3, 1))

    def test_code_only_change_restores_existing_checkpoint(self):
        with self.stop_boundary(lambda s: s['count'] == 2):
            self.run_quiet(StateAdapter())
        manifest_path=self.root/'run/run_manifest.json'
        original=json.loads(manifest_path.read_text())
        adapter=StateAdapter()
        with patch('evaluation.core.runner.harness_inventory',return_value={'new_adapter.py':'changed'}):
            result=self.run_quiet(adapter,True)
        self.assertEqual(result['status'],'completed')
        self.assertIn(('restore',),adapter.events)
        self.assertEqual([e for e in adapter.events if e[0]=='observe'],[('observe',[2.])])
        current=json.loads(manifest_path.read_text())
        self.assertEqual(current['run_id'],original['run_id'])
        self.assertEqual(current['identity'],original['identity'])
        history = current['execution_history']
        self.assertEqual([entry['resume'] for entry in history], [False, True])
        self.assertNotEqual(history[0]['code_revision'], history[1]['code_revision'])

    def test_failed_answer_stops_and_whole_case_retries(self):
        with patch.object(StateAdapter, 'answer', side_effect=RuntimeError('GPU failure')):
            self.assertEqual(self.run_quiet(StateAdapter())['status'], 'stopped_on_failure')
        self.assertEqual(self.run_quiet(StateAdapter(), True)['status'], 'completed')
        self.assertEqual(len(read_attempts(self.root/'run/predictions.jsonl')), 2)

    def test_parse_error_continues_and_resume_skips_case(self):
        tasks, report, manifest = prepare_tasks(self.config)
        tasks.append(replace(tasks[0], sample_id='later', query_time_sec=2.9))
        with patch('evaluation.core.runner.prepare_tasks', return_value=(tasks, report, manifest)):
            with patch.object(StateAdapter, 'answer', side_effect=['invalid', 'A']):
                result = self.run_quiet(StateAdapter())
            self.assertEqual(result['status'], 'completed')
            rows = read_attempts(self.root/'run/predictions.jsonl')
            self.assertEqual([r['status'] for r in rows], ['parse_error', 'success'])
            self.assertEqual(self.run_quiet(StateAdapter(), True)['attempted'], 0)
            self.assertEqual(len(read_attempts(self.root/'run/predictions.jsonl')), 2)

    def test_multiturn_parse_error_final_at_either_round(self):
        from evaluation.score_results import score_records
        for outputs, ending in [(('invalid', 'A', 'A'), 'r1_parse_error'),
                                (('A', 'invalid', 'A', 'A'), 'r2_parse_error')]:
            with self.subTest(ending=ending):
                root = self.root/ending
                root.mkdir()
                q, annotation = multi_package(root)
                self.config.update(package_path=str(root/'multi'), output_dir=str(root/'run'))
                self.config['selection']['qa_format'] = 'multi_turn'
                tasks, report, manifest = prepare_tasks(self.config)
                tasks.append(replace(tasks[0], sample_id='later', query_time_sec=2.9))
                with patch('evaluation.core.runner.prepare_tasks', return_value=(tasks, report, manifest)):
                    result = self.run_quiet(StateDialogueAdapter(outputs))
                    self.assertEqual(result['status'], 'completed')
                    rows = read_attempts(root/'run/predictions.jsonl')
                    self.assertEqual([r['status'] for r in rows], ['parse_error', 'success'])
                    self.assertEqual(rows[0]['end_reason'], ending)
                    scores = score_records(rows, [annotation, {**annotation, 'sample_id': 'later'}],
                                           [t.sample_id for t in tasks], 'multi_turn')
                    self.assertEqual(scores['end_to_end_accuracy'], .5)
                    self.assertEqual(self.run_quiet(StateDialogueAdapter(), True)['attempted'], 0)

    def test_checkpoint_after_parse_error_resumes_next_query(self):
        tasks, report, manifest = prepare_tasks(self.config)
        tasks.append(replace(tasks[0], sample_id='later', query_time_sec=2.9))
        original = Checkpoints.boundary
        def stop_after_record(manager, *args, **kwargs):
            if manager.recorder.records:
                manager.request_stop()
            return original(manager, *args, **kwargs)
        with patch('evaluation.core.runner.prepare_tasks', return_value=(tasks, report, manifest)):
            with patch.object(Checkpoints, 'boundary', stop_after_record):
                self.assertEqual(self.run_quiet(StateAdapter('invalid'))['status'], 'checkpoint_stopped')
            adapter = StateAdapter('A')
            result = self.run_quiet(adapter, True)
            self.assertEqual(result['attempted'], 1)
            self.assertIn(('restore',), adapter.events)
            rows = read_attempts(self.root/'run/predictions.jsonl')
            self.assertEqual([r['status'] for r in rows], ['parse_error', 'success'])
            self.assertEqual([r['attempt'] for r in rows], [1, 1])

    def test_multi_round_restore_and_no_checkpoint_in_dialogue(self):
        # Build separate fixture directory to preserve original.
        other = self.root/'mt'; other.mkdir()
        multi_package(other)
        self.config['package_path'] = str(other/'multi')
        self.config['selection']['qa_format'] = 'multi_turn'
        with self.stop_boundary(lambda s: s['count'] == 2):
            self.run_quiet(StateDialogueAdapter())
        adapter = StateDialogueAdapter()
        self.run_quiet(adapter, True)
        self.assertEqual(adapter.dialogues[0][2], adapter.dialogues[1][2])
        self.assertEqual(adapter.dialogues[0][1], [])

    def test_corrupt_newest_falls_back_previous(self):
        self.config['checkpoint']['keep_last']=2
        with self.stop_boundary(lambda s: s['count'] == 2):
            self.run_quiet(StateAdapter())
        dirs = sorted((self.root/'run/checkpoints').glob('*/checkpoint_*'))
        (dirs[-1]/'frames.npz').write_bytes(b'broken')
        adapter = StateAdapter()
        self.run_quiet(adapter, True)
        self.assertEqual(next(e for e in adapter.events if e[0] == 'answer')[1], [0., 1., 2.])

    def test_keep_two_and_remove_after_completion(self):
        with self.stop_boundary(lambda s:s['count']==2):
            self.run_quiet(StateAdapter())
        dirs=list((self.root/'run/checkpoints').glob('*/checkpoint_*'))
        self.assertEqual(len(dirs),2)
        self.assertEqual(sorted(p.name for p in dirs),['checkpoint_00000001','checkpoint_00000002'])
        self.run_quiet(StateAdapter(),True)
        self.assertEqual(list((self.root/'run/checkpoints').glob('*/checkpoint_*')),[])
        self.assertTrue((self.root/'run/predictions.jsonl').is_file())

    def test_adapter_validation_failure_falls_back_and_resets(self):
        with self.stop_boundary(lambda s: s['count'] == 2):
            self.run_quiet(StateAdapter())
        original = StateAdapter.load_checkpoint
        def reject_latest(adapter, directory, metadata):
            if directory.parent.name == 'checkpoint_00000002':
                adapter.state = ['partially installed']
                raise ValueError('Invalid native state')
            return original(adapter, directory, metadata)
        adapter = StateAdapter()
        with patch.object(StateAdapter, 'load_checkpoint', reject_latest):
            self.assertEqual(self.run_quiet(adapter, True)['status'], 'completed')
        self.assertIn(('reset',), adapter.events)
        self.assertEqual(next(e for e in adapter.events if e[0] == 'answer')[1], [0., 1., 2.])

    def test_adapter_runtime_failure_does_not_fallback(self):
        with self.stop_boundary(lambda s: s['count'] == 2):
            self.run_quiet(StateAdapter())
        with patch.object(StateAdapter, 'load_checkpoint', side_effect=RuntimeError('CUDA out of memory')) as load:
            with self.assertRaisesRegex(RuntimeError, 'out of memory'):
                self.run_quiet(StateAdapter(), True)
        self.assertEqual(load.call_count, 1)

    def test_owned_incomplete_cleanup_preserves_unknown_and_foreign(self):
        with self.stop_boundary(lambda s: s['count'] == 2):
            self.run_quiet(StateAdapter())
        directory = next((self.root/'run/checkpoints').iterdir())
        owner = json.loads((directory/'checkpoint_00000002/owner.json').read_text())
        for name in ('owned', 'foreign', 'unknown'):
            path = directory/f'.incomplete-{name}'
            path.mkdir()
            (path/'large-partial-state').write_bytes(b'partial')
            if name != 'unknown':
                marker = dict(owner)
                if name == 'foreign': marker['run_id'] = 'other'
                (path/'owner.json').write_text(json.dumps(marker))
        self.run_quiet(StateAdapter(), True)
        self.assertFalse((directory/'.incomplete-owned').exists())
        self.assertTrue((directory/'.incomplete-foreign').exists())
        self.assertTrue((directory/'.incomplete-unknown').exists())

    def test_torn_journal_tail_backed_up_on_resume(self):
        self.run_quiet(StateAdapter())
        path = self.root/'run/predictions.jsonl'
        valid = path.read_bytes()
        original = valid+b'{"raw_output":"\xe4\xb8'
        path.write_bytes(original)
        self.run_quiet(StateAdapter(), True)
        self.assertEqual(path.read_bytes(), valid)
        backups = list(path.parent.glob('predictions.jsonl.torn-tail-*.bak'))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), original)

    def test_journal_complete_corrupt_line_and_middle_not_repaired(self):
        path = self.root/'journal.jsonl'
        for data in (b'{bad}\n', b'{bad}\n{}', b'{bad}'):
            path.write_bytes(data)
            with self.assertRaises(ValueError):
                read_attempts(path, repair_tail=data.endswith(b'}') and b'\n' in data)
            self.assertEqual(path.read_bytes(), data)
        self.assertEqual(list(self.root.glob('journal.jsonl.torn-tail-*.bak')), [])

    def test_complete_json_without_newline_is_preserved_on_append(self):
        recorder = Recorder(self.root/'journal_run', {}, {})
        record = {'sample_id': 'one', 'status': 'success'}
        recorder.save(record)
        path = recorder.output/'predictions.jsonl'
        path.write_bytes(path.read_bytes().rstrip(b'\n'))
        resumed = Recorder(recorder.output, {}, {}, resume=True)
        resumed.save({'sample_id': 'two', 'status': 'success'})
        self.assertEqual(len(read_attempts(path)), 2)

    def test_failed_new_save_keeps_previous(self):
        original=StateAdapter.save_checkpoint
        def fail_second(adapter,directory):
            if adapter.state:raise OSError('disk full')
            return original(adapter,directory)
        with patch.object(StateAdapter,'save_checkpoint',fail_second):
            with self.stop_boundary(lambda s:s['count']==2):
                with self.assertRaises(CheckpointFailure):self.run_quiet(StateAdapter())
        dirs=list((self.root/'run/checkpoints').glob('*/checkpoint_*'))
        self.assertEqual(len(dirs),1)
        self.assertEqual(dirs[0].name,'checkpoint_00000001')
        self.assertEqual(list((self.root/'run/checkpoints').glob('*/.incomplete-*')), [])
        self.assertEqual(self.run_quiet(StateAdapter(),True)['status'],'completed')

    def test_finished_stream_does_not_accumulate_before_next_stream(self):
        tasks,report,manifest=prepare_tasks(self.config)
        tasks=[replace(tasks[0],sample_id='first',stream_id='first'),
               replace(tasks[0],sample_id='second',stream_id='second')]
        original=Checkpoints.save
        def check(manager,stream,*args,**kwargs):
            if stream=='second':
                self.assertFalse(list(manager.directory('first').glob('checkpoint_*')))
            return original(manager,stream,*args,**kwargs)
        with patch('evaluation.core.runner.prepare_tasks',return_value=(tasks,report,manifest)):
            with patch.object(Checkpoints,'save',check):self.run_quiet(StateAdapter())
        self.assertEqual(list((self.root/'run/checkpoints').glob('*/checkpoint_*')),[])
        self.assertEqual(list((self.root/'run/checkpoints').iterdir()),[])

    def test_audit_retains_only_final_stream_final_snapshot(self):
        self.config['checkpoint']['keep_final_for_audit']=True
        tasks,report,manifest=prepare_tasks(self.config)
        tasks=[replace(tasks[0],sample_id='first',stream_id='first'),
               replace(tasks[0],sample_id='second',stream_id='second')]
        with patch('evaluation.core.runner.prepare_tasks',return_value=(tasks,report,manifest)):
            self.assertEqual(self.run_quiet(StateAdapter())['status'],'completed')
            dirs=list((self.root/'run/checkpoints').glob('*/checkpoint_*'))
            self.assertEqual(len(dirs),1)
            metadata=json.loads((dirs[0]/'metadata.json').read_text())
            self.assertEqual(metadata['stream_id'],'second')
            self.assertEqual(metadata['journal_count'],2)
            state=json.loads((dirs[0]/'runner_state.json').read_text())
            self.assertEqual(state['count'],3)
            self.assertEqual(self.run_quiet(StateAdapter(),True)['attempted'],0)
            self.assertTrue(dirs[0].is_dir())

    def test_audit_stop_then_resume_preserves_two_until_done(self):
        self.config['checkpoint']['keep_final_for_audit']=True
        with self.stop_boundary(lambda s:s['count']==2):self.run_quiet(StateAdapter())
        self.assertEqual(len(list((self.root/'run/checkpoints').glob('*/checkpoint_*'))),2)
        self.run_quiet(StateAdapter(),True)
        self.assertEqual(len(list((self.root/'run/checkpoints').glob('*/checkpoint_*'))),1)

    def test_audit_flag_validation(self):
        self.config['checkpoint']['keep_final_for_audit']='yes'
        with self.assertRaises(ValueError):validate_config(self.config)

    def test_stop_after_final_journal_cleans_finished_stream(self):
        original=Checkpoints.boundary
        def stop(manager,*args,**kwargs):
            if manager.recorder.records:manager.request_stop()
            return original(manager,*args,**kwargs)
        with patch.object(Checkpoints,'boundary',stop):
            result=self.run_quiet(StateAdapter())
        self.assertEqual(result['status'],'checkpoint_stopped')
        self.assertEqual(list((self.root/'run/checkpoints').iterdir()),[])

    def test_incomplete_snapshot_ignored_and_all_corrupt_fail(self):
        with self.stop_boundary(lambda s: s['count'] == 2):
            self.run_quiet(StateAdapter())
        dirs = sorted((self.root/'run/checkpoints').glob('*/checkpoint_*'))
        (dirs[0].parent/'.incomplete-test').mkdir()
        for d in dirs:
            (d/'metadata.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'No valid checkpoint'):
            self.run_quiet(StateAdapter(), True)

    def test_journal_ahead_of_checkpoint_skips_completed_answer(self):
        from evaluation.data.package import load_package, publish
        q,a,s,m = load_package(self.root/'package')
        laterq,latera = copy.deepcopy(q[0]),copy.deepcopy(a[0])
        laterq['sample_id'] = latera['sample_id'] = 'later'
        laterq['query_time_sec'] = 3.
        with contextlib.redirect_stdout(io.StringIO()):
            publish(self.root/'two', q+[laterq], a+[latera], s, m)
        self.config['package_path'] = str(self.root/'two')
        original = Checkpoints.boundary
        def kill_after_result(manager, *args, **kwargs):
            if manager.recorder.records:
                raise CheckpointStop()
            return original(manager, *args, **kwargs)
        with patch.object(Checkpoints, 'boundary', kill_after_result):
            self.run_quiet(StateAdapter())
        adapter = StateAdapter()
        self.run_quiet(adapter, True)
        self.assertEqual(len([e for e in adapter.events if e[0] == 'answer']), 1)
        self.assertEqual(len(read_attempts(self.root/'run/predictions.jsonl')), 2)

    def test_adapter_write_failure_preserves_previous_checkpoint(self):
        calls = []
        original = StateAdapter.save_checkpoint
        def failing(adapter, path):
            calls.append(1)
            if len(calls) > 1:
                raise OSError('disk full')
            return original(adapter, path)
        with patch.object(StateAdapter, 'save_checkpoint', failing), self.stop_boundary(lambda s: s['count'] == 2):
            with self.assertRaises(CheckpointFailure):
                self.run_quiet(StateAdapter())
        self.assertEqual(self.run_quiet(StateAdapter(), True)['status'], 'completed')

    def test_reader_sampling_cursor_preserves_grid_and_skips_old_segments(self):
        decoded = [(0.1,'a'),(.9,'b'),(1.1,'c'),(1.9,'d'),(2.2,'e')]
        full = list(sample_frames(iter(decoded), 3, 1))
        self.assertEqual(full[1:],list(sample_frames(iter(decoded),3,1,resume_after=.1)))
        segs=tuple(Segment(Path(str(i)),i*10,i*10+2,i*10+2,2,0,0,0) for i in range(3))
        source=SegmentedVideo(Path('.'),Path('index'),'hash',segs,30)
        opened=[]
        def decode(seg,end):
            opened.append(seg.start_sec)
            for t in (0.,.5,1.,1.5):
                if t<=end: yield t, str(t)
        chunks=list(iter_segmented_video(source,21,1,1,decode,resume_after=11.))
        self.assertEqual(opened,[10,20])
        self.assertEqual([c.timestamps[0] for c in chunks],[20.,21.])

    def test_unsupported_adapter_and_config_rejected(self):
        with self.assertRaisesRegex(ValueError,'does not support checkpoint'):
            self.run_quiet(RecordingAdapter())
        self.config['checkpoint']['keep_last']=0
        with self.assertRaises(ValueError): validate_config(self.config)

    def test_stop_request_during_r1_waits_until_complete_dialogue(self):
        other=self.root/'mt';other.mkdir();multi_package(other)
        self.config['package_path']=str(other/'multi')
        self.config['selection']['qa_format']='multi_turn'
        managers=[]
        initial=Checkpoints.__init__
        def capture(manager,*args,**kw):
            initial(manager,*args,**kw);managers.append(manager)
        original=StateDialogueAdapter.answer_turn
        def answer(adapter,*args,**kw):
            managers[-1].request_stop()
            return original(adapter,*args,**kw)
        with patch.object(Checkpoints,'__init__',capture),patch.object(StateDialogueAdapter,'answer_turn',answer):
            adapter=StateDialogueAdapter()
            result=self.run_quiet(adapter)
        self.assertEqual(result['status'],'checkpoint_stopped')
        self.assertEqual(len(adapter.dialogues),2)
        self.assertEqual(read_attempts(self.root/'run/predictions.jsonl')[0]['end_reason'],'r2_completed')

    def test_signal_handlers_restore_previous_handlers(self):
        import signal
        rec=Recorder(self.root/'journal',{'fixture':1},{})
        cp=Checkpoints(rec,self.config['checkpoint'])
        old=signal.getsignal(signal.SIGTERM)
        with cp.signals():
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM,None)
            self.assertTrue(cp.stopping())
        self.assertEqual(signal.getsignal(signal.SIGTERM),old)

    def test_time_budget_requests_stop_and_retention_keeps_two(self):
        rec=Recorder(self.root/'journal',{'fixture':1},{})
        config={**self.config['checkpoint'],'stop_after_sec':10}
        with patch('evaluation.core.checkpoint.time.monotonic',return_value=100):
            cp=Checkpoints(rec,config)
        with patch('evaluation.core.checkpoint.time.monotonic',return_value=111):
            self.assertTrue(cp.stopping())
        state={'timestamps':[], 'lookahead_timestamp':None}
        with contextlib.redirect_stdout(io.StringIO()):
            for i in range(4): cp.save('stream',StateAdapter(),state,[],None)
        complete=list(cp.directory('stream').glob('checkpoint_*'))
        self.assertEqual(len(complete),2)
        self.assertEqual(sorted(p.name for p in complete),['checkpoint_00000003','checkpoint_00000004'])

    def test_lookahead_roundtrip_not_exposed_before_query(self):
        from evaluation.data.package import load_package,publish
        q,a,s,m=load_package(self.root/'package')
        q[0]['query_time_sec']=.5
        laterq,latera=copy.deepcopy(q[0]),copy.deepcopy(a[0])
        laterq['sample_id']=latera['sample_id']='later';laterq['query_time_sec']=3.
        with contextlib.redirect_stdout(io.StringIO()):
            publish(self.root/'two',q+[laterq],a+[latera],s,m)
        self.config['package_path']=str(self.root/'two')
        with self.stop_boundary(lambda s:s['lookahead_timestamp']==1.):
            self.run_quiet(StateAdapter())
        adapter=StateAdapter();self.run_quiet(adapter,True)
        answers=[e for e in adapter.events if e[0]=='answer']
        self.assertEqual(answers[0][1],[0.])
        self.assertEqual(answers[1][1],[0.,1.,2.,3.])

    def test_checkpoint_cannot_answer_earlier_query(self):
        with self.stop_boundary(lambda s:s['count']==2):
            self.run_quiet(StateAdapter())
        # Directly test scheduler defence; ordinary run identity also prevents
        # changing task selection/config between jobs.
        from dataclasses import replace
        task=replace(prepare_tasks(self.config)[0][0],query_time_sec=.5)
        manifest=json.loads((self.root/'run/run_manifest.json').read_text())
        recorder=Recorder(self.root/'run',manifest['identity'],manifest['selection'],True)
        cp=Checkpoints(recorder,self.config['checkpoint'])
        adapter = StateAdapter()
        rows = list(execute_stream(adapter,[task],self.config['protocol'],fake_media,cp))
        self.assertEqual(rows[0]['last_observed_sec'], 0.)
        self.assertEqual(next(e for e in adapter.events if e[0] == 'answer')[1], [0.])


if __name__ == '__main__':
    unittest.main()
