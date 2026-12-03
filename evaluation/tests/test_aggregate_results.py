import contextlib
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from evaluation.data.package import load_package, publish, digest, turn
from evaluation.score_results import aggregate_runs, macro
from evaluation.core.config import DEFAULTS
from evaluation.core.records import signature
from evaluation.tests.test_harness import make_package


class AggregateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        make_package(self.root)
        qs, aa, ss, m = load_package(self.root/'package')
        self.ids = {'qaego4d': [qs[0]['sample_id']], 'egolife': []}
        stream = copy.deepcopy(ss[0])
        stream.update(stream_id='egolife:participant:A1_JAKE', source_dataset='egolife',
                      source_stream_id='A1_JAKE', coordinate_system='participant_global',
                      time_origin='DAY1_00:00:00', segments=[])
        for n in range(2):
            q,a = copy.deepcopy(qs[0]),copy.deepcopy(aa[0])
            sid = f'egolife:single_turn:test{n}'
            q.update(sample_id=sid,source_dataset='egolife',stream_id=stream['stream_id'],coordinate_system='participant_global')
            a['sample_id']=sid
            qs.append(q);aa.append(a);self.ids['egolife'].append(sid)
        with contextlib.redirect_stdout(io.StringIO()):
            publish(self.root/'merged',qs,aa,ss+[stream],m)
        self.runs={}
        for source in self.ids:
            path=self.root/source;path.mkdir();self.runs[source]=path
            c=copy.deepcopy(DEFAULTS);c['package_path']=str(self.root/'merged')
            c['selection'].update(source=source,subset='all')
            identity={'config':c,'selected_ids':self.ids[source], 'test_only':True,
                'package_manifest_sha256':digest(self.root/'merged/manifest.json'),
                'model_files':{'fake':'1'},'upstream_files':{},'harness_files':{},'prompt_version':'test'}
            manifest={'identity':identity,'run_id':signature(identity),'selection':{'excluded':[]},'runtime':{'gpu':'test'}}
            (path/'run_manifest.json').write_text(json.dumps(manifest))
            records=[{'sample_id':sid,'run_id':manifest['run_id'],'status':'success',
                      'raw_output':'A' if source=='qaego4d' else 'B',
                      'predicted_option_id':'o0' if source=='qaego4d' else 'o1'} for sid in self.ids[source]]
            (path/'predictions.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in records))

    def aggregate(self):
        return aggregate_runs(self.runs['qaego4d'],self.runs['egolife'])

    def mutate_identity(self, source, modify):
        p=self.runs[source];m=json.loads((p/'run_manifest.json').read_text())
        modify(m['identity']);m['run_id']=signature(m['identity'])
        (p/'run_manifest.json').write_text(json.dumps(m))
        records=[json.loads(x) for x in (p/'predictions.jsonl').read_text().splitlines()]
        for r in records:r['run_id']=m['run_id']
        (p/'predictions.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in records))

    def test_score_and_aggregate_subcommands(self):
        command = [sys.executable, '-B', '-m', 'evaluation.score_results']
        root = Path(__file__).resolve().parents[2]
        scored = subprocess.run(
            [*command, 'score', '--run-dir', str(self.runs['qaego4d'])],
            cwd=root, check=True, capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(json.loads(scored.stdout)['accuracy_over_selected'], 1.0)
        self.assertTrue((self.runs['qaego4d'] / 'scores.json').is_file())

        output = self.root / 'summary.json'
        subprocess.run(
            [*command, 'aggregate', '--qaego4d-run', str(self.runs['qaego4d']),
             '--egolife-run', str(self.runs['egolife']), '--output', str(output)],
            cwd=root, check=True, capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(json.loads(output.read_text()), self.aggregate())

    def test_micro_macro_and_original_files_untouched(self):
        stale=self.runs['egolife']/'scores.json';stale.write_text('{"old":true}')
        before={p:digest(p) for p in self.root.rglob('*') if p.is_file()}
        r=self.aggregate()
        self.assertEqual(r['micro']['accuracy_over_selected'],1/3)
        self.assertEqual(r['macro']['accuracy_over_selected'],.5)
        self.assertEqual(r['macro_by_subset']['clean']['accuracy_over_selected'],None)
        self.assertTrue(r['all_selected_executed_successfully'])
        self.assertEqual(before,{p:digest(p) for p in self.root.rglob('*') if p.is_file()})

    def test_checkpoint_schedule_and_gpu_may_differ(self):
        self.mutate_identity('egolife',lambda i:i['config']['checkpoint'].update(enabled=True,interval_sec=60))
        r=self.aggregate();self.assertEqual(r['micro']['selected_tasks'],3)

    def test_incompatible_models_protocols_and_format_rejected(self):
        original = json.loads((self.runs['egolife']/'run_manifest.json').read_text())['identity']
        cases = [lambda i: i['config']['model'].update(adapter='different_adapter'),
                 lambda i: i['config']['protocol'].update(sample_fps=.5),
                 lambda i: i['config']['selection'].update(qa_format='multi_turn')]
        for modify in cases:
            with self.subTest(modify=modify):
                self.mutate_identity('egolife',lambda i: (i.clear(), i.update(copy.deepcopy(original))))
                self.mutate_identity('egolife',modify)
                with self.assertRaisesRegex(ValueError,'Incompatible'):self.aggregate()

    def test_legacy_provenance_does_not_gate_scoring(self):
        path = self.runs['egolife']/'run_manifest.json'
        manifest = json.loads(path.read_text())
        manifest['identity'].update(package_manifest_sha256='old-package', model_files={'fake': 'old-model'})
        path.write_text(json.dumps(manifest))
        self.assertEqual(self.aggregate()['micro']['selected_tasks'], 3)

    def test_changing_journal_is_rejected(self):
        from evaluation.score_results import score_run
        def changing_score(path, *args, **kwargs):
            result = score_run(path, *args, **kwargs)
            with (path/'predictions.jsonl').open('a') as f:
                f.write((path/'predictions.jsonl').read_text().splitlines()[0]+'\n')
            return result
        with patch('evaluation.score_results.score_run', side_effect=changing_score):
            with self.assertRaisesRegex(ValueError,'changed during aggregation'):
                self.aggregate()

    def test_failed_and_unrun_remain_in_denominator(self):
        p=self.runs['egolife']/'predictions.jsonl'
        r=json.loads(p.read_text().splitlines()[0]);r.update(status='inference_error',raw_output=None,predicted_option_id=None)
        p.write_text(json.dumps(r)+'\n')
        result=self.aggregate()
        self.assertEqual(result['micro']['selected_tasks'],3)
        self.assertEqual(result['micro']['accuracy_over_selected'],1/3)
        self.assertFalse(result['all_selected_attempted'])
        self.assertFalse(result['all_selected_executed_successfully'])
        self.assertEqual(result['micro']['status_counts']['not_run'],1)

    def test_duplicate_source_and_selection_rejected(self):
        with self.assertRaises(ValueError):aggregate_runs(self.runs['qaego4d'],self.runs['qaego4d'])
        self.mutate_identity('egolife',lambda i:i['selected_ids'].append(i['selected_ids'][0]))
        with self.assertRaisesRegex(ValueError,'duplicate'):self.aggregate()

    def test_macro_null_is_explicit_not_zero(self):
        r=macro({'qaego4d':{'accuracy_over_selected':None},'egolife':{'accuracy_over_selected':.5}},'single_turn')
        self.assertEqual(r['accuracy_over_selected'],.5)
        self.assertEqual(r['accuracy_over_selected_sources'],['egolife'])

    def test_mixed_aggregation_has_no_cross_format_accuracy(self):
        self.test_multiturn_pooled_trigger_denominator()
        qs, _, _, _ = load_package(self.root/'multi')
        for source, path in self.runs.items():
            singles = [q for q in qs if q['source_dataset']==source and q['qa_format']=='single_turn']
            def modify(i):
                i['config']['selection']['qa_format'] = 'mixed'
                i['selected_ids'].extend(q['sample_id'] for q in singles)
            self.mutate_identity(source, modify)
            manifest = json.loads((path/'run_manifest.json').read_text())
            with (path/'predictions.jsonl').open('a') as f:
                for q in singles:
                    f.write(json.dumps({'sample_id':q['sample_id'], 'run_id':manifest['run_id'],
                        'qa_format':'single_turn', 'status':'success', 'predicted_option_id':'o0'})+'\n')
        result = self.aggregate()
        self.assertNotIn('accuracy_over_selected', result['micro'])
        self.assertEqual(result['micro']['by_format']['single_turn']['accuracy_over_selected'], 1.)
        self.assertEqual(result['micro']['by_format']['multi_turn']['end_to_end_accuracy'], 1/3)
        self.assertEqual(result['macro']['by_format']['single_turn']['accuracy_over_selected'], 1.)
        self.assertEqual(result['macro_by_subset']['multi_turn']['occurrence']['r2_conditional_accuracy'], .5)

    def test_multiturn_pooled_trigger_denominator(self):
        qs,aa,ss,m=load_package(self.root/'merged')
        newids={'qaego4d':[],'egolife':[]}
        for parent, annotation in list(zip(qs,aa)):
            q,a=copy.deepcopy(parent),copy.deepcopy(annotation)
            q.update(sample_id=parent['sample_id']+'_mt',parent_id=parent['sample_id'],qa_format='multi_turn')
            q['turns']=[turn('r1','Did I handle a cup?',['Yes','No']),{**parent['turns'][0],'turn_id':'r2'}]
            a.update(sample_id=q['sample_id'],answers=[{'turn_id':'r1','correct_option_id':'o0'},
                                                       {'turn_id':'r2','correct_option_id':'o0'}])
            a['option_annotations']=[{'turn_id':'r1','option_id':f'o{i}','role':'binary_response',
                'occurrence_ids':[],'attribution_status':'not_applicable'} for i in range(2)]+[
                {**x,'turn_id':'r2'} for x in annotation['option_annotations']]
            qs.append(q);aa.append(a);newids[q['source_dataset']].append(q['sample_id'])
        with contextlib.redirect_stdout(io.StringIO()):publish(self.root/'multi',qs,aa,ss,m)
        for source in self.runs:
            def modify(i):
                i['config']['package_path']=str(self.root/'multi')
                i['config']['selection']['qa_format']='multi_turn'
                i['package_manifest_sha256']=digest(self.root/'multi/manifest.json')
                i['selected_ids']=newids[source]
            self.mutate_identity(source,modify)
            path=self.runs[source];manifest=json.loads((path/'run_manifest.json').read_text())
            records=[]
            for j,sid in enumerate(newids[source]):
                no=source=='qaego4d'
                records.append({'sample_id':sid,'run_id':manifest['run_id'],'status':'success',
                    'end_reason':'r1_no' if no else 'r2_completed',
                    'turns':[{'turn_id':'r1','status':'success','predicted_option_id':'o1' if no else 'o0'},
                             {'turn_id':'r2','status':'not_asked' if no else 'success',
                              'predicted_option_id':None if no else f'o{j}'}]})
            (path/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        r=self.aggregate()
        self.assertEqual(r['micro']['end_to_end_accuracy'],1/3)
        self.assertEqual(r['micro']['r2_triggered'],2)
        self.assertEqual(r['micro']['r2_conditional_accuracy'],.5)
        self.assertEqual(r['macro']['r2_conditional_accuracy_sources'],['egolife'])


if __name__ == '__main__':
    unittest.main()
