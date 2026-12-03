"""CPU coverage for StreamingVLM answer branches and checkpoint state."""
import ast
import copy
import importlib.util
import json
import random
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation.adapters.streaming_vlm.adapter import StreamingVLMAdapter
from evaluation.adapters.streaming_vlm.prompt import mcq, parse_option
from evaluation.adapters.streaming_vlm.settings import DEFAULTS as SDEFAULTS


def message(role, body):
    return [151644]+role+[198]+body+[151645,198]


class FakeEngine:
    def __init__(self):
        self.data = {'observed':[1], 'dialogue':[]}
        self.model = type('Model', (), {'named_modules': lambda self: []})()
    def export(self): return self.data
    def snapshot(self): return copy.deepcopy(self.data)
    def restore(self, s): self.data = s
    def answer(self,text):
        self.data['dialogue'].append(text)
        return 'A'
    def answer_options(self,text,count):
        return self.answer(text), {'answer_mode': 'option_logits'}
    def observe(self,frames,timestamps): self.data['observed'].extend(frames)


class NativeKVTests(unittest.TestCase):
    def test_packaged_kv_helpers_and_upstream_license(self):
        module_dir = Path(__file__).resolve().parents[1] / 'adapters' / 'streaming_vlm'
        provenance = json.loads((module_dir / 'upstream.json').read_text(encoding='utf-8'))
        helpers = ast.parse((module_dir / 'kv_management.py').read_text(encoding='utf-8'))
        functions = {node.name for node in helpers.body if isinstance(node, ast.FunctionDef)}
        self.assertTrue(
            {'prune_id_and_kv_cache', 'contiguous_id_and_kv', 'process_past_kv'} <= functions
        )
        self.assertTrue((module_dir / provenance['license']).is_file())


class BranchTests(unittest.TestCase):
    def setUp(self):
        self.a = object.__new__(StreamingVLMAdapter)
        self.a.engine = FakeEngine()
        self.a.config = copy.deepcopy(SDEFAULTS)
        self.a.observed_frames,self.a.padding_frames,self.a.last_timestamp=2,0,1.
        self.a._branch,self.a._history=False,[]
        self.a.torch=self.a.np=self.a.device=None
        self.options=[{'option_id':'o0','text':'Yes'},{'option_id':'o1','text':'No'}]
        self.rng = patch('evaluation.adapters.streaming_vlm.adapter.rng_state',return_value={'marker':1})
        self.restore = patch('evaluation.adapters.streaming_vlm.adapter.restore_rng')
        self.rng.start()
        self.restore_mock=self.restore.start()
        self.addCleanup(self.rng.stop)
        self.addCleanup(self.restore.stop)

    def test_r1_r2_continue_once_then_restore(self):
        old = copy.deepcopy(self.a.engine.data)
        with self.a.answer_context():
            self.a.answer_turn('R1?',self.options,[])
            history=[{'question':'R1?','options':self.options,'raw_output':'A'}]
            self.a.answer_turn('R2?',self.options,history)
            self.assertEqual(len(self.a.engine.data['dialogue']),2)
            self.assertNotIn('R1?',self.a.engine.data['dialogue'][1])
        self.assertEqual(self.a.engine.data,old)
        self.restore_mock.assert_called_once()

    def test_single_then_multi_does_not_retain_single_tokens(self):
        a = self.a
        before = copy.deepcopy(a.engine.data)
        with a.answer_context(): a.answer('SINGLE SECRET', self.options)
        self.assertEqual(a.engine.data, before)
        with a.answer_context():
            raw = a.answer_turn('R1?', self.options, []).raw_output
            a.answer_turn('R2?', self.options, [{'question':'R1?', 'options':self.options, 'raw_output':raw}])
            self.assertNotIn('SINGLE SECRET', str(a.engine.data))
            self.assertEqual(len(a.engine.data['dialogue']), 2)
        self.assertEqual(a.engine.data, before)
        self.assertEqual(self.restore_mock.call_count, 2)

    def test_exception_restores_tail_and_history(self):
        old=copy.deepcopy(self.a.engine.data)
        with self.assertRaises(RuntimeError):
            with self.a.answer_context():
                self.a.observe([9],[2.])
                self.a.answer_turn('R1?',self.options,[])
                raise RuntimeError('injected failure')
        self.assertEqual(self.a.engine.data,old)
        self.assertEqual((self.a.observed_frames,self.a.padding_frames,self.a.last_timestamp),(2,0,1.))
        self.assertFalse(self.a._branch)

    def test_debug_branch_reports_restored_state_counters(self):
        self.a.config['debug_generation'] = True
        before = copy.deepcopy(self.a.engine.data)
        with patch('evaluation.adapters.streaming_vlm.diagnostics.emit') as emit:
            with self.a.answer_context():
                self.a.answer_turn('R1?', self.options, [])
        events = {call.args[0]: call.kwargs for call in emit.call_args_list}
        self.assertEqual(events['branch_restored'], events['branch_before'])
        self.assertEqual(events['qa_decoded']['raw_output'], 'A')
        self.assertEqual(self.a.engine.data, before)

    def test_outside_branch_rejected(self):
        with self.assertRaises(ValueError): self.a.answer_turn('R1?',self.options,[])
        with self.assertRaises(ValueError): self.a.observe([9],[2.])

    def test_four_frame_chunk_and_three_frame_tail(self):
        self.a.config['video_input']['fps']=4
        with self.assertRaises(ValueError):self.a.observe([1,2],[2.,2.25])
        original=copy.deepcopy(self.a.engine.data)
        with self.a.answer_context():
            self.a.observe([7,8,9],[2.,2.25,2.5])
            self.assertEqual(self.a.engine.data['observed'][-4:],[7,8,9,9])
            self.assertEqual(self.a.last_timestamp,2.5)
            self.assertEqual(self.a.padding_frames,1)
        self.assertEqual(self.a.engine.data,original)

    def test_mismatched_history_rejected(self):
        with self.a.answer_context():
            with self.assertRaises(ValueError): self.a.answer_turn('R2?',self.options,[{'raw_output':'Yes'}])

    def test_prompt_and_parser(self):
        self.assertIn('A. Yes',mcq('Question?',self.options))
        self.assertEqual(parse_option('A',self.options),'o0')
        self.assertIsNone(parse_option('C',self.options))
        self.assertIsNone(parse_option('A or B',self.options))


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('numpy'), 'requires CPU torch/numpy')
class CheckpointTests(unittest.TestCase):
    def setUp(self):
        import torch
        import numpy as np
        self.torch = torch
        self.a = object.__new__(StreamingVLMAdapter)
        self.a.torch,self.a.np,self.a.device = torch,np,torch.device('cpu')
        self.a.config = copy.deepcopy(SDEFAULTS)
        self.a.config['streaming']['window_size'] = 2
        self.a.model = types.SimpleNamespace(config=types.SimpleNamespace(num_hidden_layers=1,vision_start_token_id=151652))
        self.a._branch,self.a._history=False,[]
        self.a.observed_frames,self.a.padding_frames,self.a.last_timestamp=2,0,1.
        ids = message([19702,1467],[])+message([872],[151652,151656,151653])+message([77091],[42])
        n = len(ids)-1
        self.a.engine = FakeEngine()
        self.a.engine.data = {'ids':torch.tensor([ids]),'cache':{
            'key':[torch.zeros(1,1,n,2)],'value':[torch.ones(1,1,n,2)],'positions':[],'seen':n},
            'recent_video':[torch.zeros(2,3,4,4,dtype=torch.uint8)], 'recent_pixels':[torch.zeros(1,4)],
            'history':[{'role':'previous text','content':''}],
            'streaming_args':{'pos_mode':'shrink','all_text':False,'input_ids':torch.tensor([ids]),
                              'video_grid_thw':torch.tensor([[1,2,2]]),'second_per_grid_ts':None}, 'chunks':1,'last_commentary':'test',
            'commentary_tokens':1,'rope_deltas':None}
        nr = np.random.get_state()
        rng = {'python':random.getstate(),'numpy':[nr[0],nr[1].tolist(),*nr[2:]],
               'torch':torch.get_rng_state(),'cuda':torch.get_rng_state()}
        for p in [patch('evaluation.adapters.streaming_vlm.checkpoint.rng_state',return_value=rng),
                  patch('evaluation.adapters.streaming_vlm.checkpoint.restore_rng'),
                  patch.object(torch.cuda,'synchronize')]:
            p.start()
            self.addCleanup(p.stop)

    def test_tensor_state_roundtrip(self):
        from evaluation.adapters.streaming_vlm.checkpoint import save,load
        with tempfile.TemporaryDirectory() as d:
            expected = copy.deepcopy(self.a.engine.data)
            meta = save(self.a,d)
            self.a.engine.data['cache']['key'][0].fill_(99)
            load(self.a,d,meta)
            self.assertTrue(self.torch.equal(expected['cache']['key'][0],self.a.engine.data['cache']['key'][0]))
            self.assertTrue(self.torch.equal(expected['ids'],self.a.engine.data['ids']))

    def test_reject_branch_save_and_load(self):
        from evaluation.adapters.streaming_vlm.checkpoint import save,load,VERSION
        self.a._branch=True
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): save(self.a,d)
            with self.assertRaises(ValueError): load(self.a,d,{'version':VERSION,'file':'state.pt'})

    def test_invalid_grid_fails_before_install(self):
        from evaluation.adapters.streaming_vlm.checkpoint import save,load
        with tempfile.TemporaryDirectory() as d:
            meta=save(self.a,d)
            path=Path(d)/'state.pt'
            p=self.torch.load(path,weights_only=True)
            p['engine']['recent_video']=[]
            self.torch.save(p,path)
            before=self.a.engine.data
            with self.assertRaises(ValueError): load(self.a,d,meta)
            self.assertIs(self.a.engine.data,before)

    def test_config_mismatch_rejected(self):
        from evaluation.adapters.streaming_vlm.checkpoint import save,load
        with tempfile.TemporaryDirectory() as d:
            meta=save(self.a,d)
            self.a.config['streaming']['window_size']=3
            with self.assertRaises(ValueError): load(self.a,d,meta)

    def test_native_cumulative_cursor_is_not_reset_by_pruning(self):
        from evaluation.adapters.streaming_vlm.checkpoint import save,load
        self.a.engine.data['cache']['seen'] += 100
        with tempfile.TemporaryDirectory() as d:
            meta=save(self.a,d)
            load(self.a,d,meta)
            self.assertGreater(self.a.engine.data['cache']['seen'],self.a.engine.data['cache']['key'][0].shape[2])

    def test_checkpoint_uses_model_chunk_size(self):
        from evaluation.adapters.streaming_vlm.checkpoint import save,load
        self.a.config['video_input']['fps']=4
        self.a.observed_frames=4
        self.a.engine.data['recent_video']=[self.torch.zeros(4,3,4,4)]
        self.a.engine.data['streaming_args']['video_grid_thw']=self.torch.tensor([[2,2,2]])
        with tempfile.TemporaryDirectory() as d:
            meta=save(self.a,d)
            load(self.a,d,meta)
            self.assertEqual(self.a.observed_frames,4)
