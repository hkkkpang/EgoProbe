"""Public CLI and adapter lookup remain stable after module relocation."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evaluation.adapters.factory import adapter_class
from evaluation.core.config import load_config
from evaluation.adapters.streaming_vlm.adapter import StreamingVLMAdapter
from evaluation.tests.test_multi_turn import multi_package


class EntrypointTests(unittest.TestCase):
    def test_public_commands_need_no_model_for_help(self):
        for module in ('run_eval', 'score_results', 'data.egolife_index', 'data.validate_package',
                       'adapters.gpt', 'adapters.gemini', 'adapters.eventmemagent.launch'):
            with self.subTest(module=module):
                result = subprocess.run(
                    [sys.executable, '-m', 'evaluation.'+module, '--help'],
                    cwd=Path(__file__).resolve().parents[2],
                    capture_output=True, text=True, timeout=20)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('usage:', result.stdout)

    def test_presets_load_registered_adapters(self):
        config_dir = Path(__file__).resolve().parents[1] / 'configs'
        presets = sorted(path for path in config_dir.glob('*.json')
                         if path.name not in {'gpt.json', 'gemini.json'})
        self.assertTrue(presets)
        for path in presets:
            with self.subTest(config=path):
                config = load_config(path)
                self.assertEqual(config['selection']['source'], 'all')
                self.assertEqual(set(config['media_roots']), {'qaego4d_video', 'egolife_video'})
                self.assertTrue(adapter_class(config['model']['adapter']).supports_multi_turn)

    def test_run_eval_cli_selects_echo_dialogues(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dialogue, _ = multi_package(root)
            config = root / 'config.json'
            original = json.dumps({'package_path': 'multi', 'output_dir': 'run',
                                   'selection': {'subset': 'clean', 'qa_format': 'single_turn'}})
            config.write_text(original)
            command = [sys.executable, '-m', 'evaluation.run_eval', '--config', str(config), '--dry-run']
            result = subprocess.run([*command, '--subset', 'echo', '--qa-format', 'multi_turn'],
                                    capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)['sample_ids'], [dialogue['sample_id']])
            self.assertEqual(config.read_text(), original)

            result = subprocess.run([*command, '--subset', 'base', '--qa-format', 'multi_turn'],
                                    capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn('Base contains only single-turn tasks', result.stderr)

    def test_adapter_factory(self):
        self.assertIs(adapter_class('streaming_vlm'), StreamingVLMAdapter)
        with self.assertRaisesRegex(ValueError, 'Unsupported adapter'):
            adapter_class('unknown_model')
