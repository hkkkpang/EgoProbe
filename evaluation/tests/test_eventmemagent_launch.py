import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from evaluation.adapters.eventmemagent import launch
from evaluation.core.config import load_config


class LauncherTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.settings = load_config(launch.ROOT / 'evaluation/configs/eventmemagent.json')['model']['eventmemagent']

    def test_commands_follow_preset_and_service_urls(self):
        for _, _, _, directory in launch.SERVICE_CONFIG:
            path = self.root / directory
            path.mkdir()
            (path / 'config.json').write_text('{}')
        self.settings['ocr_api_url'] = 'http://localhost:18089/ocr'
        ocr, detection, caption = launch.build_services(self.settings, self.root)
        self.assertEqual([item.name for item in (ocr, detection, caption)], ['ocr', 'detection', 'caption'])
        self.assertEqual([item.port for item in (ocr, detection, caption)], [18089, 8090, 8000])
        self.assertTrue(ocr.command[1].endswith('/ocr_service.py'))
        self.assertIn('eventmemagent.services.detection_server', detection.command)
        self.assertIn(str(self.root / 'Qwen3-VL-4B-Instruct'), caption.command)
        self.assertEqual(caption.command[caption.command.index('--max-model-len') + 1], '98304')
        self.settings['ocr_api_url'] = 'http://remote.example:8089/ocr'
        with self.assertRaisesRegex(ValueError, 'local HTTP endpoint'):
            launch.build_services(self.settings, self.root)

    def test_caption_readiness_requires_expected_model(self):
        service = launch.Service('caption', 8000, [], '/v1/models', 'expected')
        response = io.BytesIO(b'{"data":[{"id":"other"}]}')
        response.status = 200
        with patch.object(launch, 'HTTPConnection') as connection:
            connection.return_value.getresponse.return_value = response
            self.assertFalse(launch.service_ready(service))
            connection.return_value.request.assert_called_once_with('GET', '/v1/models')
            response = io.BytesIO(b'{"data":[{"id":"expected"}]}')
            response.status = 200
            connection.return_value.getresponse.return_value = response
            self.assertTrue(launch.service_ready(service))

    def test_launcher_forwards_selection_and_output_overrides(self):
        config = json.loads((launch.ROOT / 'evaluation/configs/eventmemagent.json').read_text())
        for key in ('upstream_path', 'checkpoint_path', 'embedding_checkpoint_path'):
            config['model'][key] = str(self.root)
        config['output_dir'] = str(self.root / 'existing')
        Path(config['output_dir']).mkdir()
        config_path = self.root / 'config.json'
        config_path.write_text(json.dumps(config))
        output = (self.root / 'echo').resolve()
        with (patch.object(launch, 'build_services', return_value=[]),
              patch.object(launch, 'check_ports'), patch.object(launch.subprocess, 'run'),
              patch.object(launch, 'supervise', return_value=0) as supervise):
            self.assertEqual(launch.main(['--config', str(config_path), '--subset', 'echo',
                                          '--qa-format', 'multi_turn', '--output-dir', str(output)]), 0)
        _, evaluation, _, logs, _ = supervise.call_args.args
        self.assertEqual(evaluation, [sys.executable, '-u', '-m', 'evaluation.run_eval',
                                      '--config', str(config_path.resolve()), '--subset', 'echo',
                                      '--qa-format', 'multi_turn', '--output-dir', str(output)])
        self.assertEqual(logs.parent, output.with_name('echo_services'))

    def _run_supervisor(self, wait, exit_code=0):
        events = []
        processes = []
        popen = subprocess.Popen

        def start(command, **kwargs):
            process = popen(command, **kwargs)
            self.addCleanup(launch.stop_process, process, 0)
            processes.append(process)
            events.append(command[-1])
            return process

        def ready(service, check_children, _timeout):
            wait(service, check_children)
            events.append(f'{service.name} ready')

        services = [launch.Service(name, 8000 + i,
                                  [sys.executable, '-c', 'import time; time.sleep(20)', name])
                    for i, name in enumerate(('ocr', 'detection', 'caption'))]
        evaluation = [sys.executable, '-c', f'raise SystemExit({exit_code})', 'evaluation']
        with patch.object(launch.subprocess, 'Popen', side_effect=start), patch.object(launch, 'wait_ready', ready):
            try:
                result = launch.supervise(services, evaluation, self.root, self.root, 1)
            finally:
                self.assertTrue(processes)
                self.assertTrue(all(process.poll() is not None for process in processes))
        return result, events

    def test_starts_evaluation_after_readiness_and_returns_its_failure(self):
        result, events = self._run_supervisor(lambda service, check: check(), exit_code=7)
        self.assertEqual(result, 7)
        self.assertEqual(events, ['ocr', 'ocr ready', 'detection', 'detection ready', 'caption', 'caption ready', 'evaluation'])

    def test_startup_failure_cleans_up_services(self):
        def fail_on_detection(service, check):
            check()
            if service.name == 'detection':
                raise RuntimeError('detection failed')

        with self.assertRaisesRegex(RuntimeError, 'detection failed'):
            self._run_supervisor(fail_on_detection)

    def test_interrupt_cleans_up_services_and_preserves_exit_status(self):
        def interrupt(_service, check):
            os.kill(os.getpid(), signal.SIGINT)
            check()

        result, events = self._run_supervisor(interrupt)
        self.assertEqual(result, 130)
        self.assertEqual(events, ['ocr'])
