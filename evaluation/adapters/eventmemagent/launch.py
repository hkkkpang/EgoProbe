"""Start local EventMemAgent services and run evaluation on one visible CUDA GPU."""

import argparse
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit

from evaluation.core.config import add_selection_arguments, apply_selection_overrides, load_config


ROOT = Path(__file__).resolve().parents[3]
HOST = '127.0.0.1'
CAPTION_GPU_FRACTION = 0.35
SERVICE_CONFIG = (
    ('ocr', 'ocr_api_url', '/ocr', 'DeepSeek-OCR-updated'),
    ('detection', 'detection_api_url', '/detect', 'grounding-dino-base'),
    ('caption', 'caption_api_base', '/v1', 'Qwen3-VL-4B-Instruct'),
)


@dataclass(frozen=True)
class Service:
    name: str
    port: int
    command: list[str]
    ready_path: str = '/health'
    caption_model: str | None = None


def local_port(url, field, path):
    parsed = urlsplit(url)
    suffix = parsed.path.rstrip('/') if path == '/v1' else parsed.path
    if (parsed.scheme != 'http' or parsed.hostname not in (HOST, 'localhost')
            or not parsed.port or suffix != path or parsed.fragment):
        raise ValueError(f'Set {field} to a local HTTP endpoint such as http://{HOST}:PORT{path}')
    return parsed.port


def build_services(settings, weights_dir):
    services = []
    for name, field, path, directory in SERVICE_CONFIG:
        revision = settings.get(f'{name}_revision')
        if not isinstance(revision, str) or not revision.strip():
            raise ValueError(f'Set model.eventmemagent.{name}_revision to the deployed revision')
        port = local_port(settings[field], field, path)
        weights = weights_dir / directory
        if not (weights / 'config.json').is_file():
            raise ValueError(f'Missing {name} checkpoint at {weights}; see the EventMemAgent README')
        listen = ['--host', HOST, '--port', str(port)]
        if name == 'ocr':
            command = [sys.executable, str(Path(__file__).with_name('ocr_service.py')),
                       '--model-path', str(weights), '--dtype', 'bfloat16', '--device', 'cuda']
        elif name == 'detection':
            command = [sys.executable, '-m', 'eventmemagent.services.detection_server',
                       '--model-path', str(weights), '--device', 'cuda']
        else:
            model = settings['caption_model']
            command = [sys.executable, '-m', 'vllm.entrypoints.openai.api_server',
                       '--model', str(weights), '--served-model-name', model,
                       '--tensor-parallel-size', '1', '--max-model-len', '98304',
                       '--gpu-memory-utilization', str(CAPTION_GPU_FRACTION),
                       '--max-num-seqs', '1', '--mm-processor-cache-gb', '0',
                       '--limit-mm-per-prompt', '{"image":64,"video":1}']
            services.append(Service(name, port, command + listen, '/v1/models', model))
            continue
        services.append(Service(name, port, command + listen))
    if len({service.port for service in services}) != len(services):
        raise ValueError('Choose a different port for each EventMemAgent service')
    return services


def check_ports(services):
    for service in services:
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                listener.bind((HOST, service.port))
            except OSError as exc:
                raise ValueError(f'{service.name} port {service.port} is unavailable: {exc}') from exc


def service_ready(service):
    connection = HTTPConnection(HOST, service.port, timeout=2)
    try:
        connection.request('GET', service.ready_path)
        response = connection.getresponse()
        if response.status != 200:
            return False
        data = json.load(response)
        if service.caption_model is not None:
            return any(row['id'] == service.caption_model for row in data['data'])
        return data['status'] == 'healthy'
    except (OSError, HTTPException, ValueError, KeyError, TypeError):
        return False
    finally:
        connection.close()


def wait_ready(service, check_children, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        check_children()
        if service_ready(service):
            check_children()
            return
        time.sleep(0.5)
    raise RuntimeError(f'{service.name} did not become ready within {timeout:g} seconds')


def stop_process(process, grace):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    # A service can leave workers in its process group after the parent exits.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=5)


def supervise(services, evaluation, upstream, logs, timeout):
    children = []
    received_signal = None

    def request_stop(signum, _frame):
        nonlocal received_signal
        if received_signal is None:
            received_signal = signum

    def check_children():
        if received_signal is not None:
            raise InterruptedError('Launch interrupted')
        for name, process in children:
            if name != 'evaluation' and (status := process.poll()) is not None:
                raise RuntimeError(f'{name} exited ({status}); see {logs / (name + ".log")}')

    previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for service in services:
            check_children()
            with (logs / f'{service.name}.log').open('wb') as log:
                process = subprocess.Popen(service.command, cwd=upstream, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                children.append((service.name, process))
            print(f'Waiting for {service.name} on port {service.port}', flush=True)
            wait_ready(service, check_children, timeout)
        check_children()
        print('Services are ready. Starting evaluation.', flush=True)
        evaluator = subprocess.Popen(evaluation, cwd=ROOT, start_new_session=True)
        children.append(('evaluation', evaluator))
        while (status := evaluator.poll()) is None:
            check_children()
            time.sleep(0.2)
        return status if status >= 0 else 128 - status
    except InterruptedError:
        if received_signal is None:
            raise
        return 128 + received_signal
    finally:
        try:
            for name, process in reversed(children):
                try:
                    stop_process(process, grace=30 if name == 'evaluation' else 10)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    print(f'Could not stop {name}: {exc}', file=sys.stderr)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'evaluation/configs/eventmemagent.json',
                        help='Evaluation config (default: evaluation/configs/eventmemagent.json)')
    add_selection_arguments(parser)
    parser.add_argument('--output-dir', type=Path, help='Override the evaluation output directory')
    parser.add_argument('--weights-dir', type=Path,
                        help='Directory containing the three service checkpoints; defaults to the policy checkpoint parent')
    parser.add_argument('--startup-timeout', type=float, default=900, help='Seconds to wait per service (default: 900)')
    parser.add_argument('--resume', action='store_true', help='Resume an existing evaluation run')
    args = parser.parse_args(argv)
    try:
        if not math.isfinite(args.startup_timeout) or args.startup_timeout <= 0:
            raise ValueError('--startup-timeout must be a positive number')
        config_path = args.config.expanduser().resolve()
        config = load_config(config_path)
        apply_selection_overrides(config, subset=args.subset, qa_format=args.qa_format)
        model = config['model']
        if model['adapter'] != 'eventmemagent':
            raise ValueError('Select an EventMemAgent configuration')
        settings = model['eventmemagent']
        if settings['tensor_parallel_size'] != 1 or settings['gpu_memory_utilization'] + CAPTION_GPU_FRACTION >= 1:
            raise ValueError('Use tensor_parallel_size=1 and leave space for the caption service on the same GPU')
        for key in ('upstream_path', 'checkpoint_path', 'embedding_checkpoint_path'):
            if not model[key] or not Path(model[key]).is_dir():
                raise ValueError(f'Set model.{key} to an existing directory')
        output_dir = args.output_dir.expanduser().resolve() if args.output_dir else config['output_dir']
        if not output_dir:
            raise ValueError('Set output_dir in the evaluation configuration')
        output = Path(output_dir)
        if args.resume and not (output / 'run_manifest.json').is_file():
            raise ValueError(f'No run to resume at {output}')
        if not args.resume and output.exists():
            raise ValueError(f'{output} already exists; use --resume or choose a fresh output_dir')
        weights = args.weights_dir.expanduser().resolve() if args.weights_dir else Path(model['checkpoint_path']).parent
        services = build_services(settings, weights)
        check_ports(services)
        subprocess.run([sys.executable, '-c', 'import sys, torch; '
                        'sys.exit(0 if torch.cuda.device_count() == 1 else "Expose exactly one CUDA GPU")'], check=True)

        log_root = output.with_name(f'{output.name}_services')
        log_root.mkdir(parents=True, exist_ok=True)
        logs = Path(tempfile.mkdtemp(prefix='attempt-', dir=log_root))
        print(f'Service logs: {logs}', flush=True)
        evaluation = [sys.executable, '-u', '-m', 'evaluation.run_eval', '--config', str(config_path)]
        if args.subset is not None:
            evaluation.extend(['--subset', args.subset])
        if args.qa_format is not None:
            evaluation.extend(['--qa-format', args.qa_format])
        if args.output_dir is not None:
            evaluation.extend(['--output-dir', str(output)])
        if args.resume:
            evaluation.append('--resume')
        return supervise(services, evaluation, Path(model['upstream_path']), logs, args.startup_timeout)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f'EventMemAgent launch failed: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
