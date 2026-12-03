"""Command-line workflow shared by the GPT and Gemini evaluators."""
import argparse
import json

from .config import load
from .state import Store
from . import runner


def main(model_name, expected_provider):
    adapter = model_name.lower()
    p = argparse.ArgumentParser(
        prog=f'python -m evaluation.adapters.{adapter}',
        description=f'Run the {model_name} evaluation.',
    )
    p.add_argument('action', choices=('prepare', 'estimate', 'status', 'run', 'resume', 'retry', 'score'))
    p.add_argument('--config', required=True)
    p.add_argument('--allow-api', action='store_true', help='Explicitly authorize remote data transfer/API access')
    p.add_argument('--request-id')
    p.add_argument('--acknowledge-duplicate-risk', action='store_true')
    args = p.parse_args()
    c = load(args.config)
    if c['model']['provider'] != expected_provider:
        p.error(f'Expected model.provider={expected_provider!r} for the {adapter} evaluator')
    network = args.action in ('run', 'resume')
    if network and not args.allow_api:
        p.error('Network operations require --allow-api; confirm dataset upload permission first')
    with Store(c['output_dir']) as s:
        if args.action == 'prepare':
            result = runner.prepare(s, c)
        else:
            runner.check(s, c)
            provider = None
            if network:
                from .providers import connect
                provider = connect(c)
                runner.record_runtime(s, c)
            if args.action == 'estimate':
                result = runner.estimate(s, c)
            elif args.action == 'status':
                result = runner.report(s)
            elif args.action == 'score':
                runner.export(s, c)
                from evaluation.score_results import score_run
                result = score_run(c['output_dir'])
            elif args.action == 'retry':
                if not args.request_id:
                    p.error('retry requires --request-id')
                runner.retry(s, args.request_id, args.acknowledge_duplicate_risk)
                result = runner.export(s, c)
            else:
                result = runner.run_sync(s, c, provider)
        print(json.dumps(result, ensure_ascii=False, indent=2))
