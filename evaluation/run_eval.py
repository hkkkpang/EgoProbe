"""python -m evaluation.run_eval --config PATH [--dry-run] [--resume]."""
import argparse
import json
from pathlib import Path

from evaluation.core.config import add_selection_arguments, apply_selection_overrides, load_config
from evaluation.data.tasks import prepare_tasks
from evaluation.core.runner import run
from evaluation.core.checkpoint import checkpoint_directory
from evaluation.data.egolife_index import required_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    add_selection_arguments(parser)
    parser.add_argument('--dry-run', action='store_true', help='Validate/select data and inspect paths; no model or decoding')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--execution-scope', help='Fixed stream ownership file; does not change checkpoint identity')
    parser.add_argument('--output-dir', help='Override output directory (relative to cwd)')
    parser.add_argument('--checkpoint-dir', help='Override checkpoint directory (relative to cwd)')
    parser.add_argument('--completion-report', help='Supervisor handshake after run returns; not a checkpoint')
    args = parser.parse_args()
    config = load_config(args.config)
    try:
        apply_selection_overrides(config, subset=args.subset, qa_format=args.qa_format)
    except ValueError as exc:
        parser.error(str(exc))
    if args.output_dir:
        config['output_dir'] = str(Path(args.output_dir).resolve())
    if args.checkpoint_dir:
        config['checkpoint_dir'] = str(Path(args.checkpoint_dir).resolve())
    if args.dry_run:
        if args.execution_scope:
            parser.error('Scoped execution requires run validation; do not combine with --dry-run')
        tasks, selection, manifest = prepare_tasks(config)
        unique_paths = required_paths(tasks)
        report = {'mode': 'dry_run_no_model_no_decode', 'schema_version': manifest['schema_version'],
                  'output_dir': config['output_dir'],
                  'checkpoint_dir': (str(checkpoint_directory(config['output_dir'], config.get('checkpoint_dir')))
                                     if config['output_dir'] and config['protocol']['mode'] != 'offline_prefix' else None),
                  'package_version': manifest['package_version'], 'selection': selection,
                  'videos_required': len(unique_paths), 'videos_present': sum(p.is_file() for p in unique_paths),
                  'missing_video_paths': [str(p) for p in sorted(unique_paths) if not p.is_file()],
                  'sample_ids': [t.sample_id for t in tasks],
                  'note': 'File existence is not decode/history readiness. No source annotations are sent to a model.'}
    else:
        report = run(config, resume=args.resume, execution_scope=args.execution_scope)
    if args.completion_report:
        destination = Path(args.completion_report)
        temporary = destination.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, ensure_ascii=False) + '\n')
        temporary.replace(destination)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if report.get('status') == 'stopped_on_failure':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
