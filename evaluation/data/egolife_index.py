"""Frozen, QA-independent EgoLife media inventory. No model or video downloads."""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import subprocess

from evaluation.data.package import digest

NAME = re.compile(r'^DAY([1-7])_(A1_JAKE)_(\d{2})(\d{2})(\d{2})(\d{2})\.mp4$')
SCHEMA = 'egolife_media_index_v1'
RESOLUTION_SCHEMA = 'egolife_overlap_resolutions_v1'
OVERLAP_TOLERANCE = 0.1  # seconds; tiny encoder overhang only, never large overlap
FLOAT_TOLERANCE = 1e-9


def parse_path(relative):
    p = Path(relative)
    match = NAME.fullmatch(p.name)
    if not match or p.is_absolute() or len(p.parts) != 3:
        raise ValueError(f'Unexpected EgoLife path: {relative}')
    day, participant, hh, mm, ss, cc = match.groups()
    day, hh, mm, ss, cc = map(int, (day, hh, mm, ss, cc))
    if p.parts[:2] != (participant, f'DAY{day}') or hh > 23 or mm > 59 or ss > 59:
        raise ValueError(f'Invalid EgoLife clock/directory: {relative}')
    return day, (day-1)*86400 + hh*3600 + mm*60 + ss + cc/100


def probe(path):
    result = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=duration,start_time,time_base,avg_frame_rate,width,height',
        '-of', 'json', str(path)], check=True, capture_output=True, text=True)
    streams = json.loads(result.stdout)['streams']
    if not streams:
        raise ValueError('No video stream')
    s = streams[0]
    duration = float(s['duration'])
    start = float(s.get('start_time', 0))
    if not math.isfinite(duration) or duration <= 0 or not math.isfinite(start):
        raise ValueError('Invalid video stream duration/start time')
    return {'duration_sec': duration, 'pts_origin_sec': start,
            'time_base': s['time_base'], 'avg_frame_rate': s['avg_frame_rate'],
            'width': int(s['width']), 'height': int(s['height'])}


def audit_intervals(rows):
    """Return every temporal conflict in one pass instead of failing at the first."""
    gaps, overlaps, large = [], [], []
    coverage_end = None
    active = []
    for row in rows:
        if coverage_end is not None and row['start_sec'] > coverage_end:
            gaps.append({'start_sec': coverage_end, 'end_sec': row['start_sec']})
        coverage_end = row['end_sec'] if coverage_end is None else max(coverage_end, row['end_sec'])
        active = [earlier for earlier in active
                  if earlier['end_sec'] > row['start_sec']]
        for earlier in active:
            overlap = min(earlier['end_sec'], row['end_sec'])-row['start_sec']
            entry = {'earlier': earlier['relative_path'], 'later': row['relative_path'],
                     'overlap_sec': overlap, 'earlier_start_sec': earlier['start_sec'],
                     'earlier_end_sec': earlier['end_sec'], 'later_start_sec': row['start_sec'],
                     'later_end_sec': row['end_sec']}
            if (row['start_sec'] <= earlier['start_sec']
                    or overlap > OVERLAP_TOLERANCE + FLOAT_TOLERANCE):
                large.append(entry)
            else:
                overlaps.append(entry)
        active.append(row)
    return gaps, overlaps, large


def intervals(rows):
    gaps, overlaps, large = audit_intervals(rows)
    if large:
        first = large[0]
        raise ValueError(f'{len(large)} large/duplicate overlap(s); first: '
                         f'{first["earlier"]} -> {first["later"]}')
    return gaps, overlaps


def apply_overlap_resolutions(rows, path):
    """Remove only explicitly audited duplicate files; never mutate source media."""
    if path is None:
        return rows, [], None
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('schema') != RESOLUTION_SCHEMA or not isinstance(data.get('resolutions'), list):
        raise ValueError('Unsupported overlap-resolution schema')
    by_path = {row['relative_path']: row for row in rows}
    excluded, applied = set(), []
    for item in data['resolutions']:
        if set(item) != {'canonical_relative_path', 'excluded_relative_path', 'reason', 'evidence'}:
            raise ValueError('Invalid overlap-resolution fields')
        canonical = item['canonical_relative_path']
        duplicate = item['excluded_relative_path']
        if (not isinstance(canonical, str) or not isinstance(duplicate, str)
                or canonical == duplicate or canonical not in by_path or duplicate not in by_path
                or duplicate in excluded or not isinstance(item['reason'], str)
                or not item['reason'].strip() or not isinstance(item['evidence'], dict)):
            raise ValueError('Invalid or unresolved overlap-resolution entry')
        keep, drop = by_path[canonical], by_path[duplicate]
        overlap = min(keep['end_sec'], drop['end_sec'])-max(keep['start_sec'], drop['start_sec'])
        if overlap <= OVERLAP_TOLERANCE or keep['duration_sec'] < drop['duration_sec']:
            raise ValueError('Overlap resolution must retain an overlapping, non-shorter canonical file')
        excluded.add(duplicate)
        applied.append({**item, 'overlap_sec': overlap})
    return [row for row in rows if row['relative_path'] not in excluded], applied, digest(path)


def build_index(root, output, expected_paths=None, overlap_resolutions=None, probe_fn=probe):
    root, output = Path(root).resolve(), Path(output)
    report_path = output.with_suffix('.report.json')
    if output.exists() or report_path.exists():
        raise ValueError('Index or report output exists; choose a new path or preserve/move the stale artifact')
    for day in range(1, 8):
        if not (root/'A1_JAKE'/f'DAY{day}').is_dir():
            raise ValueError(f'Missing DAY{day} directory')
    rows, errors = [], []
    paths = sorted((root/'A1_JAKE').rglob('*.mp4'))
    for n, path in enumerate(paths, 1):
        relative = path.relative_to(root).as_posix()
        try:
            if not path.resolve().is_relative_to(root):
                raise ValueError('Path escapes root')
            day, start = parse_path(relative)
            info = probe_fn(path)
            if (not math.isfinite(info['duration_sec']) or info['duration_sec'] <= 0
                    or not math.isfinite(info['pts_origin_sec'])
                    or start + info['duration_sec'] > 7*86400):
                raise ValueError('Invalid segment timing or beyond seven-day horizon')
            stat = path.stat()
            rows.append({'relative_path': relative, 'day': day, 'start_sec': start,
                         'end_sec': start+info['duration_sec'], 'size': stat.st_size,
                         'mtime_ns': stat.st_mtime_ns, **info})
        except Exception as exc:
            errors.append({'relative_path': relative, 'error': f'{type(exc).__name__}: {exc}'})
        if n % 250 == 0:
            print(f'Probed {n}/{len(paths)} files', flush=True)
    rows.sort(key=lambda r: (r['start_sec'], r['relative_path']))
    try:
        rows, applied_resolutions, resolution_sha256 = apply_overlap_resolutions(
            rows, overlap_resolutions)
    except Exception as exc:
        applied_resolutions, resolution_sha256 = [], None
        errors.append({'error': f'{type(exc).__name__}: {exc}'})
    expected = None
    if expected_paths is not None:
        expected_list = json.loads(Path(expected_paths).read_text())
        if not isinstance(expected_list, list) or not all(isinstance(p, str) for p in expected_list):
            raise ValueError('Expected inventory must be a JSON list of relative path strings')
        expected = set(expected_list)
        for p in expected:
            parse_path(p)
        if not expected:
            raise ValueError('Expected inventory is empty')
    actual = {p.relative_to(root).as_posix() for p in paths}
    missing = sorted(expected-actual) if expected is not None else []
    unexpected = sorted(actual-expected) if expected is not None else []
    gaps, overlaps, large_overlaps = audit_intervals(rows)
    if large_overlaps:
        errors.append({'error': f'{len(large_overlaps)} unresolved large/duplicate overlap(s); '
                                'see report.large_overlaps'})
    day_counts = {str(d): sum(r['day'] == d for r in rows) for d in range(1, 8)}
    if any(n == 0 for n in day_counts.values()):
        errors.append({'error': 'At least one day contains no readable MP4'})
    report = {'file_count': len(paths), 'indexed_count': len(rows), 'day_counts': day_counts,
              'errors': errors, 'missing_expected': missing, 'unexpected_files': unexpected,
              'applied_overlap_resolutions': applied_resolutions,
              'inventory_completeness': 'matched_expected_paths' if expected is not None else 'not_verified_against_hf',
              'gaps': gaps, 'small_overlaps': overlaps, 'large_overlaps': large_overlaps,
              'gap_note': 'Time gaps are not classified as recording gaps versus missing downloads.',
              'decode_verified': False}
    output.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
    if errors or missing or unexpected:
        raise ValueError(f'Index rejected; see {report_path}')
    payload = {'schema': SCHEMA, 'participant': 'A1_JAKE', 'time_origin': 'DAY1_00:00:00',
               'timeline_end_sec': 7*86400, 'overlap_policy': 'earlier_clip_trim_at_next_start',
               'overlap_tolerance_sec': OVERLAP_TOLERANCE, 'segments': rows,
               'expected_paths_sha256': digest(Path(expected_paths)) if expected_paths else None,
               'overlap_resolutions_sha256': resolution_sha256,
               'report': report}
    with output.open('x', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)
    return report


@dataclass(frozen=True)
class Segment:
    path: Path
    start_sec: float
    end_sec: float
    effective_end_sec: float
    duration_sec: float
    pts_origin_sec: float
    size: int
    mtime_ns: int


@dataclass(frozen=True)
class SegmentedVideo:
    root: Path
    index_path: Path
    index_sha256: str
    segments: tuple
    timeline_end_sec: float


def load_index(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    data = json.loads(path.read_text())
    if (data['schema'] != SCHEMA or data['participant'] != 'A1_JAKE'
            or data['time_origin'] != 'DAY1_00:00:00' or data['timeline_end_sec'] != 7*86400
            or data['overlap_policy'] != 'earlier_clip_trim_at_next_start'
            or data['overlap_tolerance_sec'] != OVERLAP_TOLERANCE):
        raise ValueError('Unsupported EgoLife index schema/policy')
    rows = data['segments']
    report = data['report']
    if report['errors'] or report['missing_expected'] or report['unexpected_files']:
        raise ValueError('Media index contains unresolved errors')
    if not rows or rows != sorted(rows, key=lambda r: (r['start_sec'], r['relative_path'])):
        raise ValueError('Empty or unsorted media index')
    for row in rows:
        day, start = parse_path(row['relative_path'])
        values = [row[k] for k in ('start_sec', 'end_sec', 'duration_sec', 'pts_origin_sec')]
        if (not all(math.isfinite(v) for v in values) or row['duration_sec'] <= 0
                or day != row['day'] or start != row['start_sec']
                or not math.isclose(row['end_sec'], start+row['duration_sec'], abs_tol=1e-6)
                or row['end_sec'] > 7*86400):
            raise ValueError('Invalid segment timing')
        if not (root/row['relative_path']).resolve().is_relative_to(root):
            raise ValueError('Media path escapes root')
    if {r['day'] for r in rows} != set(range(1, 8)):
        raise ValueError('Index must include all seven days')
    intervals(rows)
    segments = tuple(Segment((root/r['relative_path']).resolve(), r['start_sec'], r['end_sec'],
        min(r['end_sec'], rows[i+1]['start_sec']) if i+1 < len(rows) else r['end_sec'],
        r['duration_sec'], r['pts_origin_sec'], r['size'], r['mtime_ns']) for i, r in enumerate(rows))
    return SegmentedVideo(root, path, digest(path), segments, data['timeline_end_sec']), report


def required_paths(tasks):
    paths = set()
    for task in tasks:
        source = task.video_path
        if isinstance(source, SegmentedVideo):
            paths.update(s.path for s in source.segments if s.start_sec <= task.query_time_sec)
        else:
            paths.add(source)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video-root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--expected-paths', help='Optional JSON list of HF-relative A1_JAKE MP4 paths')
    parser.add_argument('--overlap-resolutions', help='Audited duplicate-resolution JSON; source files remain untouched')
    args = parser.parse_args()
    report = build_index(args.video_root, args.output, args.expected_paths, args.overlap_resolutions)
    print(json.dumps({k: report[k] for k in ('indexed_count', 'day_counts', 'inventory_completeness')}))


if __name__ == '__main__':
    main()
