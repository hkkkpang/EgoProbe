import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from evaluation.data.package import digest, load_package, publish
from evaluation.core.config import validate_config
from evaluation.data.tasks import prepare_tasks
from evaluation.data.egolife_index import audit_intervals, build_index, load_index, parse_path, Segment, SegmentedVideo
from evaluation.data.video_reader import iter_segmented_video, decode_segment
from evaluation.core.runner import execute_stream, run
from evaluation.core.records import read_attempts
from evaluation.score_results import score_run
from evaluation.tests.test_harness import fake_media, make_package, RecordingAdapter, make_streaming_config


class EgoLifeMediaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.index = self.root/'index.json'
        for day in range(1, 8):
            path = self.root/'A1_JAKE'/f'DAY{day}'/f'DAY{day}_A1_JAKE_00000000.mp4'
            path.parent.mkdir(parents=True)
            path.write_bytes(b'fixture, not video')

    def build(self, **kwargs):
        return build_index(self.root, self.index, probe_fn=lambda p: {
            'duration_sec': 2., 'pts_origin_sec': .1, 'time_base': '1/30',
            'avg_frame_rate': '30/1', 'width': 32, 'height': 32}, **kwargs)

    def package(self):
        make_package(self.root)
        q, a, s, m = load_package(self.root/'package')
        q[0].update(source_dataset='egolife', stream_id='egolife:participant:A1_JAKE',
                    coordinate_system='participant_global', query_time_sec=.5)
        s[0].update(source_dataset='egolife', stream_id=q[0]['stream_id'], source_stream_id='A1_JAKE',
                    coordinate_system='participant_global', time_origin='DAY1_00:00:00', segments=[])
        m['media_roots'] = {'egolife_video': str(self.root)}
        later_q, later_a = copy.deepcopy(q[0]), copy.deepcopy(a[0])
        later_q['sample_id'] = later_a['sample_id'] = 'egolife:single_turn:later'
        later_q['query_time_sec'] = 86400.5
        q.append(later_q); a.append(later_a)
        with contextlib.redirect_stdout(io.StringIO()):
            publish(self.root/'ego_package', q, a, s, m)
        config = make_streaming_config()
        config.update(package_path=str(self.root/'ego_package'), output_dir=str(self.root/'run'),
                      media_index_path=str(self.index))
        config['selection']['source'] = 'egolife'
        return config

    @staticmethod
    def decoder(segment, local_end):
        for t in (0., .25, .5, .75, 1., 1.25, 1.5, 1.75):
            if t <= local_end:
                yield t, f'{segment.start_sec}+{t}'

    def reader(self, source, query, fps, size):
        return iter_segmented_video(source, query, fps, size, self.decoder)

    def test_identity_flag_does_not_exclude_egolife(self):
        self.build()
        config = self.package()
        q, a, s, m = load_package(config['package_path'])
        a[0]['review']['quality_flags'].append('identity_grounding_required')
        with patch('evaluation.data.tasks.load_package', return_value=(q, a, s, m)):
            tasks, report, _ = prepare_tasks(config)
            self.assertEqual(len(tasks), 2)
            self.assertEqual(report['by_subset']['occurrence']['quality_flag_counts']['identity_grounding_required'], 1)
            self.assertFalse(hasattr(tasks[0], 'quality_flags'))
            a[0]['review']['quality_flags'].append('duplicate_option_text')
            tasks, report, _ = prepare_tasks(config)
            self.assertEqual(len(tasks), 1)
            self.assertEqual(len(report['excluded']), 1)
            a[0]['review']['quality_flags'].remove('duplicate_option_text')
            a[0]['review']['qa_status'] = 'rejected'
            tasks, report, _ = prepare_tasks(config)
            self.assertEqual(len(tasks), 1)
            self.assertEqual(report['excluded'][0]['reason'], 'review_rejected')

    def test_filename_clock_and_directory_checks(self):
        self.assertEqual(parse_path('A1_JAKE/DAY2/DAY2_A1_JAKE_11094208.mp4'), (2, 126582.08))
        for p in ('A1_JAKE/DAY1/DAY2_A1_JAKE_11000000.mp4',
                  'A1_JAKE/DAY1/DAY1_A1_JAKE_24600000.mp4', '../DAY1_A1_JAKE_11000000.mp4'):
            with self.assertRaises(ValueError):
                parse_path(p)

    def test_build_load_complete_index_without_claiming_hf_completeness(self):
        report = self.build()
        source, loaded = load_index(self.index, self.root)
        self.assertEqual(len(source.segments), 7)
        self.assertEqual(report['inventory_completeness'], 'not_verified_against_hf')
        self.assertEqual(len(loaded['gaps']), 6)
        self.assertFalse(loaded['decode_verified'])
        with self.assertRaisesRegex(ValueError, 'exists'):
            self.build()

    def test_expected_inventory_missing_and_probe_failure_fail_closed(self):
        expected = self.root/'expected.json'
        expected.write_text(json.dumps(['A1_JAKE/DAY1/DAY1_A1_JAKE_01000000.mp4']))
        with self.assertRaisesRegex(ValueError, 'Index rejected'):
            self.build(expected_paths=expected)
        self.assertFalse(self.index.exists())
        report = json.loads(self.index.with_suffix('.report.json').read_text())
        self.assertEqual(len(report['missing_expected']), 1)
        with self.assertRaisesRegex(ValueError, 'Index rejected'):
            build_index(self.root, self.root/'bad.json', probe_fn=lambda p: (_ for _ in ()).throw(ValueError('bad video')))

    def test_cross_day_sampling_no_gap_fill_and_partial_chunk(self):
        self.build(); source, _ = load_index(self.index, self.root)
        chunks = list(self.reader(source, 86400.5, 1, 2))
        self.assertEqual([t for c in chunks for t in c.timestamps], [0., 1., 86400.])
        self.assertEqual([len(c.frames) for c in chunks], [2, 1])
        gap = list(self.reader(source, 80000, 1, 2))
        self.assertEqual([t for c in gap for t in c.timestamps], [0., 1.])

    def test_small_overlap_trim_and_sampling_phase_persists(self):
        a = Segment(self.root/'a', .2, 1.24, 1.2, 1.04, 0, 0, 0)
        b = Segment(self.root/'b', 1.2, 2.24, 2.24, 1.04, 0, 0, 0)
        source = SegmentedVideo(self.root, self.index, 'test', (a, b), 604800)
        def decoder(seg, end):
            for t in (0., .5, 1.):
                if t <= end: yield t, 'frame'
        rows = list(iter_segmented_video(source, 2.3, 1, 2, decoder))
        times = [t for c in rows for t in c.timestamps]
        self.assertEqual(times, [.2, 1.2, 2.2])

    def test_overlap_at_tolerance_survives_float_roundoff(self):
        rows = [
            {'relative_path': 'a.mp4', 'start_sec': 0., 'end_sec': 30.1},
            {'relative_path': 'b.mp4', 'start_sec': 30., 'end_sec': 60.},
        ]
        from evaluation.data.egolife_index import intervals
        gaps, overlaps = intervals(rows)
        self.assertEqual(gaps, [])
        self.assertAlmostEqual(overlaps[0]['overlap_sec'], .1)
        rows[0]['end_sec'] = 30.10001
        with self.assertRaisesRegex(ValueError, 'overlap'):
            intervals(rows)

    def test_interval_audit_reports_all_large_overlaps(self):
        rows = [
            {'relative_path': 'long.mp4', 'start_sec': 0., 'end_sec': 10.},
            {'relative_path': 'nested-a.mp4', 'start_sec': 1., 'end_sec': 3.},
            {'relative_path': 'nested-b.mp4', 'start_sec': 4., 'end_sec': 6.},
            {'relative_path': 'later.mp4', 'start_sec': 12., 'end_sec': 13.},
        ]
        gaps, small, large = audit_intervals(rows)
        self.assertEqual(small, [])
        self.assertEqual(len(large), 2)
        self.assertEqual({x['later'] for x in large}, {'nested-a.mp4', 'nested-b.mp4'})
        self.assertEqual(gaps, [{'start_sec': 10., 'end_sec': 12.}])

    def test_existing_report_fails_before_media_probe(self):
        self.index.with_suffix('.report.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'report output exists'):
            build_index(self.root, self.index,
                        probe_fn=lambda p: self.fail('probe must not run'))

    def test_explicit_overlap_resolution_keeps_longer_canonical_file(self):
        duplicate = self.root/'A1_JAKE/DAY1/DAY1_A1_JAKE_00000001.mp4'
        duplicate.write_bytes(b'duplicate fixture')
        resolution = self.root/'resolutions.json'
        resolution.write_text(json.dumps({
            'schema': 'egolife_overlap_resolutions_v1',
            'resolutions': [{
                'canonical_relative_path': 'A1_JAKE/DAY1/DAY1_A1_JAKE_00000000.mp4',
                'excluded_relative_path': 'A1_JAKE/DAY1/DAY1_A1_JAKE_00000001.mp4',
                'reason': 'fixture duplicate', 'evidence': {'test': True},
            }],
        }))
        report = build_index(self.root, self.index, overlap_resolutions=resolution,
            probe_fn=lambda p: {'duration_sec': 2. if p != duplicate else 1.5,
                'pts_origin_sec': .1, 'time_base': '1/30', 'avg_frame_rate': '30/1',
                'width': 32, 'height': 32})
        data = json.loads(self.index.read_text())
        self.assertEqual(report['file_count'], 8)
        self.assertEqual(report['indexed_count'], 7)
        self.assertEqual(len(report['applied_overlap_resolutions']), 1)
        self.assertNotIn(duplicate.relative_to(self.root).as_posix(),
                         {row['relative_path'] for row in data['segments']})
        self.assertEqual(data['overlap_resolutions_sha256'], digest(resolution))

    def test_future_frames_and_future_files_never_reach_model(self):
        self.build(); source, _ = load_index(self.index, self.root)
        called = []
        def decoder(seg, end):
            called.append(seg.start_sec)
            yield 0., 'past'
            yield 10., 'future'
        rows = list(iter_segmented_video(source, .5, 1, 2, decoder))
        self.assertEqual(called, [0.])
        self.assertEqual(rows[0].timestamps, [0.])

    def test_index_tampering_and_large_overlap_rejected(self):
        self.build()
        data = json.loads(self.index.read_text())
        data['segments'][0]['duration_sec'] = data['segments'][0]['end_sec'] = 86401
        self.index.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'overlap'):
            load_index(self.index, self.root)

    def test_egolife_full_index_replaces_empty_visualization_segments(self):
        self.build(); config = self.package()
        validate_config(config)
        tasks, report, _ = prepare_tasks(config)
        self.assertEqual(len(tasks), 2)
        self.assertEqual(report['segmented_media']['required_segments'], 2)
        self.assertEqual(report['segmented_media']['recorded_prefix_sec'], 2.5)
        self.assertIs(tasks[0].video_path, tasks[1].video_path)
        adapter = RecordingAdapter()
        rows = list(execute_stream(adapter, tasks, config['protocol'], self.reader))
        self.assertEqual([r['status'] for r in rows], ['success', 'success'])
        self.assertEqual(sum(e[0] == 'reset' for e in adapter.events), 1)
        self.assertEqual([e[1] for e in adapter.events if e[0] == 'answer'], [[0.], [0., 1., 86400.]])
        self.assertEqual(adapter.state, [0., 1.])

    def test_public_egolife_uses_stream_coordinate_system(self):
        self.build()
        config = self.package()
        questions, annotations, streams, _ = load_package(config['package_path'])
        for question, annotation in zip(questions, annotations):
            question.pop('coordinate_system')
            question['subset'] = annotation['context']['subset'] = 'echo'
        public_package = self.root / 'public_package'
        public_package.mkdir()
        for name, records in (('questions', questions), ('annotations', annotations), ('streams', streams)):
            (public_package / f'{name}.json').write_text(json.dumps(records), encoding='utf-8')
        config.update(package_path=str(public_package), media_roots={'egolife_video': str(self.root)})

        tasks, _, _ = prepare_tasks(config)
        self.assertEqual([task.query_time_sec for task in tasks], [0.5, 86400.5])

    def test_segmented_run_resume_after_index_report_change(self):
        self.build(); config = self.package()
        with contextlib.redirect_stdout(io.StringIO()):
            run(config, adapter=RecordingAdapter(), media_factory=self.reader)
            result = run(config, resume=True, adapter=RecordingAdapter(), media_factory=self.reader)
        self.assertEqual(result['attempted'], 0)
        manifest = json.loads((self.root/'run/run_manifest.json').read_text())
        self.assertEqual(len(manifest['identity']['media_inventory']), 2)
        self.assertIn('media_index_sha256', manifest['identity'])
        data = json.loads(self.index.read_text()); data['report']['gap_note'] += ' changed'
        self.index.write_text(json.dumps(data))
        with contextlib.redirect_stdout(io.StringIO()):
            result = run(config, resume=True, adapter=RecordingAdapter(), media_factory=self.reader)
        self.assertEqual(result['attempted'], 0)

    def test_combined_run_preserves_stream_history_and_scores_both_sources(self):
        self.build()
        config = self.package()
        qs, qa, qstreams, manifest = load_package(self.root/'package')
        es, ea, estreams, ego_manifest = load_package(config['package_path'])
        sid = qs[0]['sample_id']
        for row in [*es, *ea]:
            if row['sample_id'] == sid:
                row['sample_id'] = 'egolife:single_turn:initial'
        manifest['media_roots'].update(ego_manifest['media_roots'])
        package = self.root/'combined'
        with contextlib.redirect_stdout(io.StringIO()):
            publish(package, qs + es, qa + ea, qstreams + estreams, manifest)
        config['package_path'] = str(package)
        config['selection'].update(source='all', subset='all', qa_format='mixed')

        tasks, selection, _ = prepare_tasks(config)
        self.assertIsInstance(tasks[0].video_path, Path)
        self.assertEqual(selection['by_source']['qaego4d']['eligible_count'], 1)
        self.assertEqual(selection['by_source']['egolife']['eligible_count'], 2)
        self.assertEqual(selection['segmented_media']['query_min_sec'], .5)
        self.assertEqual(selection['segmented_media']['query_max_sec'], 86400.5)

        def reader(source, query, fps, size):
            read = self.reader if isinstance(source, SegmentedVideo) else fake_media
            yield from read(source, query, fps, size)

        adapter = RecordingAdapter()
        with contextlib.redirect_stdout(io.StringIO()):
            run(config, adapter=adapter, media_factory=reader)
            resumed = run(config, resume=True, adapter=RecordingAdapter(), media_factory=reader)
        self.assertEqual(resumed['attempted'], 0)
        self.assertEqual(sum(event[0] == 'reset' for event in adapter.events), 2)
        self.assertEqual([event[1] for event in adapter.events if event[0] == 'answer'],
                         [[0.], [0., 1., 86400.], [0., 1., 2.]])
        run_path = Path(config['output_dir'])
        identity = json.loads((run_path/'run_manifest.json').read_text())['identity']
        self.assertEqual(identity['media_index_sha256'], digest(self.index))
        scores = score_run(run_path, write=False)
        self.assertEqual(scores['selected_tasks'], 3)
        self.assertEqual(scores['by_source']['qaego4d']['selected_tasks'], 1)
        self.assertEqual(scores['by_source']['egolife']['selected_tasks'], 2)
        self.assertEqual(scores['macro']['by_format']['single_turn']['accuracy_over_selected'], 1.)
        self.assertTrue(scores['complete'])

    def test_missing_segment_is_error_not_silently_skipped(self):
        self.build(); config = self.package(); tasks, _, _ = prepare_tasks(config)
        def missing(*args):
            raise FileNotFoundError('missing MP4')
            yield
        rows = list(execute_stream(RecordingAdapter(), tasks, config['protocol'], missing))
        self.assertEqual([r['status'] for r in rows], ['media_error', 'media_error'])

    def test_pyav_interface_checks_pts_origin_eof_and_frozen_file(self):
        self.build(); source, _ = load_index(self.index, self.root)
        segment = source.segments[0]
        frames = [SimpleNamespace(pts=p, time_base=.1, to_ndarray=lambda **kw: 'rgb') for p in range(1, 21)]
        stream = SimpleNamespace(duration=20, time_base=.1, start_time=1, average_rate=10)
        container = SimpleNamespace(streams=SimpleNamespace(video=[stream]), decode=lambda s: iter(frames))
        av = SimpleNamespace(open=lambda path: contextlib.nullcontext(container))
        with patch.dict('sys.modules', {'av': av}):
            rows = list(decode_segment(segment, .5))
            self.assertEqual(rows[0][0], 0)
            self.assertTrue(all(t <= .5 for t, _ in rows))
            frames[:] = frames[:2]
            with self.assertRaisesRegex(ValueError, 'Premature EOF'):
                list(decode_segment(segment, 2))
            segment.path.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'changed since indexing'):
                list(decode_segment(segment, 2))

    def test_expected_inventory_match_and_earliest_limit(self):
        expected = self.root/'expected.json'
        expected.write_text(json.dumps([p.relative_to(self.root).as_posix() for p in self.root.rglob('*.mp4')]))
        self.build(expected_paths=expected)
        config = self.package(); config['selection']['limit'] = 1
        tasks, report, _ = prepare_tasks(config)
        self.assertEqual(tasks[0].query_time_sec, .5)
        self.assertEqual(report['segmented_media']['inventory_completeness'], 'matched_expected_paths')
        config['protocol']['reset_per_task'] = True
        with self.assertRaises(ValueError):
            validate_config(config)


if __name__ == '__main__':
    unittest.main()
