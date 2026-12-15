"""Offline regression tests for Qwen 2.1 replay evidence."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/models/qwen_image_21'))
import verify_figures as figures
import verify_reuse as reuse


def event(record, phases):
    return ''.join(f'event=memory phase={phase} extra=private\n' for phase in phases) + (
        f"event=generated seed={record['seed']} references={record['refs']} "
        f"size={record['size']} extra=private\n")


class ReplayTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.events = self.root / 'debug.log'
        native = self.root / 'native'
        native.mkdir()
        for count in (1, 2, 3):
            for i in range(1, count + 1):
                (native / f'{count}-off-0-image_{i}.png').write_bytes(bytes([count, i]))

    def controls(self, vary):
        path = self.root / ('vary' if vary else 'invalidate')
        path.mkdir(exist_ok=True)
        cases = ('long', 'short') if vary else ('initial', 'content', 'order', 'size', 'scale')
        records = [dict(case=case, refs=2, seed=21021, run=0 if vary else None,
                        size='640x928' if vary else '192x128' if case == 'size' else '128x128',
                        scale=0.5 if case == 'scale' else 1, seconds=1.0, ok=True, sha256=f'{i:064x}')
                   for i, case in enumerate(cases)]
        (path / 'runs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
        phases = ['encoded', 'prefilled', 'step0', 'denoised']
        self.events.write_text(''.join(event(r, phases) for r in records))
        return path

    def test_controls_round_trip_and_reject_incomplete_or_foreign_data(self):
        for vary in (False, True):
            path = self.controls(vary)
            with self.assertRaises((ValueError, FileNotFoundError)):
                reuse.load_controls(path, self.root, vary=vary, refs=[2])
            summary = {}
            reuse.save_controls(path, self.root, self.events, summary, vary=vary, refs=[2])
            log = path / 'control.log'
            self.assertNotIn('private', log.read_text())
            with self.assertRaises((ValueError, FileNotFoundError)):
                reuse.load_controls(path, self.root, vary=vary, refs=[2])
            (path / 'summary.json').write_text(json.dumps(summary))
            hashes = reuse.load_controls(path, self.root, vary=vary, refs=[2])
            self.assertEqual(hashes[2, 'short' if vary else 'content'], f'{1:064x}')
            with self.assertRaises(ValueError):
                reuse.load_controls(path, self.root, vary=not vary, refs=[2])
            for file in (log, path / 'runs.jsonl', self.root / 'native/2-off-0-image_1.png'):
                original = file.read_bytes()
                file.write_bytes(b'event=memory phase=prefix_hit\n' + original if file == log
                                 else original[1:])
                with self.assertRaises(ValueError):
                    reuse.load_controls(path, self.root, vary=vary, refs=[2])
                file.write_bytes(original)
            log.unlink()
            with self.assertRaises((ValueError, FileNotFoundError)):
                reuse.load_controls(path, self.root, vary=vary, refs=[2])

    def test_vary_subset_must_be_covered_by_validated_controls(self):
        path = self.controls(True)
        runs = path / 'runs.jsonl'
        runs.write_text(runs.read_text() + runs.read_text().replace('\"refs\": 2', '\"refs\": 1'))
        single = self.events.read_text().replace('references=2', 'references=1')
        self.events.write_text(self.events.read_text() +
                               single.replace('event=memory phase=prefilled extra=private\n', ''))
        summary = {}
        reuse.save_controls(path, self.root, self.events, summary, vary=True, refs=[2, 1])
        (path / 'summary.json').write_text(json.dumps(summary))
        hashes = reuse.load_controls(path, self.root, vary=True, refs=[1])
        self.assertEqual(hashes[1, 'short'], f'{1:064x}')
        with self.assertRaises(ValueError):
            reuse.load_controls(path, self.root, vary=True, refs=[3])

    def test_failed_or_wrong_runs_are_not_certified(self):
        for vary in (False, True):
            for change in (dict(ok=False), dict(case='cold'), dict(refs=1), dict(seed=0),
                           dict(sha256='bad'), dict(scale=0.25), dict(size='1x1')):
                with self.subTest(vary=vary, change=change):
                    path = self.controls(vary)
                    runs = path / 'runs.jsonl'
                    records = list(map(json.loads, runs.read_text().splitlines()))
                    records[0].update(change)
                    runs.write_text(''.join(json.dumps(r) + '\n' for r in records))
                    with self.assertRaises(ValueError):
                        reuse.save_controls(path, self.root, self.events, {}, vary=vary, refs=[2])

    def test_cache_activity_and_missing_phases_are_not_certified(self):
        for vary in (False, True):
            path = self.controls(vary)
            valid = self.events.read_text()
            bad = [f'event=memory phase={hit}_hit\n' + valid for hit in
                   ('condition', 'references', 'partial_references', 'encoder', 'prefix')]
            bad += [valid.replace('phase=' + phase, 'phase=prepared', 1)
                    for phase in ('encoded', 'prefilled', 'step0', 'denoised')]
            bad += ['event=edit_cache inputs_mib=1\n' + valid, valid + valid,
                    valid + 'event=memory phase=encoded\n', valid.replace('seed=21021', 'seed=0')]
            for text in bad:
                self.events.write_text(text)
                with self.assertRaises(ValueError):
                    reuse.save_controls(path, self.root, self.events, {}, vary=vary, refs=[2])
                self.assertFalse((path / 'control.log').exists())

    def test_restored_requires_surviving_prefix_not_full_condition(self):
        record = dict(case='A-restored', n=1, seed=21021, refs=3, size='256x192')
        hits = ['references_hit', 'prefix_hit', 'encoder_hit']
        for phases in (['condition_hit'], hits + ['condition_hit'], hits[:1], hits[:2],
                       hits[1:], hits[::2], hits + ['partial_references_hit']):
            self.events.write_text(event(record, phases + ['step0', 'denoised']))
            with self.assertRaises(ValueError):
                figures.check_events(self.events, [record])
        self.events.write_text(event(record, hits + ['step0', 'denoised']))
        self.assertEqual(figures.check_events(self.events, [record])[0]['hits'], sorted(hits))
