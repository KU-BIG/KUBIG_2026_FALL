import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class CliTests(unittest.TestCase):
    def test_run_records_configuration_hashes_and_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run'
            command = [sys.executable, '-m', 'one_b', '--seeds', '42', '--strengths', '1', '--out', str(out)]
            run = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            metadata = json.loads((out / 'metadata.json').read_text(encoding='utf-8'))
            self.assertEqual(metadata['backend_details'][0]['n_initial'], 256)
            self.assertEqual(metadata['backend_details'][0]['genes'], 12)
            self.assertIn('one_b/experiment.py', metadata['source_sha256'])
            self.assertTrue(json.loads((out / 'completion.json').read_text())['completed'])
            original = (out / 'cases.json').read_bytes()
            rerun = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(rerun.returncode, 0)
            self.assertEqual(original, (out / 'cases.json').read_bytes())

    def test_duplicate_cases_rejected_before_output_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run'
            run = subprocess.run([sys.executable, '-m', 'one_b', '--seeds', '42', '42', '--out', str(out)],
                                 capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertFalse(out.exists())

    def test_distinct_strengths_keep_distinct_case_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run'
            run = subprocess.run([sys.executable, '-m', 'one_b', '--seeds', '42', '--strengths',
                                  '0.10000001', '0.10000002', '--out', str(out)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            cases = json.loads((out / 'cases.json').read_text(encoding='utf-8'))
            self.assertEqual(len({c['case_id'] for c in cases}), 2)
