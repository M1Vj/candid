from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class PortfolioExportTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.cwd = Path(scratch.name)

    def run_export(self, *args):
        return subprocess.run(
            [sys.executable, str(ROOT / "build_portfolio.py"), *map(str, args)],
            cwd=self.cwd,
            capture_output=True,
            check=False,
        )

    def test_stdout_matches_reviewed_portfolio_from_other_directory(self):
        result = self.run_export()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, (ROOT / "PORTFOLIO.md").read_bytes())
        self.assertEqual(list(self.cwd.iterdir()), [])

    def test_writes_exact_bytes_to_new_file(self):
        target = self.cwd / "review copy.md"
        result = self.run_export("--output", target.name)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, b"")
        self.assertEqual(target.read_bytes(), (ROOT / "PORTFOLIO.md").read_bytes())

    def test_refuses_existing_output_without_changing_it(self):
        target = self.cwd / "existing.md"
        target.write_bytes(b"keep this file")
        result = self.run_export("--output", target)
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(result.stderr)
        self.assertEqual(target.read_bytes(), b"keep this file")

    def test_refuses_output_with_missing_parent(self):
        target = self.cwd / "missing" / "copy.md"
        result = self.run_export("--output", target)
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(result.stderr)
        self.assertFalse(target.parent.exists())
