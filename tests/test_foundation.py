"""Source-only smoke tests; no external dependencies or network access."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class FoundationTests(unittest.TestCase):
    def test_import_from_source(self):
        import nlp_lab

        self.assertRegex(nlp_lab.__version__, r"^\d+\.\d+\.\d+")
        self.assertEqual(Path(nlp_lab.__file__).resolve().parent, ROOT / "src" / "nlp_lab")

    def test_import_does_not_write_to_working_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1")
            result = subprocess.run(
                [sys.executable, "-c", "import nlp_lab"],
                cwd=directory, env=env, capture_output=True, text=True, check=True,
            )
            self.assertEqual(result.stdout, "")
            self.assertEqual(result.stderr, "")
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_root_development_records_exist(self):
        for name in ("README.md", "NLP_LAB_ROADMAP.md", "NLP_LAB_PROGRESS.md", "pyproject.toml", ".gitignore"):
            with self.subTest(name=name):
                self.assertTrue((ROOT / name).is_file())


if __name__ == "__main__":
    unittest.main()
