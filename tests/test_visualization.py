"""Smoke tests for the plotting entry point with the bundled JGF sample."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
TRACK_LABELS = """
from matplotlib.axes import Axes
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

entry = sys.argv[1]
sys.argv = sys.argv[1:]
original_annotate = Axes.annotate
annotations = []

def track_annotation(ax, *args, **kwargs):
    annotations.append(args[0])
    return original_annotate(ax, *args, **kwargs)

with patch.object(Axes, "annotate", track_annotation):
    try:
        runpy.run_path(entry, run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise

Path("label-count.txt").write_text(str(len(annotations)))
"""


class VisualizationTests(unittest.TestCase):
    def test_defaults_and_label_toggle(self):
        cases = (
            ({}, True),
            ({"plot-labels": False, "color-property": "community", "size-property": "Strength"}, False),
        )
        for options, expect_annotations in cases:
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                working = Path(directory)
                config = {"network": str(ROOT / "data/network.json.gz"), **options}
                (working / "config.json").write_text(json.dumps(config))
                run = subprocess.run(
                    [sys.executable, "-c", TRACK_LABELS, str(ROOT / "main.py"), "config.json"],
                    cwd=working,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self.assertTrue((working / "output/report.pdf").read_bytes().startswith(b"%PDF-"))
                labels = int((working / "label-count.txt").read_text())
                self.assertEqual(labels > 0, expect_annotations)
