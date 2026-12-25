import math
import shutil
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from verify import DATA, qlike, verify

sys.path.insert(0, str(DATA.parent / "code-examples"))
from asof_demo import visible


class Evaluation(unittest.TestCase):
    def test_same_close_includes_only_available_rows(self):
        t = datetime(2026, 1, 1, tzinfo=timezone.utc)
        h = timedelta(hours=1)
        rows = [(t, t, "on-time"), (t - h, t + h, "late"), (t + h, t, "future")]
        self.assertEqual(visible(rows, t), rows[:1])

    def test_qlike_basics(self):
        self.assertEqual(qlike(2, 2), 0)
        self.assertAlmostEqual(qlike(2, 1), 1 - math.log(2))
        self.assertAlmostEqual(qlike(3, 4), qlike(30, 40))

    def test_invalid_variances(self):
        for x in [0, -1, math.nan, math.inf]:
            with self.assertRaises(ValueError):
                qlike(1, x)

    def test_two_horizons_are_evaluated_separately(self):
        result = verify()
        self.assertEqual([r["n"] for r in result.values()], [13152, 13152])
        self.assertAlmostEqual(result["H1"]["reduction"], 12.875764, places=5)
        self.assertAlmostEqual(result["H4"]["reduction"], 5.928714, places=5)

    def test_bad_data_fails(self):
        for name in ("folds.csv", "fold-loss.csv", "loss.csv"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                folder = shutil.copytree(DATA, Path(tmp) / "data")
                p = folder / name
                text = p.read_text(encoding="utf-8")
                for bad in (text + text.splitlines()[1] + "\n", text.replace("1104", "1105", 1)
                            if name != "loss.csv" else text.replace("6576", "6575", 1)):
                    p.write_text(bad, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        verify(folder)
