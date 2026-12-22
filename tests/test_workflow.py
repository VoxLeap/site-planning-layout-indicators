import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from spli.agreement import metric_record
from spli.context import holm_adjust
from spli.indicators import development_intensity, functional_diversity, service_proximity, transit_reachability


class WorkflowTests(unittest.TestCase):
    def test_layout_and_robustness_cli(self):
        fixture = Path(__file__).resolve().parents[1] / "examples" / "buildings.geojson"
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            subprocess.run([
                sys.executable, "-m", "spli", "layout", "--buildings", str(fixture),
                "--scope", "synthetic", "--output", str(output),
            ], check=True)
            assignments = pd.read_csv(output / "assignments.csv").set_index("source_parcel_id")
            self.assertEqual(assignments.at["demo-a", "building_count"], 2)
            self.assertEqual(assignments.at["demo-a", "primary_label"], "Approximate Symmetry")
            self.assertEqual(assignments.at["demo-b", "building_count"], 1)
            self.assertEqual(assignments.at["demo-b", "primary_label"], "Insufficient Evidence / Unclear")
            subprocess.run([
                sys.executable, "-m", "spli", "robustness", "--features", str(output / "features.csv"),
                "--assignments", str(output / "assignments.csv"), "--output", str(output / "robustness.csv"),
            ], check=True)
            shifts = pd.read_csv(output / "robustness.csv").set_index("strictness_shift")
            self.assertEqual(shifts.at[0, "agreement_with_v21"], 1.0)

    def test_agreement_and_kappa(self):
        result = metric_record("example", pd.Series(["A", "B", "B", "A"]), pd.Series(["A", "A", "B", "A"]))
        self.assertEqual(result["n"], 4)
        self.assertAlmostEqual(result["agreement"], 0.75)
        self.assertAlmostEqual(result["kappa"], 0.5)

    def test_holm_adjustment_preserves_input_order(self):
        self.assertEqual(holm_adjust([0.03, 0.01, 0.9]), [0.06, 0.03, 0.9])

    def test_indicator_formulas_and_missing_values(self):
        shares, simpson = functional_diversity({"housing": 150, "retail": 50})
        self.assertEqual(shares, {"housing": 0.75, "retail": 0.25})
        self.assertEqual(simpson, 0.375)
        intensity = development_intensity(250, [(100, 3), (25, 2)])
        self.assertEqual((intensity.far, intensity.bcr), (1.4, 0.5))
        self.assertIsNone(development_intensity(250, [(100, None)]).far)
        self.assertTrue(development_intensity(50, [(100, 1)]).bcr_outside_unit_interval)
        self.assertEqual(service_proximity([("shop", 3), ("shop", 6)], {"shop": 2}, 5), 0.5)
        self.assertEqual(transit_reachability(2, 4), 0.5)
        self.assertIsNone(transit_reachability(0, 0))
