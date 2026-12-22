"""Regression tests use invented ratings, class IDs and morphology scores only."""

import unittest
from unittest.mock import patch

import pandas as pd

from spli.agreement import validate_pairs
from spli.baselines import majority_predictions
from spli.layout import DESCRIPTORS, classify


def paired_fixture():
    frame = pd.DataFrame({
        "case_id": list("abcdefgh"),
        "visible_mass_count": [4, 3, 4, 2, 5, 3, 1, 0],
        "validation_scope": "synthetic",
        "algorithm_primary_label": ["Mixed Layout", "Insufficient/Unclear",
                                    "Mixed Layout", None, "Mixed Layout",
                                    "Uniform Form", "Uniform Form", "Uniform Form"],
        "primary_label_architect": ["Mixed Layout", "Insufficient/Unclear", None,
                                    "Uniform Form", "", "Mixed Layout", "Mixed Layout",
                                    "Mixed Layout"],
        "primary_label_planner": ["Mixed Layout", "Insufficient/Unclear", "   ",
                                  "Uniform Form", "Uniform Form", "Uniform Form",
                                  "Mixed Layout", "Mixed Layout"],
    })
    for coder in ("architect", "planner"):
        frame[f"evidence_sufficient_{coder}"] = ["Yes", "No", " ", "Yes", "Yes",
                                                 "Yes", "Yes", "Yes"]
        for field in DESCRIPTORS:
            frame[f"{field}_{coder}"] = None
    return frame


class ValidationTests(unittest.TestCase):
    def test_missing_is_not_a_label(self):
        metrics, confusion = validate_pairs(paired_fixture())
        metrics = metrics.set_index("metric")
        exact = metrics.loc["Inter-rater: exact primary global order"]
        self.assertEqual(exact["n"], 4)
        self.assertEqual(exact["agreement"], 0.75)
        self.assertEqual(metrics.at["Inter-rater: three-state hierarchy", "n"], 4)
        self.assertEqual(metrics.at["Inter-rater: evidence sufficiency", "n"], 5)
        self.assertEqual(metrics.at["Algorithm vs Expert B: exact order", "n"], 4)
        self.assertEqual(metrics.at["Algorithm vs exact expert consensus: exact order", "n"], 2)
        self.assertEqual(metrics.at["Algorithm vs expert hierarchy consensus", "n"], 3)
        self.assertEqual(confusion.to_numpy().sum(), 2)
        self.assertIn("Insufficient Evidence / Unclear", confusion.index)
        self.assertNotIn("", confusion.index)

    def test_all_missing_does_not_report_perfect_agreement(self):
        data = paired_fixture().iloc[[2]]
        metrics, confusion = validate_pairs(data)
        self.assertTrue(confusion.empty)
        self.assertTrue(metrics["n"].eq(0).all())
        self.assertTrue(metrics["agreement"].isna().all())

    def test_malformed_counts_are_rejected(self):
        for invalid in (-1, 2.5, "unknown", None):
            data = paired_fixture().assign(visible_mass_count=invalid)
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_pairs(data)

    def test_baseline_voters(self):
        labels = [0, 0, 1, 1, 1, 1, -1]
        self.assertEqual(majority_predictions(labels).tolist(), [1] * 7)
        self.assertEqual(majority_predictions(labels, [0, 1, 2, 6]).tolist(), [0] * 7)
        with self.assertRaises(ValueError):
            majority_predictions(labels, [6])

    def test_axis_precedence_reason(self):
        features = dict(n_components=4, total_area=100, symmetry=0.8, area_cv=0.4,
                        enclosure=0, axis_strength=0.7, orientation_consistency=0.8,
                        uniformity=0, cluster_strength=0)
        scores = {"Approximate Symmetry": 0.8, "Axis-Guided Layout": 0.79,
                  "Centripetal Layout": 0, "Uniform Form": 0, "Mixed Layout": 0}
        with patch("spli.layout.class_scores", return_value=scores), \
                patch("spli.layout.descriptor_values", return_value={}):
            result = classify(features)
        self.assertEqual(result["primary_label"], "Axis-Guided Layout")
        self.assertIn("axis precedence", result["decision_reason"])
