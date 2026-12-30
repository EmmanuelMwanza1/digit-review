import csv
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits

from evaluate import review_stats, run, save, split_indices, threshold_for
from plot_examples import draw


class ReviewTests(unittest.TestCase):
    def test_splits_are_disjoint_and_complete(self):
        labels = load_digits().target
        parts = split_indices(labels)
        self.assertEqual([len(x) for x in parts], [1077, 360, 360])
        self.assertEqual(sorted(np.concatenate(parts)), list(range(len(labels))))
        for subset in parts:
            self.assertEqual(set(labels[subset]), set(range(10)))

    def test_ties_at_threshold_stay_accepted(self):
        scores = np.array([0.1, 0.2, 0.2, 0.9])
        threshold = threshold_for(scores, 0.25)
        self.assertEqual(threshold, 0.2)
        summary = review_stats([1, 2, 3, 4], [3, 2, 2, 4], scores, threshold)
        self.assertEqual((summary["flagged"], summary["errors_flagged"]), (1, 1))
        self.assertEqual(summary["accepted_errors"], 1)

    def test_no_accepted_examples(self):
        stats = review_stats([2], [2], [0.55], 0.9)
        self.assertIsNone(stats["accepted_accuracy"])

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            threshold_for([0.5], 1)
        with self.assertRaises(ValueError):
            review_stats([1], [2], [], 0.9)

    def test_end_to_end(self):
        metrics, predictions = run()
        n = len(predictions)
        counts = np.asarray(metrics["confusion_matrix"])
        review = metrics["review"]
        self.assertEqual(metrics["test"], n)
        self.assertEqual(len({p[0] for p in predictions}), n)
        self.assertEqual(counts.sum(), n)
        self.assertEqual(n - counts.trace(), metrics["errors"])
        self.assertEqual(review["flagged"] + review["accepted"], n)
        self.assertEqual(review["errors_flagged"] + review["accepted_errors"], metrics["errors"])
        self.assertGreater(metrics["accuracy"], metrics["baseline_accuracy"])
        self.assertGreater(metrics["macro_f1"], 0.90)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            save(folder, metrics, predictions)
            self.assertEqual(json.loads((folder / "metrics.json").read_text()), metrics)
            with (folder / "predictions.csv").open() as f:
                records = list(csv.DictReader(f))
            self.assertEqual(len(records), n)
            svg = ET.fromstring(draw(records))
            self.assertIn("svg", svg.tag)


if __name__ == "__main__":
    unittest.main()
