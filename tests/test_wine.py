from unittest import TestCase

import pandas as pd
import yaml

from src.get_data import RAW
from src.model import fit, scores
from src.prepare import FEATURES, PREPARED


class WineTests(TestCase):
    def test_split_preserves_samples(self):
        raw = pd.read_csv(RAW, names=["cultivar", *FEATURES])
        parts = [
            pd.read_csv(PREPARED / f"{name}.csv")
            for name in ("train", "valid", "test")
        ]
        self.assertEqual([len(part) for part in parts], [106, 36, 36])
        for part in parts:
            self.assertEqual(set(part.cultivar), {1, 2, 3})
        combined = pd.concat(parts, ignore_index=True)
        self.assertFalse(combined.duplicated().any())
        pd.testing.assert_frame_equal(
            combined.sort_values(FEATURES, ignore_index=True),
            raw.sort_values(FEATURES, ignore_index=True),
        )

    def test_model_on_validation_set(self):
        train = pd.read_csv(PREPARED / "train.csv")
        valid = pd.read_csv(PREPARED / "valid.csv")
        with open("params.yaml") as config:
            params = yaml.safe_load(config)["model"]
        model = fit(train, **params)
        self.assertEqual(model["knn"].n_features_in_, len(FEATURES))
        self.assertEqual(model["knn"].n_neighbors, params["neighbors"])
        result = scores(model, valid)
        self.assertGreaterEqual(result["accuracy"], 0.9)
        self.assertGreaterEqual(result["macro_f1"], 0.9)
