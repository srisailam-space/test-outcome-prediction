import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from generate_data import make_data
from train_model import build_models, FEATURES


class TestPipeline(unittest.TestCase):
    def test_data_shape_and_labels(self):
        df = make_data(300)
        self.assertEqual(len(df), 300)
        self.assertEqual(set(df.result), {"PASS", "FAIL"})

    def test_data_reproducible(self):
        self.assertTrue(make_data(100, seed=1).equals(make_data(100, seed=1)))

    def test_pipelines_handle_missing_values(self):
        df = make_data(400)
        self.assertTrue(df[FEATURES].isna().any().any())
        y = (df.result == "FAIL").astype(int)
        for pipe in build_models().values():
            pred = pipe.fit(df[FEATURES], y).predict(df[FEATURES])
            self.assertEqual(len(pred), 400)
            self.assertTrue(set(np.unique(pred)) <= {0, 1})


if __name__ == "__main__":
    unittest.main()
