import tempfile
import unittest
from trustml import core

class TrustMLTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        core.train(cls.tmp.name)
        cls.bundle, cls.metrics = core.load(cls.tmp.name)
        cls.row = cls.bundle["examples"].iloc[0].to_dict()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_quality(self):
        self.assertGreater(self.metrics["calibrated"]["accuracy"], 0.9)

    def test_prediction(self):
        r = core.decide(self.bundle, self.row)
        self.assertTrue(0.5 <= r["confidence"] <= 1)

    def test_extreme_input_abstains(self):
        r = core.decide(self.bundle, {k: v * 10 for k, v in self.row.items()})
        self.assertTrue(r["out_of_distribution"] and r["abstain"])

    def test_bad_input(self):
        for bad in ({}, {**self.row, "mean radius": float("nan")}):
            with self.assertRaises(ValueError):
                core.decide(self.bundle, bad)

    def test_drift(self):
        ref = self.bundle["reference"]
        self.assertLess(max(core.drift(ref, ref).values()), 0.01)
        self.assertGreater(max(core.drift(ref, ref * 2).values()), 0.25)
        with self.assertRaises(ValueError):
            core.drift(ref, ref.head(10))
