import json
import os
import random
import tempfile
import unittest
import warnings

import scrambledtext
from scrambledtext import (
    CorruptionEngine,
    ProbabilityDistributions,
    load_example_distribs,
    modify_and_renormalize_probs,
)


class TestPackage(unittest.TestCase):
    def test_public_api_only(self):
        for name in ("random", "re", "json", "math", "collections"):
            self.assertNotIn(name, scrambledtext.__all__)

    def test_load_example_distribs(self):
        d = load_example_distribs()
        for key in ("character_distribution", "conditional", "substitutions", "insertions"):
            self.assertIn(key, d)
        self.assertIn("default", d["conditional"])

    def test_load_example_class(self):
        probs = ProbabilityDistributions.load_example()
        self.assertIn("default", probs.conditional)


class TestProbabilityDistributions(unittest.TestCase):
    def test_counts(self):
        # a: correct x2, deleted x1; b: substituted by c x1; insertion of x after b
        probs = ProbabilityDistributions([("aab@a", "a@cxa"), ("b", "b")])
        self.assertAlmostEqual(probs.conditional["a"]["delete"], 1 / 3)
        self.assertAlmostEqual(probs.conditional["a"]["correct"], 2 / 3)
        self.assertAlmostEqual(probs.conditional["b"]["substitute"], 0.5)
        self.assertAlmostEqual(probs.conditional["b"]["insert"], 0.5)
        self.assertEqual(probs.substitutions["b"], {"c": 1.0})
        self.assertEqual(probs.insertions["b"], {"x": 1.0})

    def test_rows_sum_to_one(self):
        probs = ProbabilityDistributions([("aab", "a@b"), ("abc", "xbc")])
        for char, row in probs.conditional.items():
            if char != "default":
                self.assertAlmostEqual(sum(row.values()), 1.0, msg=char)

    def test_only_deleted_char_is_in_table(self):
        probs = ProbabilityDistributions([("ab", "@b")])
        self.assertEqual(probs.conditional["a"]["delete"], 1.0)

    def test_custom_gap_char(self):
        probs = ProbabilityDistributions([("a@b", "a@_")], gap_char="_")
        self.assertEqual(probs.conditional["@"]["correct"], 1.0)
        self.assertEqual(probs.conditional["b"]["delete"], 1.0)

    def test_unequal_lengths_raise(self):
        with self.assertRaises(ValueError):
            ProbabilityDistributions([("abc", "ab")])

    def test_accepts_generator(self):
        probs = ProbabilityDistributions((p for p in [("ab", "ab")]))
        self.assertIn("a", probs.conditional)

    def test_json_round_trip(self):
        probs = ProbabilityDistributions([("hello world", "he1lo w@rld")])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "probs.json")
            probs.save_to_json(path)
            loaded = ProbabilityDistributions.load_from_json(path)
        self.assertEqual(loaded.conditional, probs.conditional)
        self.assertEqual(loaded.substitutions, probs.substitutions)
        self.assertEqual(loaded.insertions, probs.insertions)


class TestModifyAndRenormalize(unittest.TestCase):
    def test_sets_column_and_renormalizes(self):
        probs = {"a": {"correct": 0.8, "substitute": 0.1, "delete": 0.1, "insert": 0.0}}
        out = modify_and_renormalize_probs(probs, "correct", 0.6)
        self.assertAlmostEqual(out["a"]["correct"], 0.6)
        self.assertAlmostEqual(out["a"]["substitute"], 0.2)
        self.assertAlmostEqual(sum(out["a"].values()), 1.0)


class TestCorruptionEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.distribs = load_example_distribs()
        cls.text = " ".join(["the quick brown fox jumps over the lazy dog"] * 20)

    def engine(self, **kwargs):
        return CorruptionEngine.from_distributions(self.distribs, **kwargs)

    def test_seed_is_reproducible(self):
        a = self.engine(target_wer=0.5, target_cer=0.1, seed=42).corrupt_text(self.text)
        b = self.engine(target_wer=0.5, target_cer=0.1, seed=42).corrupt_text(self.text)
        self.assertEqual(a, b)

    def test_accepts_random_instance(self):
        a = self.engine(seed=random.Random(1)).corrupt_text(self.text)
        b = self.engine(seed=random.Random(1)).corrupt_text(self.text)
        self.assertEqual(a, b)

    def test_from_probability_distributions(self):
        engine = CorruptionEngine.from_distributions(
            ProbabilityDistributions.load_example(), seed=0
        )
        self.assertIsInstance(engine.corrupt_text("some text")[0], str)

    def test_zero_wer_returns_text_unchanged(self):
        self.assertEqual(
            self.engine(target_wer=0).corrupt_text("hello world"),
            ("hello world", 0, 0, 0),
        )

    def test_empty_and_whitespace_text(self):
        for text in ("", "   "):
            self.assertEqual(self.engine().corrupt_text(text)[0], text)

    def test_leading_whitespace_preserved(self):
        engine = self.engine(target_wer=1, target_cer=0.0, seed=0)
        self.assertEqual(engine.corrupt_text("   hello world")[0], "   hello world")

    def test_split_text_round_trips(self):
        text = "  Hello,  world!\n New line "
        self.assertEqual("".join(self.engine().split_text(text)), text)

    def test_wer_matches_target(self):
        _, wer, _, _ = self.engine(target_wer=0.5, seed=0).corrupt_text(self.text)
        self.assertAlmostEqual(wer, 0.5, places=2)

    def test_cer_close_to_target(self):
        engine = self.engine(target_wer=0.3, target_cer=0.05, seed=0)
        cers = [engine.corrupt_text(self.text)[2] for _ in range(30)]
        self.assertAlmostEqual(sum(cers) / len(cers), 0.05, delta=0.015)

    def test_unreachable_cer_warns(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.engine(target_wer=0.05, target_cer=0.5, seed=0).corrupt_text(self.text)
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in caught))

    def test_missing_default_raises(self):
        with self.assertRaises(ValueError):
            CorruptionEngine({}, {"default": {}}, {"default": {}})


if __name__ == "__main__":
    unittest.main()
