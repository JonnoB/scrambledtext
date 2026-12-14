import json
import os
import random
import tempfile
import unittest
import warnings

import scrambledtext
from scrambledtext import (
    CharacterCorruptionEngine,
    CorruptionEngine,
    character_error_rate,
    levenshtein,
    align_texts,
    word_error_rate,
    scale_error_probs,
    ProbabilityDistributions,
    load_example_distribs,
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
        # a: correct x2, deleted x1; b: substituted by c (then x inserted), correct x1
        probs = ProbabilityDistributions([("aab@a", "a@cxa"), ("b", "b")])
        self.assertAlmostEqual(probs.conditional["a"]["delete"], 1 / 3)
        self.assertAlmostEqual(probs.conditional["a"]["correct"], 2 / 3)
        self.assertAlmostEqual(probs.conditional["b"]["substitute"], 0.5)
        # An insertion after a substitution is not counted as b's insertion
        self.assertAlmostEqual(probs.conditional["b"]["insert"], 0.0)
        self.assertAlmostEqual(probs.conditional["b"]["correct"], 0.5)
        self.assertEqual(probs.substitutions["b"], {"c": 1.0})
        # Insertions are keyed by the previous character in the noisy text
        self.assertEqual(probs.insertions["c"], {"x": 1.0})

    def test_insertion_run_counts_once(self):
        probs = ProbabilityDistributions([("a@@@b", "axyzb"), ("ab", "ab")])
        # One run in two occurrences of a
        self.assertAlmostEqual(probs.conditional["a"]["insert"], 0.5)
        self.assertAlmostEqual(probs.conditional["a"]["correct"], 0.5)
        self.assertEqual(probs.insertions["a"], {"x": 1.0})
        self.assertEqual(probs.insertions["x"], {"y": 1.0})
        self.assertEqual(probs.insertions["y"], {"z": 1.0})
        # The inserted characters are not ground truth characters, so add no rows
        self.assertNotIn("x", probs.conditional)

    def test_gap_against_gap_does_not_break_run(self):
        probs = ProbabilityDistributions([("a@@@b", "ax@yb")])
        self.assertEqual(probs.insertions["x"], {"y": 1.0})
        self.assertAlmostEqual(probs.conditional["a"]["insert"], 1.0)

    def test_frequency_weighted_defaults(self):
        # e: 9 occurrences, all correct; q: 1 occurrence, substituted
        probs = ProbabilityDistributions([("eeeeeeeeeq", "eeeeeeeeeg")])
        default = probs.conditional["default"]
        self.assertAlmostEqual(default["substitute"], 0.1)
        self.assertAlmostEqual(default["correct"], 0.9)
        # Unseen characters are replaced by observed substitutions, not common letters
        self.assertEqual(probs.substitutions["default"], {"g": 1.0})

    def test_bundled_defaults_are_frequency_weighted(self):
        default = load_example_distribs()["conditional"]["default"]
        self.assertGreater(default["correct"], 0.9)
        self.assertAlmostEqual(sum(default.values()), 1.0)

    def test_bundled_rows_sum_to_one(self):
        for char, row in load_example_distribs()["conditional"].items():
            self.assertAlmostEqual(sum(row.values()), 1.0, msg=char)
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

    def test_no_aligned_texts_raises(self):
        for empty in (None, [], iter([])):
            with self.assertRaises(ValueError):
                ProbabilityDistributions(empty)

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


class TestLevenshtein(unittest.TestCase):
    def test_distances(self):
        cases = [
            ("", "", 0),
            ("abc", "", 3),
            ("", "abc", 3),
            ("kitten", "sitting", 3),
            ("flaw", "lawn", 2),
            ("same", "same", 0),
        ]
        for a, b, expected in cases:
            self.assertEqual(levenshtein(a, b), expected, (a, b))
            self.assertEqual(levenshtein(b, a), expected, (b, a))

    def test_word_error_rate(self):
        self.assertAlmostEqual(word_error_rate("the quick brown fox", "the quack brown fox"), 0.25)
        self.assertAlmostEqual(word_error_rate("the quick", "thequick"), 1.0)
        self.assertEqual(word_error_rate("", "abc"), 0.0)

    def test_character_error_rate(self):
        self.assertAlmostEqual(character_error_rate("abcd", "abxd"), 0.25)
        self.assertEqual(character_error_rate("", "abc"), 0.0)


class TestExampleOcr(unittest.TestCase):
    def test_loads_every_box(self):
        boxes = scrambledtext.load_example_ocr()
        self.assertEqual(len(boxes), 358)
        for box in boxes:
            self.assertTrue(box["ground_truth"])
            self.assertGreaterEqual(box["cer"], 0)
        # Both sides keep their line breaks
        self.assertGreater(sum("\n" in b["ground_truth"] and "\n" in b["ocr"] for b in boxes), 300)

    def test_aligns_for_learning_tables(self):
        box = scrambledtext.load_example_ocr()[0]
        aligned = align_texts(box["ground_truth"], box["ocr"], gap_char="\ue000")
        ProbabilityDistributions([aligned], gap_char="\ue000")


class TestAlignTexts(unittest.TestCase):
    def test_examples(self):
        self.assertEqual(align_texts("Hello world", "He1lo, world"), ("Hello@ world", "He1lo, world"))
        self.assertEqual(align_texts("abc", ""), ("abc", "@@@"))
        self.assertEqual(align_texts("", "xy"), ("@@", "xy"))
        self.assertEqual(align_texts("", ""), ("", ""))

    def test_alignment_is_minimal_and_round_trips(self):
        rng = random.Random(0)
        for _ in range(300):
            ref = "".join(rng.choice("abc ") for _ in range(rng.randint(0, 30)))
            hyp = "".join(rng.choice("abcd ") for _ in range(rng.randint(0, 30)))
            a, b = align_texts(ref, hyp, gap_char="_")
            self.assertEqual(len(a), len(b))
            self.assertEqual(a.replace("_", ""), ref)
            self.assertEqual(b.replace("_", ""), hyp)
            self.assertFalse(any(x == y == "_" for x, y in zip(a, b)))
            self.assertEqual(sum(x != y for x, y in zip(a, b)), levenshtein(ref, hyp))

    def test_feeds_probability_distributions(self):
        probs = ProbabilityDistributions([align_texts("the cat", "tbe cat,")])
        self.assertEqual(probs.substitutions["h"], {"b": 1.0})
        self.assertAlmostEqual(probs.conditional["t"]["insert"], 1 / 2)  # one run, two t

    def test_bad_gap_char_raises(self):
        with self.assertRaises(ValueError):
            align_texts("me@home", "me@h0me")
        with self.assertRaises(ValueError):
            align_texts("a", "b", gap_char="")
        self.assertEqual(align_texts("me@home", "me@h0me", gap_char="_"), ("me@home", "me@h0me"))


class TestScaleErrorProbs(unittest.TestCase):
    def test_keeps_relative_rates(self):
        low = {"correct": 0.99, "substitute": 0.005, "delete": 0.005, "insert": 0.0}
        high = {"correct": 0.92, "substitute": 0.06, "delete": 0.01, "insert": 0.01}
        low2, high2 = scale_error_probs(low, 2), scale_error_probs(high, 2)
        self.assertAlmostEqual(1 - low2["correct"], 0.02)
        self.assertAlmostEqual(1 - high2["correct"], 0.16)
        # Split between error types is unchanged
        self.assertAlmostEqual(high2["substitute"] / high2["delete"], 6)

    def test_normalises_and_caps(self):
        row = {"correct": 0.5, "substitute": 0.5, "delete": 0.25, "insert": 0.25}
        scaled = scale_error_probs(row, 1)
        self.assertAlmostEqual(sum(scaled.values()), 1.0)
        self.assertAlmostEqual(scaled["correct"], 1 / 3)
        capped = scale_error_probs(row, 100)
        self.assertAlmostEqual(capped["correct"], 1 - scrambledtext.MAX_ERROR_RATE)

    def test_no_errors_stays_correct(self):
        row = {"correct": 1.0, "substitute": 0.0, "delete": 0.0, "insert": 0.0}
        self.assertEqual(scale_error_probs(row, 50)["correct"], 1.0)


class TestCorruptionEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.distribs = load_example_distribs()
        cls.text = " ".join(["the quick brown fox jumps over the lazy dog"] * 20)

    def engine(self, **kwargs):
        return CorruptionEngine.from_distributions(self.distribs, **kwargs)

    def test_seed_is_reproducible(self):
        a = self.engine(target_wer=0.5, target_cer=0.15, seed=42).corrupt_text(self.text)
        b = self.engine(target_wer=0.5, target_cer=0.15, seed=42).corrupt_text(self.text)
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

    def test_wer_close_to_target(self):
        # Every chosen word changes; merges and splits from whitespace errors push the
        # measured WER a little above the target, more so at higher CER
        for wer, cer, upper in [(0.1, 0.03, 0.13), (0.2, 0.05, 0.24), (0.5, 0.15, 0.6)]:
            engine = self.engine(target_wer=wer, target_cer=cer, seed=0)
            wers = [engine.corrupt_text(self.text)[1] for _ in range(30)]
            mean = sum(wers) / len(wers)
            self.assertGreaterEqual(mean, wer * 0.97, (wer, cer))
            self.assertLessEqual(mean, upper, (wer, cer))

    def test_reported_wer_is_measured(self):
        engine = self.engine(target_wer=0.3, target_cer=0.1, seed=4)
        for _ in range(10):
            out, wer, _, _ = engine.corrupt_text(self.text)
            exact = word_error_rate(self.text, out)
            self.assertGreaterEqual(wer + 1e-12, exact)
            # The reported WER counts chosen words; a rare merge or split makes it a little
            # higher than the exact WER (under 0.02 in 2000 trials)
            self.assertAlmostEqual(wer, exact, delta=0.02)

    def test_corrupt_changing_always_changes_the_word(self):
        engine = CharacterCorruptionEngine(
            self.distribs["conditional"],
            self.distribs["substitutions"],
            self.distribs["insertions"],
            seed=0,
            error_scale=0.01,  # errors are rare, so the condition does the work
        )
        for _ in range(200):
            out = engine.corrupt_changing("hello ")
            self.assertNotEqual(out.split(), ["hello"])

    def test_defaults_do_not_warn_on_short_sentences(self):
        # Rounding the number of words on one call is noise, not a conflict of targets
        sentences = [
            "It was the best of times, it was the worst of times.",
            "The first document.",
            "Call me Ishmael.",
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for seed in range(100):
                engine = self.engine(seed=seed)
                for sentence in sentences:
                    engine.corrupt_text(sentence)

    def test_cer_below_minimum_warns_and_keeps_wer(self):
        engine = self.engine(target_wer=0.5, target_cer=0.02, seed=0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            wers = [engine.corrupt_text(self.text)[1] for _ in range(10)]
        self.assertTrue(any("below the minimum" in str(w.message) for w in caught))
        self.assertGreaterEqual(sum(wers) / len(wers), 0.48)

    def test_words_that_cannot_change_are_skipped(self):
        never = {"correct": 1, "substitute": 0, "delete": 0, "insert": 0}
        cond = {"a": never, "b": {"correct": 0.5, "substitute": 0.5, "delete": 0, "insert": 0}, "default": never}
        engine = CorruptionEngine(
            cond, {"default": {"c": 1}}, {"default": {"c": 1}},
            target_wer=0.5, target_cer=0.2, seed=0,
        )
        with warnings.catch_warnings():
            # Only the two b words can change, so target_cer is out of reach: checked below
            warnings.simplefilter("ignore", RuntimeWarning)
            out, wer, _, _ = engine.corrupt_text("aaa b aaa b")
        self.assertEqual(out.split()[0::2], ["aaa", "aaa"])
        self.assertAlmostEqual(wer, 0.5)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            engine.target_wer = 1.0
            engine.corrupt_text("aaa b aaa b")
        self.assertTrue(any("cannot be reached" in str(w.message) for w in caught))

    def test_defaults(self):
        engine = self.engine()
        self.assertEqual((engine.target_wer, engine.target_cer), (0.2, 0.05))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            engine.corrupt_text(self.text)

    def test_cer_close_to_target(self):
        for wer, cer in [(0.2, 0.05), (0.2, 0.1), (0.5, 0.15), (1.0, 0.3)]:
            engine = self.engine(target_wer=wer, target_cer=cer, seed=0)
            cers = [engine.corrupt_text(self.text)[2] for _ in range(30)]
            self.assertAlmostEqual(sum(cers) / len(cers), cer, delta=cer * 0.2, msg=(wer, cer))

    def test_reported_cer_is_levenshtein(self):
        engine = self.engine(target_wer=0.5, target_cer=0.15, seed=3)
        for _ in range(5):
            out, _, cer, effective = engine.corrupt_text(self.text)
            # Summing per-word distances can only overestimate the whole-text distance
            self.assertGreaterEqual(cer + 1e-12, character_error_rate(self.text, out))
            self.assertAlmostEqual(cer, character_error_rate(self.text, out), delta=0.01)
            self.assertGreaterEqual(effective, cer)

    def test_zero_cer_changes_nothing(self):
        engine = self.engine(target_wer=1, target_cer=0, seed=0)
        self.assertEqual(engine.corrupt_text(self.text)[0], self.text)

    def test_character_engine_uses_learned_rates_by_default(self):
        tables = (self.distribs["conditional"], self.distribs["substitutions"], self.distribs["insertions"])
        engine = CharacterCorruptionEngine(*tables, seed=0)
        self.assertIs(engine.action_probs("e"), self.distribs["conditional"]["e"])
        out, cer = engine.corrupt_characters("hello world")
        self.assertAlmostEqual(cer, character_error_rate("hello world", out))

    def test_unreachable_cer_warns(self):  # 10% of words cannot hold a 50% CER
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.engine(target_wer=0.1, target_cer=0.5, seed=0).corrupt_text(self.text)
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in caught))

    def test_only_corrupt_text_is_exposed(self):
        # corrupt_characters would ignore the targets, so the engine does not offer it
        self.assertFalse(hasattr(self.engine(), "corrupt_characters"))
        self.assertNotIn("Character", scrambledtext.__all__)

    def test_insertion_chain_keeps_original_character(self):
        cond = {
            "a": {"correct": 0, "substitute": 0, "delete": 0, "insert": 1},
            "x": {"correct": 0, "substitute": 0, "delete": 0, "insert": 1},
            "y": {"correct": 1, "substitute": 0, "delete": 0, "insert": 0},
            "default": {"correct": 1, "substitute": 0, "delete": 0, "insert": 0},
        }
        subs = {"default": {"z": 1}}
        ins = {"a": {"x": 1}, "x": {"y": 1}, "default": {"q": 1}}
        engine = CharacterCorruptionEngine(cond, subs, ins, seed=0)
        self.assertEqual(engine._corrupt("a"), "axy")

    def test_insertion_run_continues_with_inserted_chars_insert_prob(self):
        # The run carries on after an inserted x with probability P(I|x)
        cond = {
            "a": {"correct": 0, "substitute": 0, "delete": 0, "insert": 1},
            "x": {"correct": 0.75, "substitute": 0, "delete": 0, "insert": 0.25},
            "default": {"correct": 1, "substitute": 0, "delete": 0, "insert": 0},
        }
        engine = CharacterCorruptionEngine(cond, {"default": {"z": 1}}, {"default": {"x": 1}}, seed=0)
        lengths = [len(engine._corrupt("a")) - 1 for _ in range(20000)]
        # Geometric run length with continuation 0.25: mean 1 / (1 - 0.25)
        self.assertAlmostEqual(sum(lengths) / len(lengths), 4 / 3, delta=0.03)

    def test_insertion_run_always_ends(self):
        # P(I|x) = 1 for an inserted x is capped, so the run cannot go on forever
        cond = {
            "x": {"correct": 0, "substitute": 0, "delete": 0, "insert": 1},
            "default": {"correct": 1, "substitute": 0, "delete": 0, "insert": 0},
        }
        engine = CharacterCorruptionEngine(cond, {"default": {"z": 1}}, {"default": {"x": 1}}, seed=0)
        self.assertTrue(engine._corrupt("x").startswith("xx"))

    def test_protected_chars_unchanged(self):
        text = "line one\nline two\tand three\n" * 30
        engine = self.engine(target_wer=1, target_cer=0.5, seed=0)
        for _ in range(5):
            out = engine.corrupt_text(text)[0]
            self.assertEqual(out.count("\n"), text.count("\n"))
            self.assertEqual(out.count("\t"), text.count("\t"))
        unprotected = self.engine(target_wer=1, target_cer=0.5, seed=0, protected_chars=())
        self.assertNotEqual(
            [unprotected.corrupt_text(text)[0].count("\n") for _ in range(5)],
            [text.count("\n")] * 5,
        )

    def test_learned_tables_hit_target_cer(self):
        rng = random.Random(0)
        pairs = []
        for _ in range(300):
            gt, noise = [], []
            for ch in "the quick brown fox ":
                r = rng.random()
                if r < 0.03:
                    gt.append(ch); noise.append("@")
                elif r < 0.08:
                    gt.append(ch); noise.append(rng.choice("1lIo0"))
                else:
                    gt.append(ch); noise.append(ch)
                    if rng.random() < 0.03:
                        n = rng.randint(1, 3)
                        gt.extend("@" * n); noise.extend(rng.choice("~.,") for _ in range(n))
            pairs.append(("".join(gt), "".join(noise)))
        probs = ProbabilityDistributions(pairs)
        for row in probs.conditional.values():
            self.assertAlmostEqual(sum(row.values()), 1.0)
        engine = CorruptionEngine.from_distributions(probs, target_wer=0.5, target_cer=0.15, seed=0)
        cers = [engine.corrupt_text(self.text)[2] for _ in range(30)]
        self.assertAlmostEqual(sum(cers) / len(cers), 0.15, delta=0.02)

    def test_missing_default_raises(self):
        with self.assertRaises(ValueError):
            CorruptionEngine({}, {"default": {}}, {"default": {}})


class TestJunk(unittest.TestCase):
    def test_is_junk(self):
        for run in (" ^ ... I", "I |!", ". : ,", "-\"^ ., .;"):
            self.assertTrue(scrambledtext.is_junk(run), run)
        for run in ("prove", "ab", "..", "tracta, ", "ee ee"):
            self.assertFalse(scrambledtext.is_junk(run), run)

    def test_find_and_strip(self):
        a, b = align_texts("The cat sat.", "The ^|: cat sat.", gap_char="@")
        (start, end), = scrambledtext.find_junk(a, b)
        self.assertEqual(b[start:end], "^|:")
        self.assertEqual(scrambledtext.strip_junk(a, b), ("The cat sat.", "The cat sat."))
        # Insertions that are not junk stay
        a, b = align_texts("The cat sat.", "The cart sat.", gap_char="@")
        self.assertEqual(scrambledtext.strip_junk(a, b), (a, b))

    def learned(self):
        pairs = [
            ("A line here.", ". : , A line here."),   # start
            ("Another line.", "Another line. |!;"),    # end
            ("One two three", "One ;:. two three"),    # middle
            ("Clean line", "Clean line"),
        ]
        return scrambledtext.JunkDistributions(
            (align_texts(gt, ocr, gap_char="@") for gt, ocr in pairs), gap_char="@"
        )

    def test_learn_rates(self):
        junk = self.learned()
        self.assertEqual(junk.lines, 4)
        self.assertEqual(dict(junk.places), {"start": 1, "end": 1, "middle": 1})
        rates = junk.rates()
        self.assertAlmostEqual(rates["start"], 1 / 4)
        self.assertAlmostEqual(rates["end"], 1 / 4)
        self.assertAlmostEqual(rates["middle"], 1 / junk.word_gaps)

    def test_round_trip(self):
        junk = self.learned()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "junk.json")
            junk.save_to_json(path)
            again = scrambledtext.JunkDistributions.load_from_json(path)
        self.assertEqual(again.to_dict(), junk.to_dict())

    def test_inserter(self):
        junk = self.learned()
        text = "one two three\n\nfour five six\nseven"
        self.assertEqual(scrambledtext.JunkInserter(junk, strength=0, seed=1).insert(text), text)
        a = scrambledtext.JunkInserter(junk, strength=2, seed=3).insert(text)
        b = scrambledtext.JunkInserter(junk, strength=2, seed=3).insert(text)
        self.assertEqual(a, b)
        self.assertEqual(a.split("\n")[1], "")  # line structure and empty lines kept
        self.assertEqual(len(a.split("\n")), 4)
        # Taking the junk back out leaves the words
        words = set(text.split())
        self.assertTrue(words <= set(a.split()))

    def test_strength_scales_rate(self):
        junk = self.learned()
        lines = "\n".join(["alpha beta"] * 2000)
        counts = []
        for strength in (1, 2):
            out = scrambledtext.JunkInserter(junk, strength=strength, seed=0).insert(lines)
            counts.append(sum(not line.startswith("alpha") for line in out.split("\n")))
        self.assertAlmostEqual(counts[0] / 2000, 0.25, delta=0.03)
        self.assertAlmostEqual(counts[1] / 2000, 0.5, delta=0.03)

    def test_runs_are_junk(self):
        inserter = scrambledtext.JunkInserter(scrambledtext.load_example_junk(), seed=0)
        runs = [inserter.sample_run() for _ in range(500)]
        self.assertGreater(sum(scrambledtext.is_junk(r) for r in runs) / len(runs), 0.8)

    def test_bundled(self):
        junk = scrambledtext.load_example_junk()
        rates = junk.rates()
        self.assertGreater(sum(junk.places.values()), 50)
        self.assertGreater(rates["end"], rates["start"])
        self.assertTrue(all(0 < r < 0.05 for r in rates.values()))


if __name__ == "__main__":
    unittest.main()
