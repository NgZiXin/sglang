"""CPU checks for the drift definitions and diagnostic configuration."""

import unittest

import numpy as np

from q_drift_runtime import entity_token_positions, region_drift
from wan_q_drift import experiment_plan, parse_args


class DriftTests(unittest.TestCase):
    def test_region_means_and_reference_denominator(self):
        old = np.array([1, 3, 2, 8], dtype=np.float32).reshape(4, 1, 1)
        current = np.array([2, 5, 4, 8], dtype=np.float32).reshape(4, 1, 1)
        new, reuse = region_drift(current, old, np.array([True, True, False, False]))
        self.assertEqual(new["mean_l1"], 1.5)
        self.assertEqual(new["relative_l1"], 0.75)
        self.assertEqual(reuse["mean_l1"], 1)
        self.assertEqual(reuse["relative_l1"], 0.2)

    def test_chunked_reduction_matches_direct_formula(self):
        rng = np.random.default_rng(42)
        old = rng.normal(size=(11, 2, 3)).astype(np.float32)
        current = old + rng.normal(size=old.shape).astype(np.float32)
        mask = np.arange(11) % 2 == 0
        actual = region_drift(current, old, mask, chunk_tokens=3)
        for row, selected in zip(actual, (mask, ~mask)):
            expected = np.abs(current[selected] - old[selected]).mean(dtype=np.float64)
            reference = np.abs(old[selected]).mean(dtype=np.float64)
            self.assertAlmostEqual(row["mean_l1"], expected)
            self.assertAlmostEqual(row["relative_l1"], expected / reference)
            per_token = np.abs(current[selected] - old[selected]).mean(axis=(1, 2), dtype=np.float64)
            norm = np.abs(old[selected]).mean(axis=(1, 2), dtype=np.float64)
            self.assertAlmostEqual(row["p95_token_relative_l1"], np.percentile(per_token / norm, 95))

    def test_empty_region_is_missing_not_zero(self):
        q = np.ones((2, 1, 1), dtype=np.float32)
        new, reuse = region_drift(q, q, np.ones(2, dtype=bool))
        self.assertEqual(new["relative_l1"], 0)
        self.assertEqual(reuse["tokens"], 0)
        self.assertIsNone(reuse["mean_l1"])
        self.assertIsNone(reuse["relative_l1"])

    def test_zero_reference_is_finite(self):
        old = np.zeros((2, 1, 1), dtype=np.float32)
        rows = region_drift(old + 1, old, np.array([True, False]))
        self.assertEqual(rows[0]["relative_l1"], 1e8)

    def test_invalid_and_nonfinite_inputs_are_rejected(self):
        q = np.ones((2, 1, 1), dtype=np.float32)
        with self.assertRaises(ValueError):
            region_drift(q, q, np.array([1, 0]))
        q[0] = np.nan
        with self.assertRaises(ValueError):
            region_drift(q, q, np.array([True, False]))


class PlanTests(unittest.TestCase):
    def test_default_schedule_is_dense_and_fn_is_only_a_probe(self):
        plan = experiment_plan(parse_args(["--output-dir", "unused"]))
        self.assertEqual(plan["fn"], 4)
        self.assertEqual(plan["probe_layers"], [1, 2, 4])
        self.assertEqual(plan["probe_steps"], list(range(2, 19)))
        self.assertEqual(plan["injection_steps"], list(range(2, 17)))
        self.assertEqual(plan["mask_layers"], [5, 10, 15, 20, 25, 30])
        self.assertEqual(plan["target_steps"], 50)
        self.assertIn("stock dense", plan["scheduler"])

    def test_fn_is_included_with_custom_probes(self):
        args = parse_args(["--output-dir", "unused", "--fn", "4", "--probe-layers", "2"])
        self.assertEqual(args.probe_layers, [2, 4])

    def test_entity_phrase_requires_one_match(self):
        class Tokenizer:
            def __call__(self, text, add_special_tokens=True, **kwargs):
                ids = [{"a": 1, "car": 2, "red": 3}[word] for word in text.split()]
                return {"input_ids": ids + ([0] if add_special_tokens else [])}

            def convert_ids_to_tokens(self, ids):
                return [str(i) for i in ids]

        tokenizer = Tokenizer()
        self.assertEqual(entity_token_positions(tokenizer, "a red car", "red car")[0], [1, 2])
        for prompt in ("a red", "car car"):
            with self.assertRaises(ValueError):
                entity_token_positions(tokenizer, prompt, "car")


if __name__ == "__main__":
    unittest.main()
