"""Focused trace and slot diagnostics; no live server or device is used."""

import unittest

from tools.qualification import diagnostics


def trace(prefix, targets, scores):
    return diagnostics.validate_trace(
        {"prefix": prefix, "targets": targets, "scores": scores}, "trace"
    )


class TraceComparisonTests(unittest.TestCase):
    def test_corrupt_teacher_trace_differs_from_stable_tie(self):
        tied = trace([1, 2], [0, 1], [[1.0, 1.0, 0.0], [0.0, 2.0, 1.0]])
        result = diagnostics.compare_traces(tied, tied)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["category"], "noise")
        self.assertIsNone(result["first_divergence"])
        self.assertEqual(
            diagnostics.top_two((2.0, 2.0, 1.0)),
            {"top1": [0, 2.0], "top2": [1, 2.0], "margin": 0.0},
        )

        reference = trace([1], [0], [[0.0, 0.0]])
        review = diagnostics.compare_traces(reference, trace([1], [0], [[0.0, -0.5]]))
        self.assertEqual(review["status"], "review")
        self.assertEqual(diagnostics.exit_code(review), 2)

        corrupt = diagnostics.compare_traces(reference, trace([1], [0], [[-2.0, 0.0]]))
        self.assertEqual(corrupt["status"], "fail")
        self.assertEqual(corrupt["category"], "corruption")
        self.assertEqual(corrupt["divergence_count"], 1)
        detail = corrupt["first_divergence"]
        self.assertEqual(detail["step"], 0)
        self.assertEqual(detail["reference"]["top1"], [0, 0.0])
        self.assertEqual(detail["reference"]["margin"], 0.0)
        self.assertEqual(detail["candidate"]["top1"], [1, 0.0])
        self.assertEqual(detail["candidate"]["margin"], 2.0)
        self.assertEqual(diagnostics.exit_code(corrupt), 1)

        with self.assertRaises(diagnostics.DiagError):
            diagnostics.compare_traces(reference, trace([1], [1], [[0.0, 0.0]]))
        with self.assertRaises(diagnostics.DiagError):
            diagnostics.compare_traces(reference, trace([2], [0], [[0.0, 0.0]]))
        with self.assertRaises(diagnostics.DiagError):
            diagnostics.validate_trace(
                {"prefix": [True], "targets": [0], "scores": [[0.0, 0.0]]},
                "bad",
            )
        with self.assertRaises(diagnostics.DiagError):
            diagnostics.validate_trace(
                {"prefix": [1], "targets": [0], "scores": [[float("nan"), 0.0]]},
                "bad",
            )


class SlotRotationTests(unittest.TestCase):
    def test_wrong_slot_or_pass_is_rejected_by_logical_prompt(self):
        oracle = {0: [1, 2, 3], 1: [4, 5, 6]}
        self.assertEqual(
            diagnostics.compare_outputs(oracle, dict(oracle), "repeat"), []
        )
        swapped = {0: oracle[1], 1: oracle[0]}
        slot_errors = diagnostics.compare_outputs(
            oracle, swapped, "rotation order [1, 0]"
        )
        self.assertTrue(slot_errors)
        self.assertTrue(all("logical prompt" in error for error in slot_errors))
        wrong_pass = {0: [1, 2, 4], 1: oracle[1]}
        pass_errors = diagnostics.compare_outputs(oracle, wrong_pass, "repeat pass 1")
        self.assertTrue(any("logical prompt 0" in error for error in pass_errors))
        self.assertTrue(any("repeat pass 1" in error for error in pass_errors))
        self.assertEqual(
            diagnostics.parse_tokens("1,3,4294967295", "tokens"),
            (1, 3, 4294967295),
        )
        for invalid in ("", "1,,2", "+1", "4294967296", " 1"):
            with (
                self.subTest(invalid=invalid),
                self.assertRaises(diagnostics.DiagError),
            ):
                diagnostics.parse_tokens(invalid, "tokens")


if __name__ == "__main__":
    unittest.main()
