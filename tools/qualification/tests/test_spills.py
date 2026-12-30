"""Focused checks for the offline CUDA resource ratchet; no device is used."""

import unittest

from tools import check_spills

PTXAS = """\
ptxas info    : 0 bytes gmem, 64 bytes cmem[3]
ptxas info    : Compiling entry function 'alpha' for 'sm_86'
ptxas info    : Function properties for alpha
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 20 registers, used 0 barriers, 440 bytes cmem[0]
ptxas info    : Compiling entry function 'beta' for 'sm_86'
ptxas info    : Function properties for beta
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 440 bytes cmem[0]
"""

CUOBJDUMP = """\
Resource usage:
 Common:
  GLOBAL:0 CONSTANT[3]:64
 Function alpha:
  REG:20 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:440
 Function beta:
  REG:255 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:440
"""


class ResourceRatchetTests(unittest.TestCase):
    def test_missing_budget_allows_clean_kernel_but_rejects_spills(self):
        names = ("alpha", "beta")
        resources = check_spills.merge_resources(
            names,
            check_spills.parse_ptxas(PTXAS),
            check_spills.parse_cuobjdump(CUOBJDUMP),
        )
        budgets = {"alpha": check_spills.Resource(0, 0, 0, 0, 20)}
        issues, notices = check_spills.check_resources(names, resources, budgets)
        self.assertEqual(issues, [])
        self.assertTrue(
            any("beta" in notice and "registers=255" in notice for notice in notices)
        )
        spilled = dict(resources)
        spilled["gamma"] = check_spills.Resource(4, 0, 4, 0, 12)
        issues, _ = check_spills.check_resources(
            ("alpha", "beta", "gamma"), spilled, budgets
        )
        self.assertTrue(any("gamma" in issue for issue in issues))

    def test_compiler_rows_reject_duplicates_missing_and_register_increase(self):
        names = ("alpha", "beta")
        ptxas_rows = check_spills.parse_ptxas(PTXAS)
        cuobjdump_rows = check_spills.parse_cuobjdump(CUOBJDUMP)
        resources = check_spills.merge_resources(names, ptxas_rows, cuobjdump_rows)
        budgets = {
            "alpha": check_spills.Resource(0, 0, 0, 0, 20),
            "beta": check_spills.Resource(0, 0, 0, 0, 200),
        }
        issues, _ = check_spills.check_resources(names, resources, budgets)
        self.assertTrue(any("beta: registers increased" in issue for issue in issues))
        with self.assertRaises(check_spills.SpillError):
            check_spills.merge_resources(
                ("alpha", "beta", "gamma"), ptxas_rows, cuobjdump_rows
            )
        duplicate_ptxas = PTXAS + (
            "ptxas info    : Compiling entry function 'alpha' for 'sm_86'\n"
            "ptxas info    : Function properties for alpha\n"
            "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            "ptxas info    : Used 20 registers\n"
        )
        with self.assertRaises(check_spills.SpillError):
            check_spills.parse_ptxas(duplicate_ptxas)
        duplicate_cuobjdump = CUOBJDUMP + (
            " Function alpha:\n  REG:20 STACK:0 SHARED:0 LOCAL:0\n"
        )
        with self.assertRaises(check_spills.SpillError):
            check_spills.parse_cuobjdump(duplicate_cuobjdump)
        missing_field = PTXAS.replace(
            "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n",
            "",
        )
        with self.assertRaises(check_spills.SpillError):
            check_spills.parse_ptxas(missing_field)
        missing_local = CUOBJDUMP.replace(" LOCAL:0", "", 1)
        with self.assertRaises(check_spills.SpillError):
            check_spills.parse_cuobjdump(missing_local)


if __name__ == "__main__":
    unittest.main()
