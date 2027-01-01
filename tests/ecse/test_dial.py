import unittest

from kgirl.ecse.dial.controller import GenesisDial


class DialTest(unittest.TestCase):
    def test_presets_and_hot_swap(self) -> None:
        dial = GenesisDial(5)
        self.assertEqual(dial.params().counterexample_branch_budget, .28)
        floor = dial.safety_floor
        dial.set_level(7.5)
        self.assertEqual(dial.safety_floor, floor)


if __name__ == "__main__":
    unittest.main()
