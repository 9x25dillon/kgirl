import unittest

from kgirl.ecse.harness.budget import PromptBudget
from kgirl.ecse.harness.runner import soak_budget


class BudgetTest(unittest.TestCase):
    def test_floor(self) -> None:
        budget = PromptBudget()
        budget.add(8192)
        with self.assertRaises(ValueError):
            budget.add(1)
        self.assertEqual(soak_budget(), 64)


if __name__ == "__main__":
    unittest.main()
