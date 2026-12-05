import unittest

from kgirl.ecse.evolve.loop import EvolutionLoop
from kgirl.ecse.aegis.invariants import InvariantState


class LifecycleTest(unittest.TestCase):
    def test_ac8_and_fpr_demotion(self) -> None:
        loop = EvolutionLoop()
        inv = loop.propose("x", "ordering before <= after", lambda a: a["before"] <= a["after"])
        loop.formalize(inv)
        loop.sandbox(inv, {"before": 2, "after": 1})
        loop.promote(inv)
        self.assertEqual(inv.state, InvariantState.ENFORCED)
        loop.monitor(inv, 4, 10)
        self.assertEqual(inv.state, InvariantState.SANDBOXED)


if __name__ == "__main__":
    unittest.main()
