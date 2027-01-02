import unittest

from kgirl.ecse.aegis.gate import CommitGate
from kgirl.ecse.aegis.invariants import Invariant, InvariantState


class GateTest(unittest.TestCase):
    def test_abort_on_failure(self) -> None:
        inv = Invariant("safe", InvariantState.ENFORCED, "dafny", "smt", lambda a: a.get("safe", False), 1, 0.0, "v1")
        allowed, violated = CommitGate([inv]).check({"safe": False})
        self.assertFalse(allowed)
        self.assertEqual([item.id for item in violated], ["safe"])


if __name__ == "__main__":
    unittest.main()
