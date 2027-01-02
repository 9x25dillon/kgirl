import unittest

from kgirl.ecse.mwn.coherence import audit
from kgirl.ecse.mwn.graph import WeightedGraph


class MwnTest(unittest.TestCase):
    def test_cycle_signal(self) -> None:
        graph = WeightedGraph()
        graph.add_edge("a", "b", .2)
        graph.add_edge("b", "a", .2)
        self.assertGreaterEqual(audit(graph).cycle_frustration, 0.0)


if __name__ == "__main__":
    unittest.main()
