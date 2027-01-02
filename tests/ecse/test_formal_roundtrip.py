import unittest

from kgirl.ecse.aegis.compiler import FormalCompiler


class FormalRoundTripTest(unittest.TestCase):
    def test_fifty_pair_reference_benchmark(self) -> None:
        candidates = [f"ordering before{i} <= after{i}" for i in range(50)]
        self.assertEqual(FormalCompiler().benchmark(candidates), (50, 50, 1.0))


if __name__ == "__main__":
    unittest.main()
