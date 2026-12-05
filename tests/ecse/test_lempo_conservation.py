import unittest

from kgirl.ecse.lempo.bonds import VirtualBondStore
from kgirl.ecse.lempo.operators import conservation


class LempoTest(unittest.TestCase):
    def test_virtual_telemetry_is_out_of_band(self) -> None:
        store = VirtualBondStore()
        store.attach("x", "conservation").append({"value": 1})
        self.assertTrue(conservation({"budget": 4}, "budget", 4))
        self.assertEqual(store.audit(), {"x": 1})


if __name__ == "__main__":
    unittest.main()
