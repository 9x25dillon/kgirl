"""ChaosRNG & TA-ULS chaos hardening tests:
1. Pinned IEEE-754 float64 reference test vectors + platform fingerprint checks.
2. Intrinsic linear whiteness at decimate=1 vs higher-order nonlinear pairwise tent coupling.
3. Decimation + interleaved Weyl-lane pairing kurtosis regression (including the m == lanes = 64 boundary).
"""

from __future__ import annotations

import math
import unittest

import tests.tauls  # noqa: F401  (sys.path)

try:
    import numpy as np
    HAVE_NP = True
except ImportError:  # pragma: no cover
    HAVE_NP = False


def _stdlib_logistic_vector(seed: float = 0.4123, lanes: int = 64, decimate: int = 3, count: int = 8) -> list[float]:
    """Independent pure-Python scalar oracle for ChaosRNG._u (no numpy vectorization)."""
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    xs = [0.05 + 0.9 * ((seed + phi * (k + 1)) % 1.0) for k in range(lanes)]
    weyl = (seed * 7.0) % 1.0

    def advance() -> None:
        for i in range(lanes):
            v = xs[i]
            for _ in range(decimate):
                v = 4.0 * v * (1.0 - v)
            if v < 1e-12 or v > 1.0 - 1e-12 or abs(v - 0.75) < 1e-12:
                v = 0.05 + 0.9 * ((0.0 * phi + weyl + 0.137) % 1.0)
            xs[i] = v

    for _ in range(16):
        advance()
    advance()
    weyl = (weyl + phi) % 1.0
    return [(((2.0 / math.pi) * math.asin(math.sqrt(xs[i]))) + weyl) % 1.0 for i in range(count)]


PINNED_EVOLVE_X86_64_LINUX = (
    "0x1.0e14d04ef0860p-2",
    "0x1.cf6c643114922p-1",
    "0x1.b4d913c160e7dp-1",
    "0x1.1e8247639bdd8p-3",
)
PINNED_TAULS_X86_64_LINUX = (
    "0x1.6f58ca9b29394p-1",
    "0x1.a6429feb9c732p-2",
    "0x1.de014160b850bp-1",
    "0x1.829a5703017fbp-2",
)


@unittest.skipUnless(HAVE_NP, "numpy not installed")
class ChaosHardeningTests(unittest.TestCase):
    def test_platform_fingerprint_and_vector_oracle_agreement(self):
        from kgirl.evolve.chaos import ChaosRNG, platform_fingerprint
        from kgirl.tauls import chaos as tauls_chaos

        fp = platform_fingerprint()
        self.assertTrue(fp["ieee754_binary64"])
        self.assertEqual(fp["machine"], tauls_chaos.platform_fingerprint()["machine"])

        rng = ChaosRNG(seed=0.4123, lanes=64, decimate=3)
        got = rng.uniform(8)
        oracle = np.array(_stdlib_logistic_vector(0.4123, 64, 3, 8), dtype=np.float64)
        # Polynomial logistic steps are IEEE-754 exact; numpy vs libm asin agrees within <= 2 ULP (~4.5e-16)
        np.testing.assert_allclose(got, oracle, rtol=0.0, atol=1e-15)

        # Addressable slicing invariance in tauls.chaos
        full = tauls_chaos.uniform(16, seed=0.4123, stream=7, start=0)
        left = tauls_chaos.uniform(7, seed=0.4123, stream=7, start=0)
        right = tauls_chaos.uniform(9, seed=0.4123, stream=7, start=7)
        np.testing.assert_array_equal(full, np.concatenate([left, right]))

        expected_evolve = np.array([float.fromhex(h) for h in PINNED_EVOLVE_X86_64_LINUX], dtype=np.float64)
        expected_tauls = np.array([float.fromhex(h) for h in PINNED_TAULS_X86_64_LINUX], dtype=np.float64)
        if fp["machine"] == "x86_64" and fp["system"] == "Linux":
            self.assertEqual(tuple(float(x).hex() for x in got[:4]), PINNED_EVOLVE_X86_64_LINUX)
            self.assertEqual(tuple(float(x).hex() for x in full[:4]), PINNED_TAULS_X86_64_LINUX)
        else:
            np.testing.assert_allclose(got[:4], expected_evolve, rtol=0.0, atol=1e-15)
            np.testing.assert_allclose(full[:4], expected_tauls, rtol=0.0, atol=1e-15)

    def test_intrinsic_whiteness_vs_nonlinear_tent_coupling_and_decimation(self):
        from kgirl.evolve.chaos import tent_orbit_diagnostics

        d1 = tent_orbit_diagnostics(n=25_000, decimate=1)
        d3 = tent_orbit_diagnostics(n=25_000, decimate=3)
        d6 = tent_orbit_diagnostics(n=25_000, decimate=6)

        # 1. Linear lag-1 whiteness is intrinsic to the symmetric tent conjugacy even at decimate=1
        self.assertLess(abs(d1["linear_lag1"]), 0.025)
        self.assertLess(abs(d3["linear_lag1"]), 0.025)

        # 2. Nonlinear quadratic coupling Corr((u_t - 0.5)^2, (u_{t+1} - 0.5)^2) is ~ +0.25 at decimate=1
        #    and decays rapidly (4^{-d}) under decimation!
        self.assertGreater(abs(d1["quadratic_lag1"]), 0.20)
        self.assertLess(abs(d3["quadratic_lag1"]), 0.04)
        self.assertLess(abs(d6["quadratic_lag1"]), 0.025)

    def test_pairing_kurtosis_across_64_lane_boundary_and_tauls_normal(self):
        from kgirl.evolve.chaos import ChaosRNG
        from kgirl.tauls import chaos as tauls_chaos

        # Specifically draw in batches of 128 (= 2 * 64 lanes), which previously paired same-lane steps!
        rng = ChaosRNG(seed=0.4123, lanes=64, decimate=3)
        chunks = [rng.normal(128) for _ in range(800)]
        z = np.concatenate(chunks)
        z_even, z_odd = z[0::2], z[1::2]
        kurt_all = float(((z - z.mean()) ** 4).mean() / (z.var() ** 2))
        kurt_even = float(((z_even - z_even.mean()) ** 4).mean() / (z_even.var() ** 2))
        kurt_odd = float(((z_odd - z_odd.mean()) ** 4).mean() / (z_odd.var() ** 2))
        pair_cov = float(np.corrcoef(z_even, z_odd)[0, 1])
        pair_quad = float(np.corrcoef(z_even ** 2, z_odd ** 2)[0, 1])

        self.assertAlmostEqual(kurt_all, 3.0, delta=0.08)
        self.assertAlmostEqual(kurt_even, 3.0, delta=0.09)
        self.assertAlmostEqual(kurt_odd, 3.0, delta=0.09)
        self.assertLess(abs(pair_cov), 0.025)
        self.assertLess(abs(pair_quad), 0.025)

        tz = tauls_chaos.normal(100_000, seed=0.4123, stream=42)
        tkurt = float(((tz - tz.mean()) ** 4).mean() / (tz.var() ** 2))
        self.assertAlmostEqual(tkurt, 3.0, delta=0.08)


if __name__ == "__main__":
    unittest.main()
