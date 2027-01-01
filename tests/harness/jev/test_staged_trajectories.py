"""Wave 2 trap + verification tests for staging CLI trajectories by default + promote_trajectories."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tests.harness._fixtures import BUGGY_REPO, write
from tests.harness.test_jev import VERIFY, llm
from kgirl.harness.jev import JevConfig, Swarm, SwarmConfig
from kgirl.harness.jev.intuition import Intuition
from kgirl.harness.skills import forge
from kgirl.harness.soup import Soup


class StagedTrajectoriesTrapTests(unittest.TestCase):
    def test_cli_swarm_stages_trajectory_until_promoted(self):
        """On base c73e8f9, CLI Swarm.run writes trajectories as `active` immediately and has no promote_trajectories."""
        from kgirl.harness.jev.swarm import promote_trajectories

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = write(base / "calc", BUGGY_REPO)
            soup = Soup(base / "soup.db")
            try:
                cfg = SwarmConfig(size=3, temperatures=(0.1, 0.5, 0.9), jev=JevConfig(max_steps=6))
                res = Swarm(llm, soup, config=cfg).run("make test_calc pass: mean() is wrong", repo, VERIFY)
                self.assertIsNotNone(res.winner, res.render())

                trajs = soup.all(kind="trajectory")
                self.assertEqual(len(trajs), 1)
                self.assertEqual(trajs[0].status, "staged")
                self.assertIn(f"#{trajs[0].id} staged trajectory", res.render())
                # Staged trajectory carries no weight in Intuition or forge until promoted
                self.assertEqual(Intuition.from_soup(soup).routines, [])
                self.assertEqual(forge(soup, min_support=1), [])

                # Promoting activates it and returns its id (and is idempotent on repeat calls)
                promoted = promote_trajectories(res, soup)
                self.assertEqual(promoted, [trajs[0].id])
                self.assertEqual(soup.get(trajs[0].id).status, "active")
                self.assertEqual(len(Intuition.from_soup(soup).routines), 1)
                self.assertEqual(promote_trajectories(res, soup), [])
            finally:
                soup.close()


if __name__ == "__main__":
    unittest.main()
