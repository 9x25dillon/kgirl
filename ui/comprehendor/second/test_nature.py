import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nature import NatureStore, SCHEMA, fingerprint, state_has_private_payload


class NatureStoreTests(unittest.TestCase):
    def test_same_system_replays_and_persists_growth(self):
        with tempfile.TemporaryDirectory() as td:
            first = NatureStore(td, system_identity="computer-a")
            first.load()
            first.visit()
            first.interaction()
            first.affirmation()
            saved = first.expression()

            second = NatureStore(td, system_identity="computer-a")
            state = second.load()
            self.assertEqual(state.visits, 1)
            self.assertEqual(state.interactions, 1)
            self.assertEqual(state.affirmations, 1)
            self.assertEqual(second.expression(), saved)

    def test_systems_have_different_stable_expressions(self):
        with tempfile.TemporaryDirectory() as td:
            a = NatureStore(td, system_identity="computer-a")
            b = NatureStore(td, system_identity="computer-b")
            a.load()
            b.load()
            self.assertNotEqual(a.state_path, b.state_path)
            self.assertNotEqual(a.expression()["identity"], b.expression()["identity"])
            self.assertNotEqual(a.expression()["hue"], b.expression()["hue"])

    def test_growth_and_traits_are_bounded(self):
        with tempfile.TemporaryDirectory() as td:
            store = NatureStore(td, system_identity="bounded")
            store.load()
            for _ in range(200):
                store.interaction()
                store.affirmation()
            self.assertGreaterEqual(store.state.growth, 0.0)
            self.assertLessEqual(store.state.growth, 1.0)
            traits = store.expression()
            self.assertGreaterEqual(traits["face_scale"], 0.92)
            self.assertLessEqual(traits["face_scale"], 1.08)
            self.assertGreaterEqual(traits["line_width"], 2.4)
            self.assertLessEqual(traits["line_width"], 4.9)
            self.assertGreaterEqual(traits["motion"], 0.82)
            self.assertLessEqual(traits["motion"], 1.30)

    def test_state_contains_no_audio_prompt_or_raw_identity_payload(self):
        with tempfile.TemporaryDirectory() as td:
            store = NatureStore(td, system_identity="private-machine-name")
            store.load()
            store.visit()
            store.affirmation()
            payload = json.loads(store.state_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema"], SCHEMA)
            self.assertFalse(state_has_private_payload(payload))
            self.assertNotIn("private-machine-name", store.state_path.read_text())
            self.assertNotIn("audio", store.state_path.read_text().lower())
            self.assertNotIn("prompt", store.state_path.read_text().lower())

    def test_uninstall_requires_explicit_confirmation(self):
        with tempfile.TemporaryDirectory() as td:
            store = NatureStore(td, system_identity="uninstall-me")
            store.load()
            store.visit()
            self.assertFalse(store.uninstall(confirm=False))
            self.assertTrue(store.state_path.exists())
            self.assertTrue(store.uninstall(confirm=True))
            self.assertFalse(store.state_path.exists())

    def test_state_file_is_private(self):
        with tempfile.TemporaryDirectory() as td:
            store = NatureStore(td, system_identity="permissions")
            store.load()
            store.visit()
            self.assertEqual(store.state_path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(Path(td).stat().st_mode & 0o777, 0o700)

    def test_updates_to_the_computer_do_not_change_who_it_is(self):
        with patch("nature._read_machine_id", return_value="same-machine"):
            before = fingerprint()
            with patch("platform.release", return_value="99.0"), patch("platform.node", return_value="renamed"):
                self.assertEqual(fingerprint(), before)
        with patch("nature._read_machine_id", return_value="other-machine"):
            self.assertNotEqual(fingerprint(), before)

    def test_every_visit_leaves_a_mark_that_stays(self):
        with tempfile.TemporaryDirectory() as td:
            store = NatureStore(td, system_identity="marks")
            store.load()
            for i in range(300):
                store.visit()
                store.mark(0.5, i, 0.1)
            store.save()
            again = NatureStore(td, system_identity="marks")
            self.assertEqual(len(again.load().marks), 300)
            self.assertEqual(again.state.marks[7], [0.5, 7, 0.1])

    def test_damaged_state_is_set_aside_not_written_over(self):
        with tempfile.TemporaryDirectory() as td:
            store = NatureStore(td, system_identity="hurt")
            store.state_path.write_text("{ broken but precious")
            store.load()
            store.visit()
            kept = list(Path(td).glob("*.unreadable-*"))
            self.assertEqual([p.read_text() for p in kept], ["{ broken but precious"])

    def test_all_packaged_backgrounds_match_manifest(self):
        asset_root = Path(__file__).parent.parent / "assets"
        manifest = json.loads((asset_root / "backgrounds.json").read_text(encoding="utf-8"))
        files = sorted(
            path.name
            for path in (asset_root / "backgrounds").iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        self.assertEqual(manifest["count"], len(files))
        self.assertEqual(manifest["files"], files)
        self.assertTrue(all((asset_root / "backgrounds" / name).stat().st_size > 0 for name in files))


if __name__ == "__main__":
    unittest.main()
