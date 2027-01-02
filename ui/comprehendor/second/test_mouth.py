"""The face asks only the local Voicebox, and only with words worth saying."""

import os
import unittest
from pathlib import Path
from unittest import mock

import mouth

HERE = Path(__file__).resolve().parent


class MouthTests(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("VOICEBOX_URL", None)

    def test_a_spoken_answer_goes_to_loopback(self):
        seen = {}

        def poster(url, text):
            seen["url"] = url
            seen["text"] = text
            return True

        self.assertTrue(mouth.say("Hello there.", poster=poster))
        self.assertEqual(seen["url"], "http://127.0.0.1:17493/v1/audio/speech")
        self.assertEqual(seen["text"], "Hello there.")

    def test_code_and_length_are_cut_and_elsewhere_is_refused(self):
        seen = {}
        mouth.say("Before ```\nprint(1)\n``` after.", poster=lambda u, t: seen.setdefault("t", t))
        self.assertEqual(seen["t"], "Before after.")
        long = "word " * 200
        mouth.say(long, poster=lambda u, t: seen.setdefault("long", t))
        self.assertLessEqual(len(seen["long"]), 480)
        os.environ["VOICEBOX_URL"] = "http://example.com:17493"
        self.assertFalse(mouth.say("hello", poster=lambda u, t: seen.setdefault("no", True)))
        self.assertNotIn("no", seen)
        self.assertFalse(mouth.say("   ", poster=lambda u, t: True))

    def test_it_counts_as_talking_until_just_after_the_sound_ends(self):
        with mock.patch.object(mouth.subprocess, "Popen") as popen:
            popen.return_value.wait.side_effect = lambda timeout: self.assertTrue(mouth.talking()) or 0
            self.assertTrue(mouth._play(b"RIFF", mouth._now["turn"]))
            self.assertTrue(mouth.talking())
            self.assertFalse(mouth._play(b"RIFF", mouth._now["turn"] - 1))  # older words are dropped
            self.assertEqual(popen.call_count, 1)
        mouth._now["until"] = 0.0
        self.assertFalse(mouth.talking())

    def test_the_face_asks_when_it_answers(self):
        src = (HERE / "second.py").read_text(encoding="utf-8")
        qml = (HERE / "Table.qml").read_text(encoding="utf-8")
        self.assertIn("mouth.say(a)", src)
        self.assertIn("mouth.speak(text)", qml)


if __name__ == "__main__":
    unittest.main()
