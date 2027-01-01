"""Offline tests for the local voice command."""
import signal
from unittest.mock import MagicMock, patch

import pytest

from kgirl.unified import voice
from kgirl.unified.__main__ import main

AUDIO = b"RIFF0000WAVE" + bytes(64)


def test_chat(tmp_path, capsys):
    source = tmp_path / "test.wav"
    source.write_bytes(AUDIO)
    target = tmp_path / "reply.wav"
    with patch.object(voice, "request", side_effect=[
        b'{"cloud_enabled": false}', b'{"text":"hello"}', AUDIO
    ]) as api, patch.object(voice, "OllamaBackend") as model:
        model.return_value.complete.return_value.text = "Hello there."
        assert main(["voice", "--input", str(source), "--output", str(target), "--no-play"]) == 0
        assert target.read_bytes() == AUDIO
        assert b"Hello there." in api.call_args.args[1]
        assert "kgirl: Hello there." in capsys.readouterr().out
        assert main(["voice", "--say", "test", "--output", str(target)]) == 1
        assert api.call_count == 3


@pytest.mark.parametrize("name", [".env.wav", "wallets/test.wav", "keys/test.wav", "test.txt"])
def test_restricted(tmp_path, name):
    with pytest.raises(ValueError):
        voice.audio_path(tmp_path / name)


def test_cloud_refused():
    with patch.object(voice, "request", return_value=b'{"cloud_enabled": true}') as api:
        assert main(["voice", "--say", "hello"]) == 1
        api.assert_called_once_with("/health")


def test_mic_stops_on_interrupt(tmp_path):
    proc = MagicMock()
    with patch.object(voice.subprocess, "Popen") as start, patch(
        "builtins.input", side_effect=KeyboardInterrupt
    ), pytest.raises(KeyboardInterrupt):
        start.return_value.__enter__.return_value = proc
        voice.record(tmp_path / "question.wav")
    proc.send_signal.assert_called_once_with(signal.SIGINT)
    proc.wait.assert_called_once()


def test_worker_only_for_compatibility_error():
    with patch.object(voice, "request", side_effect=[voice.MissingScript(), OSError()]), patch.object(
        voice, "local_speech", return_value=AUDIO
    ) as worker:
        assert voice.speak("hello") == AUDIO
        with pytest.raises(OSError):
            voice.speak("hello")
        worker.assert_called_once_with("hello")
