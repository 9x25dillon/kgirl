"""Turn-based Voicebox chat. Speech never enters the command dispatcher."""
import argparse
import http.client
import json
import os
import signal
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from ..access_rules import restricted_path
from ..harness.atlas.secrets import secret_reason
from ..harness.llm import BackendError, Message, OllamaBackend

LIMIT = 12 * 1024 * 1024


def request(route, body=None, mime="application/json"):
    conn = http.client.HTTPConnection("127.0.0.1", 17493, timeout=75)
    try:
        conn.request("GET" if body is None else "POST", route, body,
                     {"Content-Type": mime, "X-Voicebox-Client-Id": "kgirl-unified"})
        response = conn.getresponse()
        if (response.status == 500 and route == "/v1/audio/speech"
                and b"module 'torch.jit' has no attribute 'script'" in response.read(4096)):
            raise MissingScript
        if response.status != 200:
            raise ValueError(f"Voicebox {route} returned HTTP {response.status}")
        data = response.read(LIMIT + 1)
        if len(data) > LIMIT:
            raise ValueError("Voicebox response too large")
        return data
    finally:
        conn.close()


def clean(text):
    text = " ".join(text.split())
    if not text or secret_reason("voice.txt", text) or not text.isprintable():
        raise ValueError("Empty or sensitive speech. Please try again.")
    return text


def wav(data):
    if len(data) <= 44 or len(data) > LIMIT or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Expected nonempty WAV audio up to 12 MiB")
    return data


class MissingScript(ValueError):
    """Voicebox's English language pipeline expects the retired JIT decorator."""


def local_speech(text):
    python = Path.home() / "voicebox/backend/venv/bin/python"
    worker = Path(__file__).with_name("voice_worker.py")
    env = {"HOME": str(Path.home()), "PATH": "/usr/bin:/bin",
           "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "3"}
    return subprocess.run([str(python), "-I", "-B", str(worker)], input=text.encode(),
                          env=env, stdout=subprocess.PIPE, check=True, timeout=90).stdout


def speak(text):
    body = json.dumps({"model": "kokoro", "voice": "kokoro:af_heart",
                       "input": clean(text), "response_format": "wav"}).encode()
    try:
        return wav(request("/v1/audio/speech", body))
    except MissingScript:
        print("Using Voicebox's local Kokoro worker (PyTorch compatibility).", file=sys.stderr)
        return wav(local_speech(clean(text)))


def hear(audio):
    boundary = uuid.uuid4().hex
    parts = []
    for field, data in [('model', b'base'), ('language', b'en'),
                        ('file"; filename="turn.wav', wav(audio))]:
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"\r\n\r\n'.encode()
                     + data + b"\r\n")
    body = b"".join(parts) + f"--{boundary}--\r\n".encode()
    result = request("/transcribe", body, f"multipart/form-data; boundary={boundary}")
    return clean(json.loads(result).get("text") or "")


def audio_path(path):
    if path.suffix.lower() != ".wav" or restricted_path(path) or path.is_symlink():
        raise ValueError("Use an unrestricted .wav file")
    return path


def record(path):
    with subprocess.Popen(["pw-record", "--rate=16000", "--channels=1", "--format=s16",
                           str(path)], stdin=subprocess.DEVNULL) as recorder:
        try:
            input("Listening. Press Enter to finish. ")
        finally:
            recorder.send_signal(signal.SIGINT)
            try:
                recorder.wait(timeout=5)
            except subprocess.TimeoutExpired:
                recorder.terminate()
                raise
        if recorder.returncode not in (0, -signal.SIGINT):
            raise ValueError("Microphone recording failed")


def turn(args, history):
    with tempfile.TemporaryDirectory(prefix="kgirl-voice-") as folder:
        if args.say:
            reply = args.say
        else:
            source = args.input or Path(folder, "question.wav")
            if not args.input:
                record(source)
            if not source.is_file():
                raise ValueError("Missing WAV input")
            with source.open("rb") as stream:
                question = hear(stream.read(LIMIT + 1))
            print("You:", question, flush=True)
            if args.transcribe_only:
                return
            prompt = Message("user", question)
            backend = OllamaBackend("llama3.2:3b", host="http://127.0.0.1:11434",
                                    keep_alive="0", timeout=75)
            reply = clean(backend.complete(
                "You are kgirl, a local voice assistant. Answer briefly in plain spoken English. "
                "You can only converse. Never claim to perform actions.",
                history + [prompt], max_tokens=100, temperature=0.2).text)
            history.extend([prompt, Message("assistant", reply)])
            del history[:-8]
            print("kgirl:", reply, flush=True)
        data = speak(reply)
        target = args.output or Path(folder, "answer.wav")
        with target.open("xb") as stream:
            stream.write(data)
        if not args.no_play:
            sink = subprocess.check_output(["pactl", "get-default-sink"], text=True).strip()
            if not sink or sink == "auto_null":
                raise ValueError("Connect a speaker and select it as the default output")
            subprocess.run(["pw-play", "--volume=0.35", str(target.absolute())],
                           timeout=120, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="kgirl-unified voice")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="Use a WAV question instead of the microphone")
    source.add_argument("--say", help="Read this text aloud without chatting")
    parser.add_argument("--output", type=Path, help="Save one spoken answer to a new WAV")
    parser.add_argument("--no-play", action="store_true")
    parser.add_argument("--transcribe-only", action="store_true")
    args = parser.parse_args(argv)
    if args.transcribe_only and (args.say is not None or args.output):
        parser.error("Transcription takes audio input and prints text only")
    if args.say is not None and not args.say.strip():
        parser.error("Provide text to read")
    os.environ.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    history = []
    try:
        for path in (args.input, args.output):
            if path:
                audio_path(path)
        if args.output and args.output.exists():
            raise ValueError("Choose a new output filename")
        if json.loads(request("/health")).get("cloud_enabled") is not False:
            raise ValueError("Use Voicebox with cloud disabled")
        while True:
            if not args.input and not args.say and input("Enter to speak, q to quit: ").strip() == "q":
                return 0
            turn(args, history)
            if args.input or args.say or args.output or args.transcribe_only:
                return 0
    except (KeyboardInterrupt, EOFError):
        return 0
    except (OSError, ValueError, BackendError, subprocess.SubprocessError,
            http.client.HTTPException) as exc:
        print(f"Voice chat failed: {exc}", file=sys.stderr)
        return 1
