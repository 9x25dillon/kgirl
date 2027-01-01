"""Isolated CPU synthesis with Voicebox's existing offline Kokoro environment."""
import sys


def main():
    import io
    import warnings

    import soundfile
    import torch

    if not hasattr(torch.jit, "script"):
        # curated-transformers uses @script on plain Python classes.
        # Leave them in eager mode only in this short-lived process.
        torch.jit.script = lambda obj: obj
    from kokoro import KPipeline

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="dropout option adds dropout.*")
        warnings.filterwarnings("ignore", message=".*weight_norm.*", category=FutureWarning)
        pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="cpu")
        text = sys.stdin.buffer.read().decode()
        clips = [result.audio for result in pipeline(text, voice="af_heart")]
    output = io.BytesIO()
    soundfile.write(output, torch.cat(clips).numpy(), 24000, format="WAV")
    sys.stdout.buffer.write(output.getvalue())


if __name__ == "__main__":
    main()
