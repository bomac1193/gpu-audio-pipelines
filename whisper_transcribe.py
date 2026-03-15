"""
Whisper Transcription on Modal.

Transcribe audio files using OpenAI Whisper large-v3 on GPU.
Useful for content transcription, corpus preparation, and metadata extraction.

Usage:
    modal run whisper_transcribe.py --audio-path /path/to/audio.wav
    modal run whisper_transcribe.py --audio-path /path/to/audio.mp3 --model large-v3

Cost: ~$0.05 per hour of audio on A10G.
"""

import modal

app = modal.App("whisper-transcribe")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install("openai-whisper", "torch", "torchaudio")
)

volume = modal.Volume.from_name("whisper-models", create_if_missing=True)


@app.cls(image=image, gpu="A10G", volumes={"/models": volume})
class WhisperModel:
    def __init__(self, model_name: str = "large-v3"):
        self.model_name = model_name

    @modal.enter()
    def load(self):
        import whisper

        self.model = whisper.load_model(self.model_name, download_root="/models")
        print(f"Whisper {self.model_name} loaded on GPU")

    @modal.method()
    def transcribe(self, audio_bytes: bytes, language: str | None = None) -> dict:
        import tempfile
        import os

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(audio_bytes)
            temp_path = f.name

        try:
            options = {}
            if language:
                options["language"] = language
            result = self.model.transcribe(temp_path, **options)
            return {
                "text": result["text"],
                "language": result.get("language", "unknown"),
                "segments": [
                    {
                        "start": seg["start"],
                        "end": seg["end"],
                        "text": seg["text"],
                    }
                    for seg in result.get("segments", [])
                ],
            }
        finally:
            os.remove(temp_path)


@app.local_entrypoint()
def main(audio_path: str, model: str = "large-v3"):
    from pathlib import Path

    audio_file = Path(audio_path)
    if not audio_file.exists():
        print(f"File not found: {audio_path}")
        return

    audio_bytes = audio_file.read_bytes()
    print(f"Transcribing {audio_file.name} ({len(audio_bytes) / 1024 / 1024:.1f} MB)...")

    whisper = WhisperModel(model_name=model)
    result = whisper.transcribe.remote(audio_bytes)

    print(f"\nLanguage: {result['language']}")
    print(f"Segments: {len(result['segments'])}")
    print(f"\n--- Transcript ---\n{result['text']}")
