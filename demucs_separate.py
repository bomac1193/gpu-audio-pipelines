"""
Demucs Stem Separation on Modal.

Separate audio into stems (vocals, drums, bass, other) using Meta's Demucs.
Useful for audio analysis, isolating vocal tracks, remixing, and sample extraction.

Usage:
    modal run demucs_separate.py --audio-path /path/to/song.wav
    modal run demucs_separate.py --audio-path /path/to/song.mp3 --model htdemucs_ft

Models:
    htdemucs    — default, good quality (4 stems)
    htdemucs_ft — fine-tuned, best quality (4 stems)
    htdemucs_6s — 6 stems (vocals, drums, bass, guitar, piano, other)

Cost: ~$0.02 per song on A10G.
"""

import modal

app = modal.App("demucs-separate")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install("demucs", "torch", "torchaudio", "soundfile")
)

volume = modal.Volume.from_name("demucs-models", create_if_missing=True)


@app.cls(image=image, gpu="A10G", volumes={"/models": volume})
class DemucsModel:
    def __init__(self, model_name: str = "htdemucs"):
        self.model_name = model_name

    @modal.enter()
    def load(self):
        import torch
        from demucs.pretrained import get_model

        self.model = get_model(self.model_name)
        self.model.to("cuda")
        self.model.eval()
        print(f"Demucs {self.model_name} loaded — stems: {self.model.sources}")

    @modal.method()
    def separate(self, audio_bytes: bytes) -> dict[str, bytes]:
        import tempfile
        import os
        import io
        import torch
        import torchaudio
        import soundfile as sf
        from demucs.apply import apply_model

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(audio_bytes)
            temp_path = f.name

        try:
            wav, sr = torchaudio.load(temp_path)

            # Resample if needed
            if sr != self.model.samplerate:
                wav = torchaudio.transforms.Resample(sr, self.model.samplerate)(wav)

            # Add batch dimension
            wav = wav.unsqueeze(0).to("cuda")

            with torch.no_grad():
                sources = apply_model(self.model, wav)

            # Convert each stem to bytes
            stems = {}
            for i, name in enumerate(self.model.sources):
                stem_audio = sources[0, i].cpu().numpy().T  # (samples, channels)
                buf = io.BytesIO()
                sf.write(buf, stem_audio, self.model.samplerate, format="WAV")
                stems[name] = buf.getvalue()

            return stems
        finally:
            os.remove(temp_path)


@app.local_entrypoint()
def main(audio_path: str, model: str = "htdemucs", output_dir: str = ""):
    from pathlib import Path

    audio_file = Path(audio_path)
    if not audio_file.exists():
        print(f"File not found: {audio_path}")
        return

    out_dir = Path(output_dir) if output_dir else audio_file.parent / f"{audio_file.stem}_stems"
    out_dir.mkdir(parents=True, exist_ok=True)

    audio_bytes = audio_file.read_bytes()
    print(f"Separating {audio_file.name} ({len(audio_bytes) / 1024 / 1024:.1f} MB)...")

    demucs = DemucsModel(model_name=model)
    stems = demucs.separate.remote(audio_bytes)

    for stem_name, stem_bytes in stems.items():
        stem_path = out_dir / f"{stem_name}.wav"
        stem_path.write_bytes(stem_bytes)
        print(f"  Saved {stem_name}: {stem_path} ({len(stem_bytes) / 1024 / 1024:.1f} MB)")

    print(f"\nAll stems saved to {out_dir}/")
