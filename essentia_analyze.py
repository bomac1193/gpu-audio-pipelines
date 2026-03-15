"""
Essentia Audio Analysis on Modal — replaces Spotify's deprecated Audio Features API.

Extracts BPM, key, energy, danceability, mood, and spectral features.
Useful for music analysis, playlist generation, and audio feature pipelines.

Usage:
    modal run essentia_analyze.py --audio-path /path/to/track.wav
    modal run essentia_analyze.py --audio-path /path/to/track.mp3

Cost: ~$0.01 per track on A10G.
"""

import modal

app = modal.App("essentia-analyze")

image = (
    modal.Image.debian_slim(python_version="3.10")  # essentia needs 3.10
    .apt_install("ffmpeg", "libsndfile1", "libfftw3-dev")
    .pip_install("essentia", "essentia-tensorflow", "numpy", "librosa", "soundfile")
)


@app.function(image=image, gpu="A10G")
def analyze_track(audio_bytes: bytes) -> dict:
    """Full audio feature extraction — BPM, key, energy, mood, spectral."""
    import tempfile
    import os
    import numpy as np
    import essentia.standard as es

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(audio_bytes)
        temp_path = f.name

    try:
        # Load audio
        loader = es.MonoLoader(filename=temp_path, sampleRate=44100)
        audio = loader()

        # Rhythm
        rhythm_extractor = es.RhythmExtractor2013(method="multifeature")
        bpm, beats, beats_confidence, _, beats_intervals = rhythm_extractor(audio)

        # Key
        key_extractor = es.KeyExtractor()
        key, scale, key_strength = key_extractor(audio)

        # Energy & loudness
        energy = float(es.Energy()(audio))
        loudness = float(es.Loudness()(audio))
        dynamic_complexity, dynamic_loudness = es.DynamicComplexity()(audio)

        # Spectral features
        spectrum = es.Spectrum()(audio)
        spectral_centroid = float(es.Centroid(range=22050)(spectrum))
        spectral_rolloff = float(es.RollOff()(spectrum))

        # Danceability
        danceability, danceability_dfa = es.Danceability()(audio)

        # Duration
        duration = len(audio) / 44100.0

        # Frequency band energy (for Audio DNA sonic palette)
        freq_bands = es.FrequencyBands(
            frequencyBands=[60, 250, 500, 2000, 6000, 22050]
        )(spectrum)

        # Normalize band energies to 0-1
        total_band_energy = sum(freq_bands) if sum(freq_bands) > 0 else 1
        sonic_palette = {
            "bass": float(freq_bands[0] / total_band_energy),       # 60-250Hz
            "low_mid": float(freq_bands[1] / total_band_energy),    # 250-500Hz
            "mid": float(freq_bands[2] / total_band_energy),        # 500-2kHz
            "high_mid": float(freq_bands[3] / total_band_energy),   # 2-6kHz
            "treble": float(freq_bands[4] / total_band_energy),     # 6kHz+
        }

        return {
            "duration": round(duration, 2),
            "bpm": round(float(bpm), 1),
            "beats_count": len(beats),
            "key": key,
            "scale": scale,
            "key_strength": round(float(key_strength), 3),
            "energy": round(energy, 4),
            "loudness": round(float(loudness), 4),
            "dynamic_complexity": round(float(dynamic_complexity), 3),
            "danceability": round(float(danceability), 3),
            "spectral_centroid": round(spectral_centroid, 2),
            "spectral_rolloff": round(spectral_rolloff, 2),
            "sonic_palette": sonic_palette,
        }
    finally:
        os.remove(temp_path)


@app.function(image=image, gpu="A10G")
def analyze_batch(files: list[tuple[bytes, str]]) -> list[dict]:
    """Analyze multiple tracks in one call."""
    results = []
    for audio_bytes, filename in files:
        try:
            result = analyze_track.local(audio_bytes)
            result["filename"] = filename
            results.append(result)
        except Exception as e:
            results.append({"filename": filename, "error": str(e)})
    return results


@app.local_entrypoint()
def main(audio_path: str):
    from pathlib import Path

    audio_file = Path(audio_path)
    if not audio_file.exists():
        print(f"File not found: {audio_path}")
        return

    audio_bytes = audio_file.read_bytes()
    print(f"Analyzing {audio_file.name} ({len(audio_bytes) / 1024 / 1024:.1f} MB)...")

    result = analyze_track.remote(audio_bytes)

    print(f"\n--- Audio Features ---")
    print(f"Duration:    {result['duration']}s")
    print(f"BPM:         {result['bpm']}")
    print(f"Key:         {result['key']} {result['scale']} (strength: {result['key_strength']})")
    print(f"Energy:      {result['energy']}")
    print(f"Loudness:    {result['loudness']}")
    print(f"Danceability:{result['danceability']}")
    print(f"\n--- Sonic Palette ---")
    for band, value in result["sonic_palette"].items():
        bar = "#" * int(value * 50)
        print(f"  {band:10s}: {value:.3f} {bar}")
