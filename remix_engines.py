"""
VampNet Remix Engine on Modal (Cloud GPU)

Masked acoustic token modeling: tokenizes audio with a neural codec,
masks random chunks, and regenerates them — producing discrete, alien
mutations rather than blended interpolations.

Usage:
    modal run remix_engines.py --download-models
    modal run remix_engines.py --vampnet --remix-id <uuid> --key <base64>

Cost: A10G 24GB @ ~$1.10/hr. Typical VampNet remix: 1-3 minutes.
"""

import modal
import json

app = modal.App("vampnet-remix-engine")

vampnet_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libsndfile1", "build-essential")
    .pip_install("numpy==1.23.5", "Cython")
    .pip_install("torch==2.4.1", index_url="https://download.pytorch.org/whl/cu121")
    .pip_install("git+https://github.com/CPJKU/madmom.git@0551aa8")
    .pip_install(
        "git+https://github.com/hugofloresgarcia/lac.git",
        "git+https://github.com/hugofloresgarcia/audiotools.git",
        "git+https://github.com/hugofloresgarcia/wavebeat",
    )
    .pip_install("git+https://github.com/hugofloresgarcia/vampnet.git")
    .pip_install("cryptography>=41.0.0")
    # vampnet's __init__.py reads DEFAULT_HF_MODEL_REPO from its parent.parent;
    # pip install puts it at site-packages level which doesn't have this file.
    .run_commands("echo 'hugggof/vampnet' > /usr/local/lib/python3.11/site-packages/DEFAULT_HF_MODEL_REPO")
)

volume = modal.Volume.from_name("vampnet-models", create_if_missing=True)
VOL = "/vol"

VAMPNET_MODEL_DIR = f"{VOL}/models/vampnet"

VAMPNET_REPO_ID = "hugggof/vampnet"
VAMPNET_CHECKPOINT_FILES = ["codec.pth", "coarse.pth", "c2f.pth", "wavebeat.pth"]


def decrypt_file_aes_gcm(encrypted_bytes: bytes, iv_b64: str, key_b64: str) -> bytes:
    """Decrypt AES-256-GCM encrypted audio. Matches Web Crypto API from crypto.ts."""
    import base64
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    key = base64.b64decode(key_b64)
    iv = base64.b64decode(iv_b64)
    aesgcm = AESGCM(key)
    return aesgcm.decrypt(iv, encrypted_bytes, None)


@app.function(
    image=vampnet_image,
    volumes={VOL: volume},
    timeout=300,
)
def download_vampnet_models():
    """Download VampNet checkpoints from HuggingFace to the shared volume."""
    from pathlib import Path
    from huggingface_hub import hf_hub_download

    model_dir = Path(VAMPNET_MODEL_DIR)
    model_dir.mkdir(parents=True, exist_ok=True)

    for filename in VAMPNET_CHECKPOINT_FILES:
        dest = model_dir / filename
        if dest.exists():
            print(f"  Already cached: {filename} ({dest.stat().st_size / 1e6:.1f} MB)")
            continue

        print(f"  Downloading {filename} from {VAMPNET_REPO_ID}...")
        downloaded = hf_hub_download(
            repo_id=VAMPNET_REPO_ID,
            filename=filename,
            local_dir=str(model_dir),
        )
        downloaded_path = Path(downloaded)
        # hf_hub_download may nest inside local_dir; move to flat if needed
        if downloaded_path != dest and downloaded_path.exists():
            from shutil import move
            move(str(downloaded_path), str(dest))
        print(f"  Saved: {filename} ({dest.stat().st_size / 1e6:.1f} MB)")

    volume.commit()
    print(f"\n[vampnet] All checkpoints cached at {VAMPNET_MODEL_DIR}")

    # List final state
    for f in sorted(model_dir.iterdir()):
        print(f"  {f.name}: {f.stat().st_size / 1e6:.1f} MB")


@app.function(
    image=vampnet_image,
    gpu="A10G",
    timeout=600,
    volumes={VOL: volume},
)
def remix_vampnet(
    remix_id: str,
    session_key_b64: str,
    periodic_prompt: int = 7,
    upper_codebook_mask: int = 3,
    onset_mask_width: int = 0,
    temperature: float = 1.0,
    feedback_steps: int = 1,
    seed: int = 42,
):
    """VampNet remix: tokenize audio, mask chunks, regenerate with masked token modeling."""
    import shutil
    import uuid as uuid_mod
    from pathlib import Path

    import torch
    import numpy as np

    device = "cuda"
    model_dir = Path(VAMPNET_MODEL_DIR)

    # --- Verify checkpoints exist ---
    for filename in VAMPNET_CHECKPOINT_FILES:
        if not (model_dir / filename).exists():
            return {
                "status": "failed",
                "error": f"Checkpoint {filename} not found. Run --download-models first.",
            }

    # --- Load encrypted input audio ---
    remix_dir = Path(f"{VOL}/remix/{remix_id}")
    enc_path = remix_dir / "input.enc"
    meta_path = remix_dir / "meta.json"

    if not enc_path.exists() or not meta_path.exists():
        return {"status": "failed", "error": "Input audio not found on volume."}

    meta = json.loads(meta_path.read_text())

    # --- Decrypt ---
    print(f"[vampnet] Decrypting input audio...")
    decrypted = decrypt_file_aes_gcm(
        enc_path.read_bytes(), meta["iv"], session_key_b64
    )
    audio_path = remix_dir / meta["original_name"]
    audio_path.write_bytes(decrypted)
    print(f"[vampnet] Decrypted: {meta['original_name']} ({len(decrypted)} bytes)")

    # --- Load audio via audiotools ---
    print(f"[vampnet] Loading audio...")
    from audiotools import AudioSignal

    signal = AudioSignal(str(audio_path))
    # Resample to 44100 if needed (VampNet codec expects 44.1k)
    if signal.sample_rate != 44100:
        signal = signal.resample(44100)

    is_stereo = signal.num_channels > 1
    print(f"[vampnet] Audio loaded: {signal.duration:.1f}s, {signal.sample_rate}Hz, {'stereo' if is_stereo else 'mono'}")

    # Split stereo into separate channels for independent VampNet processing
    if is_stereo:
        audio_data = signal.audio_data  # (batch, channels, samples)
        left_signal = AudioSignal(audio_data[:, 0:1, :], sample_rate=44100)
        right_signal = AudioSignal(audio_data[:, 1:2, :], sample_rate=44100)
        channels_to_process = [("L", left_signal), ("R", right_signal)]
    else:
        channels_to_process = [("mono", signal)]

    # --- Build VampNet interface ---
    print(f"[vampnet] Loading VampNet models...")
    from vampnet.interface import Interface

    interface = Interface(
        coarse_ckpt=str(model_dir / "coarse.pth"),
        coarse2fine_ckpt=str(model_dir / "c2f.pth"),
        codec_ckpt=str(model_dir / "codec.pth"),
        wavebeat_ckpt=str(model_dir / "wavebeat.pth"),
        device=device,
    )
    print(f"[vampnet] Models loaded.")

    # --- Process each channel through VampNet with same seed ---
    output_channels = []
    for ch_name, ch_signal in channels_to_process:
        print(f"[vampnet] Processing channel {ch_name}...")

        # Reset seed per channel so mask pattern is consistent
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

        ch_signal = ch_signal.to(device)
        codes = interface.encode(ch_signal)
        print(f"[vampnet] {ch_name}: Token shape: {codes.shape}")

        print(f"[vampnet] {ch_name}: Building mask (periodic_prompt={periodic_prompt}, upper_codebook_mask={upper_codebook_mask}, onset_mask_width={onset_mask_width})...")
        mask = interface.build_mask(
            codes,
            ch_signal,
            periodic_prompt=periodic_prompt,
            upper_codebook_mask=upper_codebook_mask,
            onset_mask_width=onset_mask_width,
        )

        print(f"[vampnet] {ch_name}: Generating (temperature={temperature}, feedback_steps={feedback_steps})...")
        output_codes = interface.vamp(
            codes,
            mask,
            feedback_steps=feedback_steps,
            temperature=temperature,
            typical_filtering=True,
        )

        print(f"[vampnet] {ch_name}: Decoding...")
        out = interface.decode(output_codes)
        output_channels.append(out.cpu().audio_data.squeeze(0).numpy().squeeze())

    # --- Combine channels and save ---
    import soundfile as sf

    gen_id = str(uuid_mod.uuid4())
    gen_dir = Path(f"{VOL}/generations")
    gen_dir.mkdir(parents=True, exist_ok=True)
    output_path = gen_dir / f"{gen_id}.wav"

    if len(output_channels) == 2:
        stereo = np.stack(output_channels)  # (2, samples)
        sf.write(str(output_path), stereo.T, 44100)
        print(f"[vampnet] Saved TRUE STEREO: {output_path}")
    else:
        mono = output_channels[0]
        stereo = np.stack([mono, mono])
        sf.write(str(output_path), stereo.T, 44100)
        print(f"[vampnet] Saved dual-mono (mono input): {output_path}")

    # --- Delete input audio (privacy) ---
    print(f"[vampnet] Deleting input audio...")
    if remix_dir.exists():
        shutil.rmtree(remix_dir)

    volume.commit()
    file_size = output_path.stat().st_size
    print(f"[vampnet] Complete: {output_path} ({file_size / 1e6:.1f} MB)")

    return {
        "status": "completed",
        "generation_id": gen_id,
        "output_path": str(output_path),
        "file_size": file_size,
        "true_stereo": is_stereo,
    }


@app.function(
    image=vampnet_image,
    gpu="A10G",
    timeout=600,
    volumes={VOL: volume},
)
def resonaet_transform(
    job_id: str,
    periodic_prompt: int = 7,
    upper_codebook_mask: int = 3,
    onset_mask_width: int = 0,
    temperature: float = 1.0,
    feedback_steps: int = 1,
    seed: int = 42,
) -> dict:
    """VampNet transform for Resonaet: plain WAV in → WAV out, no encryption."""
    from pathlib import Path

    import torch
    import numpy as np

    device = "cuda"
    model_dir = Path(VAMPNET_MODEL_DIR)

    # --- Verify checkpoints ---
    for filename in VAMPNET_CHECKPOINT_FILES:
        if not (model_dir / filename).exists():
            return {
                "status": "failed",
                "error": f"Checkpoint {filename} not found. Run --download-models first.",
            }

    # --- Read input WAV ---
    job_dir = Path(f"{VOL}/resonaet/{job_id}")
    input_path = job_dir / "input.wav"

    if not input_path.exists():
        return {"status": "failed", "error": f"Input not found: {input_path}"}

    print(f"[resonaet] Loading {input_path}...")
    from audiotools import AudioSignal

    signal = AudioSignal(str(input_path))
    if signal.sample_rate != 44100:
        signal = signal.resample(44100)

    is_stereo = signal.num_channels > 1
    print(f"[resonaet] Audio: {signal.duration:.1f}s, {signal.sample_rate}Hz, {'stereo' if is_stereo else 'mono'}")

    # Split stereo into separate channels for independent VampNet processing
    if is_stereo:
        audio_data = signal.audio_data  # (batch, channels, samples)
        left_signal = AudioSignal(audio_data[:, 0:1, :], sample_rate=44100)
        right_signal = AudioSignal(audio_data[:, 1:2, :], sample_rate=44100)
        channels_to_process = [("L", left_signal), ("R", right_signal)]
    else:
        channels_to_process = [("mono", signal)]

    # --- Build VampNet interface ---
    print(f"[resonaet] Loading VampNet models...")
    from vampnet.interface import Interface

    interface = Interface(
        coarse_ckpt=str(model_dir / "coarse.pth"),
        coarse2fine_ckpt=str(model_dir / "c2f.pth"),
        codec_ckpt=str(model_dir / "codec.pth"),
        wavebeat_ckpt=str(model_dir / "wavebeat.pth"),
        device=device,
    )

    # --- Process each channel through VampNet with same seed ---
    output_channels = []
    for ch_name, ch_signal in channels_to_process:
        print(f"[resonaet] Processing channel {ch_name}...")

        # Reset seed per channel so mask pattern is consistent
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

        ch_signal = ch_signal.to(device)
        codes = interface.encode(ch_signal)

        print(f"[resonaet] {ch_name}: Masking (periodic_prompt={periodic_prompt}, upper_codebook_mask={upper_codebook_mask})...")
        mask = interface.build_mask(
            codes,
            ch_signal,
            periodic_prompt=periodic_prompt,
            upper_codebook_mask=upper_codebook_mask,
            onset_mask_width=onset_mask_width,
        )

        print(f"[resonaet] {ch_name}: Generating (temperature={temperature})...")
        output_codes = interface.vamp(
            codes,
            mask,
            feedback_steps=feedback_steps,
            temperature=temperature,
            typical_filtering=True,
        )

        print(f"[resonaet] {ch_name}: Decoding...")
        out = interface.decode(output_codes)
        output_channels.append(out.cpu().audio_data.squeeze(0).numpy().squeeze())

    # --- Combine channels and save ---
    import soundfile as sf

    output_path = job_dir / "output.wav"
    if len(output_channels) == 2:
        stereo = np.stack(output_channels)  # (2, samples)
        sf.write(str(output_path), stereo.T, 44100)
        print(f"[resonaet] Saved TRUE STEREO (L and R processed independently)")
    else:
        mono = output_channels[0]
        stereo = np.stack([mono, mono])
        sf.write(str(output_path), stereo.T, 44100)
        print(f"[resonaet] Saved dual-mono (mono input)")

    volume.commit()
    file_size = output_path.stat().st_size
    print(f"[resonaet] Complete: {output_path} ({file_size / 1e6:.1f} MB)")

    return {"status": "completed", "file_size": file_size, "true_stereo": is_stereo}


@app.local_entrypoint()
def main(
    vampnet: bool = False,
    resonaet: bool = False,
    remix_id: str = None,
    job_id: str = None,
    key: str = None,
    prompt: str = None,
    periodic_prompt: int = 7,
    upper_codebook_mask: int = 3,
    onset_mask_width: int = 0,
    temperature: float = 1.0,
    feedback_steps: int = 1,
    seed: int = 42,
    download_models: bool = False,
):
    """
    VampNet Remix Engine on Modal.
    Typically called programmatically, not directly.
    """
    if download_models:
        download_vampnet_models.remote()
        return

    if vampnet and remix_id and key:
        result = remix_vampnet.remote(
            remix_id=remix_id,
            session_key_b64=key,
            periodic_prompt=periodic_prompt,
            upper_codebook_mask=upper_codebook_mask,
            onset_mask_width=onset_mask_width,
            temperature=temperature,
            feedback_steps=feedback_steps,
            seed=seed,
        )
        print(json.dumps(result))
        return

    if resonaet and job_id:
        result = resonaet_transform.remote(
            job_id=job_id,
            periodic_prompt=periodic_prompt,
            upper_codebook_mask=upper_codebook_mask,
            onset_mask_width=onset_mask_width,
            temperature=temperature,
            feedback_steps=feedback_steps,
            seed=seed,
        )
        print(json.dumps(result))
        return

    print("Usage:")
    print("  modal run remix_engines.py --download-models")
    print("  modal run remix_engines.py --vampnet --remix-id <uuid> --key <base64> --periodic-prompt 7 --temperature 1.0")
    print("  modal run remix_engines.py --resonaet --job-id <uuid> --periodic-prompt 7 --temperature 1.0")
