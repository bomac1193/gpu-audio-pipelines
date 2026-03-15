"""
Stable Audio Open LoRA Training + Generation on Modal (Cloud GPU)

Fine-tunes a LoRA adapter on Stable Audio Open 1.0 using your songs.
Audio is encrypted client-side, decrypted only inside the GPU container,
trained, then permanently deleted.

Usage:
    modal run lora_train.py --job-id <uuid> --key <base64-session-key>
    modal run lora_train.py --generate --job-id <uuid> --prompt "ambient pad"
    modal run lora_train.py --list
    modal run lora_train.py --download --job-id <uuid>

Cost: A10G 24GB @ ~$1.10/hr. Typical LoRA training: 1-3 hours = $1-3.
"""

import modal
import json

app = modal.App("lora-training")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1", "git")
    .pip_install(
        "torch==2.4.1",
        "torchaudio==2.4.1",
        "numpy>=1.24.0",
        "librosa>=0.10.1",
        "soundfile>=0.12.1",
        "transformers>=4.36.0",
        "diffusers>=0.27.0",
        "accelerate>=0.27.0",
        "peft>=0.9.0",
        "cryptography>=41.0.0",
        "safetensors>=0.4.0",
        "einops>=0.7.0",
        "torchsde>=0.2.6",
    )
)

volume = modal.Volume.from_name("lora-training", create_if_missing=True)
VOL = "/vol"

HF_MODEL_ID = "stabilityai/stable-audio-open-1.0"

LORA_CONFIG = {
    "rank": 16,
    "alpha": 32,
    "dropout": 0.05,
    "target_modules": ["to_q", "to_k", "to_v", "to_out.0"],
}

TRAINING_DEFAULTS = {
    "learning_rate": 1e-4,
    "num_steps": 1000,
    "batch_size": 1,
    "gradient_accumulation_steps": 4,
    "max_audio_duration": 47.0,
    "sample_rate": 44100,
    "save_every": 250,
}


def decrypt_file_aes_gcm(encrypted_bytes: bytes, iv_b64: str, key_b64: str) -> bytes:
    """Decrypt AES-256-GCM encrypted audio. Matches Web Crypto API from crypto.ts."""
    import base64
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    key = base64.b64decode(key_b64)
    iv = base64.b64decode(iv_b64)
    aesgcm = AESGCM(key)
    return aesgcm.decrypt(iv, encrypted_bytes, None)


def load_audio_dataset(audio_dir, sample_rate=44100, max_duration=47.0, num_channels=2):
    """Load and preprocess audio files into training-ready stereo tensors."""
    import torch
    import torchaudio
    from pathlib import Path

    max_samples = int(max_duration * sample_rate)
    waveforms = []

    for audio_path in sorted(Path(audio_dir).glob("*")):
        if audio_path.suffix.lower() not in (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"):
            continue

        try:
            waveform, sr = torchaudio.load(str(audio_path))

            if sr != sample_rate:
                resampler = torchaudio.transforms.Resample(sr, sample_rate)
                waveform = resampler(waveform)

            # Convert to target channel count (stereo for Stable Audio Open)
            if waveform.shape[0] == 1 and num_channels == 2:
                waveform = waveform.repeat(2, 1)
            elif waveform.shape[0] > num_channels:
                waveform = waveform[:num_channels]

            if waveform.shape[1] > max_samples:
                num_chunks = waveform.shape[1] // max_samples
                for i in range(num_chunks):
                    chunk = waveform[:, i * max_samples : (i + 1) * max_samples]
                    waveforms.append(chunk)
                remainder = waveform[:, num_chunks * max_samples :]
                if remainder.shape[1] > sample_rate * 5:
                    padded = torch.zeros(num_channels, max_samples)
                    padded[:, : remainder.shape[1]] = remainder
                    waveforms.append(padded)
            else:
                padded = torch.zeros(num_channels, max_samples)
                padded[:, : waveform.shape[1]] = waveform
                waveforms.append(padded)

            print(f"  Loaded: {audio_path.name} ({waveform.shape[1] / sample_rate:.1f}s)")
        except Exception as e:
            print(f"  SKIP: {audio_path.name} ({e})")

    if not waveforms:
        return None

    return torch.stack(waveforms)


@app.function(
    image=image,
    gpu="A10G",
    timeout=10800,
    volumes={VOL: volume},
    secrets=[modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])],
)
def train_lora(job_id: str, session_key_b64: str, override_steps: int = None):
    """Decrypt audio -> fine-tune LoRA on Stable Audio Open -> export -> delete audio."""
    import os
    import shutil
    import traceback
    from pathlib import Path
    from datetime import datetime

    import torch
    import torch.nn.functional as F
    from diffusers import StableAudioPipeline
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import save_file

    job_dir = Path(f"{VOL}/jobs/{job_id}")
    audio_dir = job_dir / "audio"
    model_dir = job_dir / "model"
    manifest_path = job_dir / "manifest.json"
    training_log = []

    def log(msg):
        print(f"[lora] {msg}")
        training_log.append(f"{datetime.utcnow().isoformat()} | {msg}")

    def fail(error_msg):
        """Write failure status and commit volume."""
        log(f"ERROR: {error_msg}")
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "status.json").write_text(json.dumps({
            "status": "failed", "error": error_msg
        }))
        if training_log:
            (job_dir / "training.log").write_text("\n".join(training_log))
        volume.commit()
        return {"status": "failed", "error": error_msg}

    try:
        return _train_lora_inner(
            job_id, session_key_b64, job_dir, audio_dir, model_dir,
            manifest_path, training_log, log, fail, override_steps=override_steps
        )
    except Exception as e:
        tb = traceback.format_exc()
        log(f"UNHANDLED EXCEPTION: {tb}")
        return fail(f"Unexpected error: {str(e)[:300]}")


def _train_lora_inner(job_id, session_key_b64, job_dir, audio_dir, model_dir,
                      manifest_path, training_log, log, fail, override_steps=None):
    """Inner training logic (wrapped by train_lora for error safety)."""
    import os
    import shutil
    from pathlib import Path
    from datetime import datetime

    import torch
    import torch.nn.functional as F
    from diffusers import StableAudioPipeline
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import save_file

    if not manifest_path.exists():
        return fail("No manifest found. Upload files first.")

    manifest = json.loads(manifest_path.read_text())
    encrypted_files = manifest.get("files", [])

    if not encrypted_files:
        return fail("No files in manifest.")

    # --- Step 1: Decrypt ---
    log(f"Decrypting {len(encrypted_files)} files...")
    audio_dir.mkdir(parents=True, exist_ok=True)
    decrypt_failures = 0

    for file_info in encrypted_files:
        enc_path = job_dir / "encrypted" / file_info["encrypted_name"]
        if not enc_path.exists():
            log(f"SKIP: {file_info['original_name']} (encrypted file missing)")
            decrypt_failures += 1
            continue

        try:
            decrypted = decrypt_file_aes_gcm(
                enc_path.read_bytes(), file_info["iv"], session_key_b64
            )
            out_path = audio_dir / file_info["original_name"]
            out_path.write_bytes(decrypted)
            log(f"Decrypted: {file_info['original_name']} ({len(decrypted)} bytes)")
        except Exception as e:
            log(f"DECRYPT FAILED: {file_info['original_name']} ({e})")
            decrypt_failures += 1

    if decrypt_failures == len(encrypted_files):
        return fail("All files failed to decrypt. Check session key.")

    # --- Step 2: Load audio dataset ---
    log("Loading audio dataset...")
    dataset = load_audio_dataset(
        audio_dir,
        sample_rate=TRAINING_DEFAULTS["sample_rate"],
        max_duration=TRAINING_DEFAULTS["max_audio_duration"],
        num_channels=2,
    )

    if dataset is None or len(dataset) == 0:
        return fail("No valid audio files after decryption.")

    log(f"Dataset: {len(dataset)} chunks, shape {dataset.shape}")

    # --- Step 3: Load Stable Audio Open + attach LoRA ---
    log("Loading Stable Audio Open 1.0...")
    hf_token = os.environ.get("HF_TOKEN")
    device = "cuda"

    pipe = StableAudioPipeline.from_pretrained(
        HF_MODEL_ID,
        torch_dtype=torch.float16,
        token=hf_token,
    )

    # Freeze everything
    pipe.transformer.requires_grad_(False)
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    if hasattr(pipe, "projection_model"):
        pipe.projection_model.requires_grad_(False)

    # Attach LoRA to the transformer (DiT)
    lora_config = LoraConfig(
        r=LORA_CONFIG["rank"],
        lora_alpha=LORA_CONFIG["alpha"],
        lora_dropout=LORA_CONFIG["dropout"],
        target_modules=LORA_CONFIG["target_modules"],
        bias="none",
    )

    pipe.transformer = get_peft_model(pipe.transformer, lora_config)
    pipe.transformer.print_trainable_parameters()
    pipe.to(device)

    # --- Step 4: Encode audio to latents ---
    log("Encoding audio to latent space...")
    dataset = dataset.to(device, dtype=torch.float16)

    with torch.no_grad():
        latents_list = []
        for i in range(len(dataset)):
            audio_input = dataset[i : i + 1]  # (1, channels, samples)
            encoded = pipe.vae.encode(audio_input)

            # Handle different VAE return types
            if hasattr(encoded, "latent_dist"):
                latent = encoded.latent_dist.sample()
            elif hasattr(encoded, "sample"):
                latent = encoded.sample if not callable(encoded.sample) else encoded.sample()
            elif isinstance(encoded, tuple):
                latent = encoded[0]
            else:
                latent = encoded

            # Apply scaling factor if available
            if hasattr(pipe.vae.config, "scaling_factor") and pipe.vae.config.scaling_factor:
                latent = latent * pipe.vae.config.scaling_factor

            latents_list.append(latent)
        all_latents = torch.cat(latents_list, dim=0)

    log(f"Encoded {len(all_latents)} latent representations, shape {all_latents.shape}")

    # --- Step 5: Prepare text conditioning ---
    # Follow the exact same flow as StableAudioPipeline.__call__
    log("Preparing conditioning...")
    with torch.no_grad():
        # Encode text (empty prompt for unconditional LoRA training)
        text_inputs = pipe.tokenizer(
            [""],
            padding="max_length",
            max_length=pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).to(device)

        text_hidden_states = pipe.text_encoder(text_inputs.input_ids)[0]
        log(f"Text encoder output: {text_hidden_states.shape}")

        # Run projection model (required — produces global_hidden_states
        # which the transformer uses unconditionally).
        # Inspect the forward signature to pass only accepted kwargs.
        import inspect
        proj_sig = inspect.signature(pipe.projection_model.forward)
        proj_params = list(proj_sig.parameters.keys())
        log(f"Projection model params: {proj_params}")

        proj_kwargs = {"text_hidden_states": text_hidden_states}

        # Handle timing params (naming varies across diffusers versions)
        start_val = torch.tensor([0.0], device=device, dtype=torch.float16)
        end_val = torch.tensor(
            [TRAINING_DEFAULTS["max_audio_duration"]], device=device, dtype=torch.float16
        )
        if "start_seconds" in proj_params:
            proj_kwargs["start_seconds"] = start_val
        elif "seconds_start" in proj_params:
            proj_kwargs["seconds_start"] = start_val
        if "end_seconds" in proj_params:
            proj_kwargs["end_seconds"] = end_val
        elif "seconds_total" in proj_params:
            proj_kwargs["seconds_total"] = end_val
        if "attention_mask" in proj_params:
            proj_kwargs["attention_mask"] = text_inputs.attention_mask

        projection_output = pipe.projection_model(**proj_kwargs)

        # Log all output attributes so we know what's available
        if hasattr(projection_output, "__dict__"):
            out_keys = [k for k in projection_output.__dict__ if not k.startswith("_")]
            log(f"Projection output attrs: {out_keys}")
        elif hasattr(projection_output, "_fields"):
            log(f"Projection output fields: {projection_output._fields}")

        # Extract outputs — handle multiple diffusers versions
        if hasattr(projection_output, "__dict__"):
            out_keys = [k for k in projection_output.__dict__ if not k.startswith("_")]
            log(f"Projection output attrs: {out_keys}")

        # Projected text embeddings
        encoder_hidden_states = getattr(
            projection_output, "text_hidden_states",
            getattr(projection_output, "hidden_states", text_hidden_states)
        )

        # Global conditioning — diffusers 0.36+ returns separate time embeddings
        # that must be concatenated (matching StableAudioPipeline.__call__)
        global_hidden_states = getattr(projection_output, "global_cond", None)
        if global_hidden_states is None:
            # Construct from time embeddings (diffusers 0.36+)
            ss = getattr(projection_output, "seconds_start_hidden_states", None)
            se = getattr(projection_output, "seconds_end_hidden_states", None)
            if ss is not None and se is not None:
                global_hidden_states = torch.cat([ss, se], dim=-1)
                log(f"Built global_hidden_states from time embeds: "
                    f"start={ss.shape}, end={se.shape} -> {global_hidden_states.shape}")

        if global_hidden_states is None:
            return fail("Could not construct global_hidden_states from projection output.")

        # Attention mask — not always present in projection output
        encoder_attention_mask = getattr(projection_output, "attention_mask", None)
        if encoder_attention_mask is None:
            encoder_attention_mask = text_inputs.attention_mask
        # SDPA requires bool or float mask, tokenizer returns long
        encoder_attention_mask = encoder_attention_mask.bool()

        log(f"Conditioning ready: encoder_hs={encoder_hidden_states.shape}, "
            f"global_hs={global_hidden_states.shape}, "
            f"attn_mask={encoder_attention_mask.shape}")

    # --- Step 6: Prepare rotary embeddings ---
    rotary_embedding = None
    try:
        from diffusers.models.embeddings import get_1d_rotary_pos_embed

        rotary_embed_dim = pipe.transformer.config.attention_head_dim // 2
        latent_time_dim = all_latents.shape[-1]
        # +1 for the global conditioning token prepended in the transformer
        seq_len = latent_time_dim + 1
        rotary_embedding = get_1d_rotary_pos_embed(
            rotary_embed_dim,
            seq_len,
            use_real=True,
        )
        log(f"Latent time dim={latent_time_dim}, rotary seq_len={seq_len}")
        if isinstance(rotary_embedding, tuple):
            rotary_embedding = tuple(r.to(device, dtype=torch.float16) for r in rotary_embedding)
        elif isinstance(rotary_embedding, torch.Tensor):
            rotary_embedding = rotary_embedding.to(device, dtype=torch.float16)
        log(f"Rotary embeddings computed (dim={rotary_embed_dim})")
    except Exception as e:
        log(f"Rotary embedding computation failed ({e}), will pass None")

    # --- Step 7: Training loop ---
    log("Starting LoRA fine-tuning...")
    optimizer = torch.optim.AdamW(
        [p for p in pipe.transformer.parameters() if p.requires_grad],
        lr=TRAINING_DEFAULTS["learning_rate"],
        weight_decay=0.01,
    )

    scheduler = pipe.scheduler
    num_steps = override_steps if override_steps else TRAINING_DEFAULTS["num_steps"]
    grad_accum = TRAINING_DEFAULTS["gradient_accumulation_steps"]
    model_dir.mkdir(parents=True, exist_ok=True)

    pipe.transformer.train()

    last_loss = 0.0
    for step in range(num_steps):
        idx = step % len(all_latents)
        latent = all_latents[idx : idx + 1]

        # Sample random timestep
        timesteps = torch.randint(
            0, scheduler.config.num_train_timesteps, (1,), device=device
        ).long()

        # Add noise
        noise = torch.randn_like(latent)
        noisy_latent = scheduler.add_noise(latent, noise, timesteps)

        # Forward pass — match StableAudioPipeline exactly:
        # return_dict=False returns tuple, [0] = sample
        noise_pred = pipe.transformer(
            noisy_latent,
            timestep=timesteps,
            encoder_hidden_states=encoder_hidden_states,
            global_hidden_states=global_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            rotary_embedding=rotary_embedding,
            return_dict=False,
        )[0]

        # MSE loss
        loss = F.mse_loss(noise_pred, noise)
        loss = loss / grad_accum
        loss.backward()
        last_loss = loss.item() * grad_accum

        if (step + 1) % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in pipe.transformer.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()
            optimizer.zero_grad()

        if step % 50 == 0:
            log(f"Step {step}/{num_steps} | Loss: {last_loss:.4f}")

        if step > 0 and step % TRAINING_DEFAULTS["save_every"] == 0:
            checkpoint_path = model_dir / f"checkpoint-{step}"
            pipe.transformer.save_pretrained(str(checkpoint_path))
            volume.commit()
            log(f"Checkpoint saved at step {step}")

    # --- Step 8: Save final LoRA weights ---
    log("Saving final LoRA weights...")

    # Save as PEFT adapter (produces adapter_config.json + adapter_model.safetensors)
    final_path = model_dir / "lora_adapter"
    pipe.transformer.save_pretrained(str(final_path))

    # Verify PEFT adapter format
    adapter_config = final_path / "adapter_config.json"
    if adapter_config.exists():
        log(f"PEFT adapter saved: {adapter_config}")
    else:
        log("WARNING: adapter_config.json not found — PeftModel.from_pretrained may fail")
        # Fallback: write config manually
        import json as json_mod
        config_data = {
            "base_model_name_or_path": HF_MODEL_ID,
            "peft_type": "LORA",
            "r": LORA_CONFIG["rank"],
            "lora_alpha": LORA_CONFIG["alpha"],
            "lora_dropout": LORA_CONFIG["dropout"],
            "target_modules": LORA_CONFIG["target_modules"],
            "bias": "none",
            "task_type": None,
        }
        adapter_config.write_text(json_mod.dumps(config_data, indent=2))
        log("Wrote fallback adapter_config.json")

    # Also save as safetensors for portability / manual download
    lora_state_dict = {
        k: v for k, v in pipe.transformer.state_dict().items() if "lora" in k
    }
    safetensors_path = model_dir / "lora_weights.safetensors"
    save_file(lora_state_dict, str(safetensors_path))

    model_meta = {
        "job_id": job_id,
        "base_model": HF_MODEL_ID,
        "model_type": "lora",
        "lora_rank": LORA_CONFIG["rank"],
        "lora_alpha": LORA_CONFIG["alpha"],
        "target_modules": LORA_CONFIG["target_modules"],
        "num_steps": num_steps,
        "learning_rate": TRAINING_DEFAULTS["learning_rate"],
        "file_count": len(encrypted_files),
        "dataset_chunks": len(all_latents),
        "final_loss": float(last_loss),
        "created_at": datetime.utcnow().isoformat(),
        "status": "completed",
    }
    (model_dir / "metadata.json").write_text(json.dumps(model_meta, indent=2))
    log(f"LoRA weights saved ({safetensors_path.stat().st_size / 1e6:.1f} MB)")

    # --- Step 9: Delete audio permanently ---
    log("Deleting audio files permanently...")
    deleted_at = datetime.utcnow().isoformat()

    if audio_dir.exists():
        shutil.rmtree(audio_dir)
        log("Deleted decrypted audio")

    enc_dir = job_dir / "encrypted"
    if enc_dir.exists():
        shutil.rmtree(enc_dir)
        log("Deleted encrypted audio")

    # Write status file for polling
    status_data = {
        "status": "completed",
        "lora_model_path": str(final_path),
        "safetensors_path": str(safetensors_path),
        "audio_deleted_at": deleted_at,
        "file_count": len(encrypted_files),
        "dataset_chunks": len(all_latents),
        "final_loss": float(last_loss),
    }
    (job_dir / "status.json").write_text(json.dumps(status_data, indent=2))

    (job_dir / "training.log").write_text("\n".join(training_log))
    volume.commit()

    log(f"Training complete. Audio deleted at {deleted_at}")
    return status_data


@app.function(
    image=image,
    gpu="A10G",
    timeout=600,
    volumes={VOL: volume},
    secrets=[modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])],
)
def generate_with_lora(job_id: str, prompt: str, duration_seconds: float = 10.0, seed: int = 42):
    """Generate audio using Stable Audio Open with a trained LoRA adapter."""
    import os
    import uuid as uuid_mod
    from pathlib import Path
    from datetime import datetime

    import torch
    import torchaudio
    from diffusers import StableAudioPipeline
    from peft import PeftModel

    hf_token = os.environ.get("HF_TOKEN")
    device = "cuda"

    # Load base pipeline
    print(f"[generate] Loading Stable Audio Open...")
    pipe = StableAudioPipeline.from_pretrained(
        HF_MODEL_ID,
        torch_dtype=torch.float16,
        token=hf_token,
    )

    # Load LoRA adapter
    adapter_path = Path(f"{VOL}/jobs/{job_id}/model/lora_adapter")
    if not adapter_path.exists():
        return {"status": "failed", "error": f"LoRA adapter not found for job {job_id}"}

    print(f"[generate] Loading LoRA adapter from {adapter_path}...")
    pipe.transformer = PeftModel.from_pretrained(
        pipe.transformer, str(adapter_path)
    )
    pipe.to(device)

    # Generate
    print(f"[generate] Generating: '{prompt}' ({duration_seconds}s, seed={seed})")
    generator = torch.Generator(device).manual_seed(seed)

    output = pipe(
        prompt=prompt,
        audio_end_in_s=duration_seconds,
        num_inference_steps=100,
        generator=generator,
    )

    audio = output.audios[0]

    # Save to volume
    gen_id = str(uuid_mod.uuid4())
    gen_dir = Path(f"{VOL}/generations")
    gen_dir.mkdir(parents=True, exist_ok=True)
    output_path = gen_dir / f"{gen_id}.wav"

    # Handle different audio return types
    import numpy as np
    import soundfile as sf

    if isinstance(audio, torch.Tensor):
        audio_np = audio.cpu().float().numpy()
    elif isinstance(audio, np.ndarray):
        audio_np = audio
    else:
        audio_np = np.array(audio)

    # torchaudio expects (channels, samples), soundfile expects (samples, channels)
    # Stable Audio returns (samples,) or (samples, channels) or (channels, samples)
    if audio_np.ndim == 1:
        # Mono: (samples,) -> write directly
        sf.write(str(output_path), audio_np, 44100)
    elif audio_np.ndim == 2:
        # Check orientation: if first dim is small (1-8), it's (channels, samples)
        if audio_np.shape[0] <= 8 and audio_np.shape[1] > audio_np.shape[0]:
            sf.write(str(output_path), audio_np.T, 44100)  # transpose to (samples, channels)
        else:
            sf.write(str(output_path), audio_np, 44100)  # already (samples, channels)
    else:
        # 3D or higher — squeeze and write
        audio_np = audio_np.squeeze()
        sf.write(str(output_path), audio_np if audio_np.ndim <= 2 else audio_np[0], 44100)

    volume.commit()

    file_size = output_path.stat().st_size
    print(f"[generate] Saved: {output_path} ({file_size / 1e6:.1f} MB)")

    return {
        "status": "completed",
        "generation_id": gen_id,
        "output_path": str(output_path),
        "file_size": file_size,
    }


@app.function(image=image, volumes={VOL: volume}, timeout=300)
def upload_encrypted_files(job_id: str, files_data: list[dict]):
    """Receive encrypted file data and save to volume."""
    import base64
    from pathlib import Path

    job_dir = Path(f"{VOL}/jobs/{job_id}")
    enc_dir = job_dir / "encrypted"
    enc_dir.mkdir(parents=True, exist_ok=True)

    manifest_files = []

    for f in files_data:
        enc_path = enc_dir / f["encrypted_name"]
        enc_path.write_bytes(base64.b64decode(f["data_b64"]))
        manifest_files.append({
            "encrypted_name": f["encrypted_name"],
            "original_name": f["original_name"],
            "iv": f["iv"],
            "size": f["size"],
        })
        print(f"  Saved: {f['original_name']} -> {f['encrypted_name']}")

    manifest = {
        "job_id": job_id,
        "files": manifest_files,
        "file_count": len(manifest_files),
    }
    (job_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    volume.commit()
    print(f"Uploaded {len(manifest_files)} encrypted files for job {job_id}")
    return {"uploaded": len(manifest_files)}


@app.function(image=image, volumes={VOL: volume}, timeout=120)
def get_job_status(job_id: str):
    """Check status of a training job from the volume."""
    from pathlib import Path

    job_dir = Path(f"{VOL}/jobs/{job_id}")

    if not job_dir.exists():
        return {"status": "not_found"}

    # Check for status.json (written by train_lora on completion/failure)
    status_path = job_dir / "status.json"
    if status_path.exists():
        return json.loads(status_path.read_text())

    # Check for model metadata
    meta_path = job_dir / "model" / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        return {
            "status": meta.get("status", "completed"),
            "model_available": True,
            "final_loss": meta.get("final_loss"),
        }

    manifest_path = job_dir / "manifest.json"
    if manifest_path.exists():
        return {"status": "uploaded", "model_available": False}

    return {"status": "pending", "model_available": False}


@app.function(image=image, volumes={VOL: volume}, timeout=120)
def list_jobs():
    """List all training jobs on the volume."""
    from pathlib import Path

    jobs_dir = Path(f"{VOL}/jobs")
    if not jobs_dir.exists():
        print("No training jobs found.")
        return

    print("=" * 60)
    print("LoRA Training Jobs (Stable Audio Open)")
    print("=" * 60)

    for job_dir in sorted(jobs_dir.iterdir()):
        if not job_dir.is_dir():
            continue
        status_path = job_dir / "status.json"
        meta_path = job_dir / "model" / "metadata.json"

        if status_path.exists():
            data = json.loads(status_path.read_text())
            status = data.get("status", "unknown")
            loss = data.get("final_loss", "?")
            print(f"  {job_dir.name} | {status} | loss: {loss}")
        elif meta_path.exists():
            meta = json.loads(meta_path.read_text())
            status = meta.get("status", "unknown")
            files = meta.get("file_count", "?")
            loss = meta.get("final_loss", "?")
            print(f"  {job_dir.name} | {status} | {files} files | loss: {loss}")
        else:
            print(f"  {job_dir.name} | pending")

    print("=" * 60)


@app.function(
    image=image,
    gpu="A10G",
    timeout=900,
    volumes={VOL: volume},
    secrets=[modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])],
)
def remix_audio(
    remix_id: str,
    session_key_b64: str,
    prompt: str,
    strength: float = 0.5,
    lora_job_id: str = None,
    duration_seconds: float = 10.0,
    num_steps: int = 100,
    seed: int = 42,
):
    """Audio-to-audio remix: encode input, noise at strength, denoise with prompt."""
    import os
    import shutil
    import uuid as uuid_mod
    from pathlib import Path

    import torch
    import numpy as np
    import soundfile as sf
    import torchaudio
    from diffusers import StableAudioPipeline
    import inspect

    hf_token = os.environ.get("HF_TOKEN")
    device = "cuda"

    remix_dir = Path(f"{VOL}/remix/{remix_id}")
    enc_path = remix_dir / "input.enc"
    meta_path = remix_dir / "meta.json"

    if not enc_path.exists() or not meta_path.exists():
        return {"status": "failed", "error": "Input audio not found on volume."}

    meta = json.loads(meta_path.read_text())

    # --- Decrypt input audio ---
    print(f"[remix] Decrypting input audio...")
    decrypted = decrypt_file_aes_gcm(
        enc_path.read_bytes(), meta["iv"], session_key_b64
    )
    audio_path = remix_dir / meta["original_name"]
    audio_path.write_bytes(decrypted)
    print(f"[remix] Decrypted: {meta['original_name']} ({len(decrypted)} bytes)")

    # --- Load and resample audio ---
    print(f"[remix] Loading audio...")
    waveform, sr = torchaudio.load(str(audio_path))
    if sr != 44100:
        waveform = torchaudio.transforms.Resample(sr, 44100)(waveform)
    # Ensure stereo
    if waveform.shape[0] == 1:
        waveform = waveform.repeat(2, 1)
    elif waveform.shape[0] > 2:
        waveform = waveform[:2]
    # Truncate to max 47s (model limit)
    max_samples = int(47.0 * 44100)
    if waveform.shape[1] > max_samples:
        waveform = waveform[:, :max_samples]
    print(f"[remix] Audio: {waveform.shape}, {waveform.shape[1] / 44100:.1f}s")

    # --- Load pipeline + optional LoRA ---
    print(f"[remix] Loading Stable Audio Open...")
    pipe = StableAudioPipeline.from_pretrained(
        HF_MODEL_ID, torch_dtype=torch.float16, token=hf_token,
    )

    if lora_job_id:
        from peft import PeftModel
        adapter_path = Path(f"{VOL}/jobs/{lora_job_id}/model/lora_adapter")
        if adapter_path.exists():
            print(f"[remix] Loading LoRA adapter from {adapter_path}...")
            pipe.transformer = PeftModel.from_pretrained(
                pipe.transformer, str(adapter_path)
            )
        else:
            print(f"[remix] WARNING: LoRA adapter not found at {adapter_path}, using base model")

    pipe.to(device)

    # --- VAE encode input audio ---
    print(f"[remix] Encoding audio to latent space...")
    audio_input = waveform.unsqueeze(0).to(device, dtype=torch.float16)

    with torch.no_grad():
        encoded = pipe.vae.encode(audio_input)
        if hasattr(encoded, "latent_dist"):
            latent = encoded.latent_dist.sample()
        elif hasattr(encoded, "sample"):
            latent = encoded.sample if not callable(encoded.sample) else encoded.sample()
        elif isinstance(encoded, tuple):
            latent = encoded[0]
        else:
            latent = encoded
        if hasattr(pipe.vae.config, "scaling_factor") and pipe.vae.config.scaling_factor:
            latent = latent * pipe.vae.config.scaling_factor

    print(f"[remix] Latent shape: {latent.shape}")

    # --- Prepare conditioning (same as training) ---
    print(f"[remix] Preparing conditioning for prompt: '{prompt}'")
    scheduler = pipe.scheduler
    scheduler.set_timesteps(num_steps, device=device)

    with torch.no_grad():
        text_inputs = pipe.tokenizer(
            [prompt],
            padding="max_length",
            max_length=pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        text_hidden_states = pipe.text_encoder(text_inputs.input_ids)[0]

        proj_sig = inspect.signature(pipe.projection_model.forward)
        proj_params = list(proj_sig.parameters.keys())
        proj_kwargs = {"text_hidden_states": text_hidden_states}

        audio_dur = waveform.shape[1] / 44100
        start_val = torch.tensor([0.0], device=device, dtype=torch.float16)
        end_val = torch.tensor([audio_dur], device=device, dtype=torch.float16)
        if "start_seconds" in proj_params:
            proj_kwargs["start_seconds"] = start_val
        elif "seconds_start" in proj_params:
            proj_kwargs["seconds_start"] = start_val
        if "end_seconds" in proj_params:
            proj_kwargs["end_seconds"] = end_val
        elif "seconds_total" in proj_params:
            proj_kwargs["seconds_total"] = end_val
        if "attention_mask" in proj_params:
            proj_kwargs["attention_mask"] = text_inputs.attention_mask

        projection_output = pipe.projection_model(**proj_kwargs)

        encoder_hidden_states = getattr(
            projection_output, "text_hidden_states",
            getattr(projection_output, "hidden_states", text_hidden_states)
        )

        global_hidden_states = getattr(projection_output, "global_cond", None)
        if global_hidden_states is None:
            ss = getattr(projection_output, "seconds_start_hidden_states", None)
            se = getattr(projection_output, "seconds_end_hidden_states", None)
            if ss is not None and se is not None:
                global_hidden_states = torch.cat([ss, se], dim=-1)

        if global_hidden_states is None:
            return {"status": "failed", "error": "Could not construct conditioning."}

        encoder_attention_mask = getattr(projection_output, "attention_mask", None)
        if encoder_attention_mask is None:
            encoder_attention_mask = text_inputs.attention_mask
        encoder_attention_mask = encoder_attention_mask.bool()

    # --- Prepare rotary embeddings ---
    rotary_embedding = None
    try:
        from diffusers.models.embeddings import get_1d_rotary_pos_embed
        rotary_embed_dim = pipe.transformer.config.attention_head_dim // 2
        latent_time_dim = latent.shape[-1]
        seq_len = latent_time_dim + 1
        rotary_embedding = get_1d_rotary_pos_embed(
            rotary_embed_dim, seq_len, use_real=True,
        )
        if isinstance(rotary_embedding, tuple):
            rotary_embedding = tuple(r.to(device, dtype=torch.float16) for r in rotary_embedding)
        elif isinstance(rotary_embedding, torch.Tensor):
            rotary_embedding = rotary_embedding.to(device, dtype=torch.float16)
    except Exception as e:
        print(f"[remix] Rotary embedding failed ({e}), will pass None")

    # --- Add noise at strength-controlled timestep ---
    strength = max(0.05, min(1.0, strength))
    start_step = int(num_steps * (1 - strength))
    # Pick the timestep corresponding to start_step
    init_timestep = scheduler.timesteps[start_step]
    print(f"[remix] Strength={strength}, start_step={start_step}/{num_steps}, "
          f"init_timestep={init_timestep.item()}")

    generator = torch.Generator(device).manual_seed(seed)
    noise = torch.randn(latent.shape, generator=generator, device=device, dtype=latent.dtype)
    noisy_latent = scheduler.add_noise(latent, noise, init_timestep.unsqueeze(0))

    # --- Denoise from start_step ---
    print(f"[remix] Denoising from step {start_step}...")
    pipe.transformer.eval()
    current_latent = noisy_latent

    with torch.no_grad():
        for i, t in enumerate(scheduler.timesteps[start_step:]):
            timestep = t.unsqueeze(0)
            noise_pred = pipe.transformer(
                current_latent,
                timestep=timestep,
                encoder_hidden_states=encoder_hidden_states,
                global_hidden_states=global_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                rotary_embedding=rotary_embedding,
                return_dict=False,
            )[0]
            current_latent = scheduler.step(noise_pred, t, current_latent).prev_sample

            if i % 20 == 0:
                print(f"[remix] Step {start_step + i}/{num_steps}")

    # --- Decode latent back to audio ---
    print(f"[remix] Decoding to audio...")
    with torch.no_grad():
        if hasattr(pipe.vae.config, "scaling_factor") and pipe.vae.config.scaling_factor:
            current_latent = current_latent / pipe.vae.config.scaling_factor
        decoded = pipe.vae.decode(current_latent)
        if hasattr(decoded, "sample"):
            audio_out = decoded.sample
        elif isinstance(decoded, tuple):
            audio_out = decoded[0]
        else:
            audio_out = decoded

    audio_np = audio_out.squeeze(0).cpu().float().numpy()

    # --- Save output ---
    gen_id = str(uuid_mod.uuid4())
    gen_dir = Path(f"{VOL}/generations")
    gen_dir.mkdir(parents=True, exist_ok=True)
    output_path = gen_dir / f"{gen_id}.wav"

    if audio_np.ndim == 1:
        sf.write(str(output_path), audio_np, 44100)
    elif audio_np.ndim == 2:
        if audio_np.shape[0] <= 8 and audio_np.shape[1] > audio_np.shape[0]:
            sf.write(str(output_path), audio_np.T, 44100)
        else:
            sf.write(str(output_path), audio_np, 44100)
    else:
        audio_np = audio_np.squeeze()
        sf.write(str(output_path), audio_np if audio_np.ndim <= 2 else audio_np[0], 44100)

    # --- Delete input audio from volume (privacy) ---
    print(f"[remix] Deleting input audio...")
    if remix_dir.exists():
        shutil.rmtree(remix_dir)

    volume.commit()
    file_size = output_path.stat().st_size
    print(f"[remix] Complete: {output_path} ({file_size / 1e6:.1f} MB)")

    return {
        "status": "completed",
        "generation_id": gen_id,
        "output_path": str(output_path),
        "file_size": file_size,
    }


@app.local_entrypoint()
def main(
    job_id: str = None,
    key: str = None,
    list_: bool = False,
    download: bool = False,
    generate: bool = False,
    remix: bool = False,
    remix_id: str = None,
    strength: float = 0.5,
    lora_job: str = None,
    prompt: str = None,
    duration: float = 10.0,
    seed: int = 42,
    steps: int = 0,
):
    """
    LoRA Training + Generation + Remix on Modal.
    Typically called programmatically, not directly.
    """
    if list_:
        list_jobs.remote()
        return

    if remix and remix_id and key:
        result = remix_audio.remote(
            remix_id=remix_id,
            session_key_b64=key,
            prompt=prompt or "",
            strength=strength,
            lora_job_id=lora_job,
            duration_seconds=duration,
            num_steps=100,
            seed=seed,
        )
        print(json.dumps(result))
        return

    if generate and job_id and prompt:
        result = generate_with_lora.remote(job_id, prompt, duration, seed)
        print(json.dumps(result))
        return

    if download and job_id:
        import subprocess
        from pathlib import Path

        local_dest = Path(f"./models/{job_id}")
        local_dest.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            "modal", "volume", "get", "lora-training",
            f"jobs/{job_id}/model", str(local_dest) + "/"
        ])
        print(f"Downloaded model to: {local_dest}/")
        return

    if job_id and key:
        result = train_lora.remote(job_id, key, override_steps=steps if steps > 0 else None)
        print(json.dumps(result))
        return

    print("Usage:")
    print("  modal run lora_train.py --list")
    print("  modal run lora_train.py --job-id <uuid> --key <base64>")
    print("  modal run lora_train.py --generate --job-id <uuid> --prompt 'ambient pad'")
    print("  modal run lora_train.py --remix --remix-id <uuid> --key <base64> --prompt 'dark ambient' --strength 0.5")
    print("  modal run lora_train.py --download --job-id <uuid>")
