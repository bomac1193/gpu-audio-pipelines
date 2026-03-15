# GPU Audio Pipelines

Serverless GPU inference pipelines for audio ML workloads on [Modal](https://modal.com). Pay-per-second cloud compute — scale to zero when idle.

## Services

| Script | What It Does | GPU | Cost/Run |
|--------|-------------|-----|----------|
| `clap_service.py` | CLAP audio/text embeddings (LAION-CLAP) | A10G | ~$0.01/embed |
| `whisper_transcribe.py` | Whisper large-v3 transcription | A10G | ~$0.05/hour audio |
| `demucs_separate.py` | Stem separation (vocals/drums/bass/other) | A10G | ~$0.02/song |
| `essentia_analyze.py` | Audio features (BPM, key, energy, mood, sonic palette) | A10G | ~$0.01/track |
| `rave_train.py` | RAVE neural audio synthesis training | A100 | ~$150-400/run |
| `lora_train.py` | Stable Audio Open LoRA fine-tuning | A10G | ~$1-3/run |
| `remix_engines.py` | VampNet masked token modeling for audio remixing | A10G | ~$0.02/remix |

## Setup

```bash
pip install modal
modal setup    # Opens browser for auth
```

## Quick Start

```bash
# CLAP embedding
modal run clap_service.py

# Transcribe audio
modal run whisper_transcribe.py --audio-path /path/to/audio.wav

# Separate stems
modal run demucs_separate.py --audio-path /path/to/song.wav

# Analyze track features
modal run essentia_analyze.py --audio-path /path/to/track.wav

# Deploy CLAP as persistent API endpoint
modal deploy clap_service.py
```

## RAVE Training

Train RAVE neural audio synthesis models on cloud GPU. Hybrid workflow: train locally on a consumer GPU to 500k steps, then continue on Modal A100 for clean realtime quality.

```bash
# Upload corpus
modal run rave_train.py --upload

# Preprocess
modal run rave_train.py --preprocess

# Train
modal run rave_train.py --config v2 --name my_model

# Resume from local checkpoint
modal run rave_train.py --resume --checkpoint ./runs/RUN/last.ckpt

# Export for realtime inference (nn~ / Neutone)
modal run rave_train.py --export-model --run-name my_model
```

## LoRA Fine-Tuning (Stable Audio Open)

Fine-tune a LoRA adapter on Stable Audio Open 1.0 using your own audio. Client-side AES-256-GCM encryption — audio is decrypted only inside the GPU container, trained, then permanently deleted.

```bash
modal run lora_train.py --job-id <uuid> --key <base64-session-key>
modal run lora_train.py --generate --job-id <uuid> --prompt "ambient pad"
```

## VampNet Remix Engine

Masked acoustic token modeling: tokenizes audio with a neural codec, masks random chunks, and regenerates them — producing discrete mutations rather than blended interpolations.

```bash
modal run remix_engines.py --vampnet --remix-id <uuid> --key <base64>
```

## Architecture

Each service follows the same Modal pattern:

1. **Container image** — Debian slim + apt deps + pip packages
2. **Persistent volume** — Model checkpoints cached across runs
3. **GPU class** — A10G for inference, A100 for training
4. **Scale-to-zero** — No cost when idle, cold start ~30s

## Tech Stack

- **Modal** — Serverless GPU compute
- **PyTorch** — Model inference and training
- **LAION-CLAP** — Audio/text cross-modal embeddings
- **OpenAI Whisper** — Speech recognition
- **Meta Demucs** — Source separation
- **Essentia** — Audio feature extraction
- **ACIDS RAVE** — Neural audio synthesis
- **Stable Audio Open** — Text-to-audio generation
- **VampNet** — Masked acoustic token modeling

## License

MIT
