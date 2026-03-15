"""
RAVE Neural Audio Synthesis — Training on Modal (Cloud GPU)

Hybrid workflow: train locally to 500k steps (free), then continue on
Modal A100 40GB to 1.5M steps (clean realtime quality) for ~$21-25.
Modal free tier ($30/month) covers ~14 hours of A100 40GB.

Usage:
    # Step 1: Upload corpus (one-time, ~1.5GB)
    modal run rave_train.py --upload

    # Step 2a: Fresh training on cloud
    modal run rave_train.py

    # Step 2b: Resume from local checkpoint (after local 500k)
    modal run rave_train.py --resume --checkpoint ~/training/runs/RUN/last.ckpt

    # Step 3: Check progress
    modal run rave_train.py --list-runs

    # Step 4: Download checkpoint to local
    modal run rave_train.py --download --run-name rave_modal_YYYYMMDD

    # Step 5: Export on cloud (cheaper GPU)
    modal run rave_train.py --export-model --run-name rave_modal_YYYYMMDD

Cost (A100 40GB @ $2.10/hr):
    500k→1.5M steps (1M steps): ~10-12 hrs = ~$21-25
    Fresh 0→1.5M steps:         ~15-18 hrs = ~$32-38
"""

import modal

app = modal.App("rave-cloud-training")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libsndfile1", "git")
    .pip_install(
        "acids-rave",
        "torch>=2.1.0",
        "torchaudio>=2.1.0",
        "numpy>=1.24.0",
        "librosa>=0.10.1",
        "soundfile>=0.12.1",
        "tensorboard",
    )
)

volume = modal.Volume.from_name("rave-training", create_if_missing=True)
VOL = "/vol"


@app.function(
    image=image,
    gpu="A100",  # A100 40GB — best cost/performance ratio
    timeout=86400,  # 24 hours
    volumes={VOL: volume},
)
def train(
    config: str = "v2",
    name: str = None,
    batch_size: int = 16,
    val_every: int = 10000,
    resume_ckpt: str = None,
):
    """Run RAVE training on A100 40GB."""
    import subprocess
    import os
    from pathlib import Path
    from datetime import datetime

    db_path = f"{VOL}/dataset"
    runs_path = f"{VOL}/runs"

    # Check preprocessed data exists
    if not Path(db_path).exists() or not list(Path(db_path).glob("*")):
        print("ERROR: No preprocessed data. Run with --upload first, then --preprocess.")
        return None

    if name is None:
        name = f"rave_modal_{datetime.now().strftime('%Y%m%d_%H%M')}"

    run_dir = Path(runs_path) / name
    run_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "rave", "train",
        "--config", config,
        "--db_path", db_path,
        "--name", name,
        "--gpu", "0",
        "--val_every", str(val_every),
        "--batch", str(batch_size),
        "--workers", "4",
    ]

    if resume_ckpt:
        ckpt_path = Path(f"{VOL}/upload_checkpoint.ckpt")
        if ckpt_path.exists():
            cmd.extend(["--ckpt", str(ckpt_path)])
            print(f"Resuming from uploaded checkpoint")

    print("=" * 60)
    print("RAVE TRAINING (Modal A100 40GB)")
    print("=" * 60)
    print(f"Run:       {name}")
    print(f"Config:    {config}")
    print(f"Batch:     {batch_size}")
    print(f"Command:   {' '.join(cmd)}")
    print(f"Cost:      ~$2.10/hr")
    print("=" * 60)
    print()

    os.chdir(str(run_dir))
    result = subprocess.run(cmd)

    volume.commit()
    print(f"\nTraining {'completed' if result.returncode == 0 else 'stopped'}.")
    print(f"Checkpoints saved to volume: runs/{name}/")
    return name


@app.function(image=image, volumes={VOL: volume}, timeout=600)
def preprocess_corpus():
    """Preprocess uploaded corpus for RAVE training."""
    import subprocess
    from pathlib import Path

    corpus_dir = Path(f"{VOL}/corpus")
    dataset_dir = Path(f"{VOL}/dataset")

    wav_files = list(corpus_dir.glob("*.wav"))
    if not wav_files:
        print("ERROR: No corpus files found. Upload first with --upload.")
        return

    print(f"Preprocessing {len(wav_files)} files...")

    cmd = [
        "rave", "preprocess",
        "--input_path", str(corpus_dir),
        "--output_path", str(dataset_dir),
        "--sampling_rate", "48000",
    ]
    subprocess.run(cmd, check=True)
    volume.commit()
    print("Preprocessing complete!")


@app.function(image=image, gpu="A10G", volumes={VOL: volume}, timeout=600)
def export_model(run_name: str):
    """Export trained checkpoint to TorchScript for nn~ in Max/MSP."""
    import subprocess

    run_path = f"{VOL}/runs/{run_name}"
    cmd = [
        "rave", "export",
        "--run", run_path,
        "--streaming",
    ]
    print(f"Exporting: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    volume.commit()
    print(f"Exported! Download with: modal run rave_train.py --download --run-name {run_name}")


@app.function(image=image, volumes={VOL: volume}, timeout=120)
def list_runs():
    """List training runs on the volume."""
    from pathlib import Path

    runs_dir = Path(f"{VOL}/runs")
    corpus_dir = Path(f"{VOL}/corpus")
    dataset_dir = Path(f"{VOL}/dataset")

    # Corpus status
    wav_count = len(list(corpus_dir.glob("*.wav"))) if corpus_dir.exists() else 0
    has_preprocessed = dataset_dir.exists() and list(dataset_dir.glob("*"))

    print("=" * 60)
    print("Modal Training Status")
    print("=" * 60)
    print(f"  Corpus files:    {wav_count}")
    print(f"  Preprocessed:    {'YES' if has_preprocessed else 'NO'}")
    print()

    if not runs_dir.exists():
        print("  No training runs yet.")
        return

    for run in sorted(runs_dir.iterdir()):
        if run.is_dir():
            ckpts = list(run.rglob("*.ckpt"))
            exports = list(run.rglob("*.ts"))
            ckpt_info = f"{len(ckpts)} ckpt" if ckpts else "no ckpt"
            export_info = f", {len(exports)} exported" if exports else ""
            print(f"  {run.name} ({ckpt_info}{export_info})")

    print("=" * 60)


@app.local_entrypoint()
def main(
    upload: bool = False,
    preprocess: bool = False,
    resume: bool = False,
    checkpoint: str = None,
    list_runs_: bool = False,
    download: bool = False,
    export_model_: bool = False,
    run_name: str = None,
    config: str = "v2",
    batch: int = 16,
    name: str = None,
):
    """
    RAVE Training on Modal Cloud GPU.

    Workflow:
        1. modal run rave_train.py --upload              # Upload corpus
        2. modal run rave_train.py --preprocess           # Preprocess on cloud
        3. modal run rave_train.py                        # Train (or --resume)
        4. modal run rave_train.py --download --run-name X  # Get checkpoint
    """
    from pathlib import Path

    if list_runs_:
        list_runs.remote()
        return

    if upload:
        corpus_dir = Path("./corpus")
        wav_files = sorted(corpus_dir.glob("*.wav"))

        if not wav_files:
            print("ERROR: No .wav files in corpus/processed/lineage/")
            return

        total_size = sum(f.stat().st_size for f in wav_files) / 1e9
        print(f"Uploading {len(wav_files)} files ({total_size:.1f} GB) to Modal volume...")

        with volume.batch_upload() as batch_upload:
            for wav in wav_files:
                batch_upload.put_file(str(wav), f"corpus/{wav.name}")
                print(f"  {wav.name}")

        print(f"\nUpload complete! Now run: modal run rave_train.py --preprocess")
        return

    if preprocess:
        preprocess_corpus.remote()
        return

    if download:
        if not run_name:
            print("ERROR: Specify --run-name")
            return
        import subprocess
        local_dest = Path(f"./models/checkpoints/{run_name}_latest.ckpt")
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            "modal", "volume", "get", "rave-training",
            f"runs/{run_name}", str(local_dest.parent) + "/"
        ])
        print(f"Downloaded to: {local_dest.parent}/")
        return

    if export_model_:
        if not run_name:
            print("ERROR: Specify --run-name")
            return
        export_model.remote(run_name)
        return

    if resume and checkpoint:
        ckpt = Path(checkpoint).expanduser()
        if ckpt.exists():
            print(f"Uploading checkpoint ({ckpt.stat().st_size / 1e6:.0f} MB)...")
            with volume.batch_upload() as batch_upload:
                batch_upload.put_file(str(ckpt), "upload_checkpoint.ckpt")
            print("Checkpoint uploaded.")
        else:
            print(f"ERROR: Checkpoint not found: {ckpt}")
            return

    # Start training
    print("=" * 60)
    print("Starting cloud training on Modal A100 40GB")
    print(f"  Config:     {config}")
    print(f"  Batch size: {batch}")
    print(f"  Resume:     {'yes' if resume else 'no'}")
    print(f"  Cost:       ~$2.10/hr")
    print("=" * 60)
    print()

    result = train.remote(
        config=config,
        name=name,
        batch_size=batch,
        resume_ckpt="yes" if resume else None,
    )

    if result:
        print(f"\nRun complete: {result}")
        print(f"Download: modal run rave_train.py --download --run-name {result}")
        print(f"Export:   modal run rave_train.py --export-model --run-name {result}")
