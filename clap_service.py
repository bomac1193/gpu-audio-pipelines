"""
CLAP Embedding Service on Modal.

Generates audio and text embeddings using LAION-CLAP.
Useful for audio similarity search, guide sample matching, and cross-modal retrieval.

Usage:
    modal run clap_service.py          # Test locally
    modal deploy clap_service.py       # Deploy as persistent endpoint
    modal serve clap_service.py        # Hot-reload dev server

Cost: ~$0.01 per embedding on A10G. Scale-to-zero when idle.
"""

import modal

app = modal.App("clap-service")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(
        "fastapi",
        "uvicorn",
        "python-multipart",
        "numpy>=1.24.0",
        "soundfile>=0.12.1",
        "librosa>=0.10.1",
        "torch>=2.1.0",
        "torchaudio>=2.1.0",
        "torchvision>=0.16.0",
        "laion-clap>=1.1.4",
    )
)

volume = modal.Volume.from_name("clap-models", create_if_missing=True)


@app.cls(
    image=image,
    gpu="A10G",
    volumes={"/models": volume},
    scaledown_window=300,  # Keep warm for 5 min after last request
)
class CLAPService:
    @modal.enter()
    def load_model(self):
        import laion_clap

        self.model = laion_clap.CLAP_Module(enable_fusion=False, device="cuda:0")
        self.model.load_ckpt(model_id=1, verbose=False)
        print("CLAP model loaded on GPU")

    @modal.method()
    def embed_audio(self, audio_bytes: bytes, filename: str = "audio.wav") -> dict:
        import tempfile
        import os

        suffix = os.path.splitext(filename)[1] or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(audio_bytes)
            temp_path = f.name

        try:
            embeddings = self.model.get_audio_embedding_from_filelist(
                [temp_path], use_tensor=False
            )
            vector = embeddings[0].tolist()
            return {"embedding": vector, "dimensions": len(vector), "model": "CLAP"}
        finally:
            os.remove(temp_path)

    @modal.method()
    def embed_text(self, text: str) -> dict:
        embeddings = self.model.get_text_embedding([text], use_tensor=False)
        vector = embeddings[0].tolist()
        return {"embedding": vector, "dimensions": len(vector), "model": "CLAP"}

    @modal.method()
    def embed_audio_batch(self, file_list: list[tuple[bytes, str]]) -> list[dict]:
        """Embed multiple audio files in one call (cheaper, faster)."""
        import tempfile
        import os

        temp_paths = []
        try:
            for audio_bytes, filename in file_list:
                suffix = os.path.splitext(filename)[1] or ".wav"
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
                    f.write(audio_bytes)
                    temp_paths.append(f.name)

            embeddings = self.model.get_audio_embedding_from_filelist(
                temp_paths, use_tensor=False
            )
            return [
                {"embedding": emb.tolist(), "dimensions": len(emb.tolist()), "model": "CLAP"}
                for emb in embeddings
            ]
        finally:
            for p in temp_paths:
                try:
                    os.remove(p)
                except OSError:
                    pass


# --- FastAPI web endpoint (alternative to direct .remote() calls) ---

@app.function(image=image, gpu="A10G", scaledown_window=300)
@modal.asgi_app()
def web():
    from fastapi import FastAPI, File, UploadFile, Request, HTTPException
    from fastapi.middleware.cors import CORSMiddleware

    api = FastAPI(title="CLAP Embedding Service (Modal)")
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    import laion_clap

    model = laion_clap.CLAP_Module(enable_fusion=False, device="cuda:0")
    model.load_ckpt(model_id=1, verbose=False)

    @api.get("/health")
    async def health():
        return {"status": "ok", "model": "CLAP", "runtime": "modal"}

    @api.post("/embed/audio")
    async def embed_audio(file: UploadFile = File(...)):
        import tempfile, os

        data = await file.read()
        suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(data)
            temp_path = f.name
        try:
            embeddings = model.get_audio_embedding_from_filelist(
                [temp_path], use_tensor=False
            )
            vector = embeddings[0].tolist()
            return {"embedding": vector, "dimensions": len(vector), "model": "CLAP"}
        finally:
            os.remove(temp_path)

    @api.post("/embed/text")
    async def embed_text(request: Request):
        body = await request.json()
        text = body.get("text")
        if not text:
            raise HTTPException(400, "Missing 'text' field")
        embeddings = model.get_text_embedding([text], use_tensor=False)
        vector = embeddings[0].tolist()
        return {"embedding": vector, "dimensions": len(vector), "model": "CLAP"}

    return api


# --- Local entrypoint for testing ---

@app.local_entrypoint()
def main():
    service = CLAPService()
    result = service.embed_text.remote("warm ambient electronic music")
    print(f"Text embedding dimensions: {result['dimensions']}")
    print(f"First 5 values: {result['embedding'][:5]}")
    print("CLAP service is working!")
