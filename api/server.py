"""HTTP API for serving an AETHER checkpoint when one is configured."""

import os
from pathlib import Path
from threading import Lock

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from aether.checkpoint import load_checkpoint
from aether.tokenizer import ByteTokenizer

app = FastAPI(
    title="AETHER AI API",
    version="0.1.0",
    description="Experimental inference API for the AETHER decoder-only Transformer.",
)

origins = [
    item.strip()
    for item in os.getenv(
        "AETHER_ALLOWED_ORIGINS",
        "https://aether-ai-web-solo-612d.vercel.app",
    ).split(",")
    if item.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_origin_regex=r"https://[a-zA-Z0-9-]+\\.vercel\\.app",
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

CHECKPOINT_PATH = Path(
    os.getenv("AETHER_CHECKPOINT_PATH", "models/aether-checkpoint.pt")
)
MAX_PROMPT_CHARS = 4000
MAX_NEW_TOKENS = 256
_model = None
_training_metadata = {}
_model_lock = Lock()
_tokenizer = ByteTokenizer()


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=MAX_PROMPT_CHARS)
    max_new_tokens: int = Field(default=120, ge=1, le=MAX_NEW_TOKENS)
    temperature: float = Field(default=0.8, gt=0.0, le=2.0)


@app.on_event("startup")
def load_configured_checkpoint() -> None:
    """Load only a configured, locally available checkpoint."""
    global _model, _training_metadata
    if CHECKPOINT_PATH.is_file():
        _model, _training_metadata = load_checkpoint(CHECKPOINT_PATH, device="cpu")


@app.get("/")
def root() -> dict[str, str]:
    return {"name": "AETHER AI API", "docs": "/docs", "health": "/healthz"}


@app.get("/healthz")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "model_status": "ready" if _model is not None else "checkpoint_missing",
        "checkpoint_path": str(CHECKPOINT_PATH),
        "training_metadata": _training_metadata if _model is not None else None,
    }


@app.post("/generate")
def generate(request: GenerateRequest) -> dict[str, object]:
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "AETHER API is online, but no trained checkpoint is installed. "
                "Configure AETHER_CHECKPOINT_PATH with a verified checkpoint."
            ),
        )
    prompt_ids = _tokenizer.encode(request.prompt)
    if not prompt_ids:
        raise HTTPException(status_code=422, detail="Prompt must not be empty.")
    device = next(_model.parameters()).device
    tokens = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    try:
        with _model_lock, torch.inference_mode():
            generated = _model.generate(
                tokens,
                request.max_new_tokens,
                temperature=request.temperature,
            )
        return {
            "text": _tokenizer.decode(generated[0].tolist()),
            "model": "AETHER",
            "generated_tokens": int(generated.shape[1] - len(prompt_ids)),
        }
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
