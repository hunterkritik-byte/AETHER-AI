"""HTTP API for the experimental AETHER checkpoint."""

import json
import os
from pathlib import Path
from threading import Lock
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from aether.checkpoint import load_checkpoint
from aether.tokenizer import ByteTokenizer

app = FastAPI(
    title="AETHER AI API",
    version="0.2.0",
    description=(
        "Experimental inference API for the AETHER decoder-only Transformer. "
        "The current checkpoint is a small research baseline, not a capable "
        "cybersecurity assistant."
    ),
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
    allow_origin_regex=r"https://[a-zA-Z0-9-]+\.vercel\.app",
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

CHECKPOINT_PATH = Path(
    os.getenv("AETHER_CHECKPOINT_PATH", "models/aether-checkpoint.pt")
)
EVALUATION_PATH = Path(
    os.getenv("AETHER_EVALUATION_PATH", "models/aether-evaluation.json")
)
EXPERIMENT_PATH = Path(
    os.getenv("AETHER_EXPERIMENT_PATH", "models/aether-experiment.json")
)
MAX_PROMPT_CHARS = 4000
MAX_NEW_TOKENS = 128
_model = None
_training_metadata: dict[str, Any] = {}
_evaluation: dict[str, Any] | None = None
_experiment: dict[str, Any] | None = None
_load_error: str | None = None
_model_lock = Lock()
_tokenizer = ByteTokenizer()


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=MAX_PROMPT_CHARS)
    max_new_tokens: int = Field(default=64, ge=1, le=MAX_NEW_TOKENS)
    temperature: float = Field(default=0.8, gt=0.0, le=2.0)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else None


@app.on_event("startup")
def load_configured_checkpoint() -> None:
    """Load the repository-published checkpoint without downloading at runtime."""
    global _model, _training_metadata, _evaluation, _experiment, _load_error
    if not CHECKPOINT_PATH.is_file():
        _load_error = f"Checkpoint not found at {CHECKPOINT_PATH}"
        return
    try:
        _model, _training_metadata = load_checkpoint(CHECKPOINT_PATH, device="cpu")
        _evaluation = _read_json(EVALUATION_PATH)
        _experiment = _read_json(EXPERIMENT_PATH)
        _load_error = None
    except Exception as exc:
        _model = None
        _training_metadata = {}
        _load_error = f"{type(exc).__name__}: {exc}"


@app.get("/")
def root() -> dict[str, str]:
    return {
        "name": "AETHER AI API",
        "version": app.version,
        "docs": "/docs",
        "health": "/healthz",
        "generate": "/generate",
    }


@app.get("/healthz")
def health() -> dict[str, object]:
    if _model is not None:
        model_status = "ready"
    elif _load_error and "not found" in _load_error.lower():
        model_status = "checkpoint_missing"
    else:
        model_status = "checkpoint_invalid"
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "model_status": model_status,
        "model_version": "aether-defensive-starter" if _model is not None else None,
        "checkpoint_path": str(CHECKPOINT_PATH),
        "training_metadata": _training_metadata if _model is not None else None,
        "evaluation": _evaluation if _model is not None else None,
        "experiment": _experiment if _model is not None else None,
        "load_error": _load_error,
    }


def _is_creator_question(prompt: str) -> bool:
    """Recognize direct questions about who created or made AETHER."""
    normalized = " ".join(prompt.casefold().replace("’", "'").split())
    patterns = (
        "who made you",
        "who created you",
        "who built you",
        "who developed you",
        "who is your creator",
        "who's your creator",
        "who made aether",
        "who created aether",
        "who built aether",
        "who developed aether",
        "who is behind aether",
    )
    return any(pattern in normalized for pattern in patterns)

def _configured_response(prompt: str) -> str | None:
    """Return a small, transparent response for basic conversational intents.

    These are application-level fallbacks, not outputs learned by the model.
    All other prompts are sent to the locally hosted AETHER checkpoint.
    """
    normalized = " ".join(
        prompt.casefold().replace("’", "'").replace("!", "").replace(".", "").split()
    )
    if normalized in {"hi", "hello", "hey", "hiya", "good morning", "good afternoon", "good evening"}:
        return (
            "Hello! I'm AETHER AI, an experimental language model built by "
            "Kritik Bhattarai. I can discuss defensive software engineering "
            "and security fundamentals, but my answers may be unreliable."
        )
    if normalized in {"what can you do", "what can you help with", "what are your capabilities"}:
        return (
            "I can explain defensive security concepts, secure coding, "
            "vulnerability remediation, and responsible research practices. "
            "I'm an experimental model, so verify important information."
        )
    return None


@app.post("/generate")
def generate(request: GenerateRequest) -> dict[str, object]:
    if _is_creator_question(request.prompt):
        return {
            "text": "AETHER AI was made by Kritik Bhattarai.",
            "model": "AETHER",
            "model_version": "aether-identity-response",
            "prompt_tokens": len(_tokenizer.encode(request.prompt)),
            "generated_tokens": 0,
            "response_source": "configured_identity",
            "warning": None,
        }

    configured_text = _configured_response(request.prompt)
    if configured_text is not None:
        return {
            "text": configured_text,
            "model": "AETHER",
            "model_version": "aether-configured-conversation-fallback",
            "prompt_tokens": len(_tokenizer.encode(request.prompt)),
            "generated_tokens": 0,
            "response_source": "configured_fallback",
            "warning": (
                "This basic conversational reply is configured by the API; "
                "it was not generated by the neural checkpoint."
            ),
        }

    if _model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "AETHER API is online, but its checkpoint is not loaded. "
                "Check /healthz for model_status and load_error."
            ),
        )

    # Training examples use the "User: ... / AETHER:" dialogue format.
    # Match that format at inference time; feeding a bare prompt creates a
    # train/serve mismatch and asks the model to continue from an unseen prefix.
    formatted_prompt = f"\nUser: {request.prompt.strip()}\nAETHER:"
    prompt_ids = _tokenizer.encode(formatted_prompt)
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
                top_k=40,
                repetition_penalty=1.0,
            )
        completion_ids = generated[0, len(prompt_ids) :].tolist()
        return {
            "text": _tokenizer.decode(completion_ids).strip(),
            "model": "AETHER",
            "model_version": "aether-defensive-starter",
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(completion_ids),
            "warning": (
                "Experimental research checkpoint trained on a small synthetic "
                "corpus. Output may be incoherent or incorrect; do not use it "
                "for security decisions."
            ),
        }
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
