import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.config import get_settings
from app.engine import InferenceEngine
from app.schemas import (
    ChatRequest,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    engine = InferenceEngine(settings)
    app.state.engine = engine
    await run_in_threadpool(engine.load)
    yield
    app.state.engine = None


app = FastAPI(
    title="Medical LLM API",
    description=(
        "Inference API for Llama 3 8B fine-tuned with QLoRA on medical Q&A data. "
        "⚠️ For research/demo purposes only — not medical advice."
    ),
    version=__version__,
    lifespan=lifespan,
)

static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(static_dir / "index.html")


def get_engine() -> InferenceEngine:
    engine = getattr(app.state, "engine", None)
    if engine is None or not engine.is_ready:
        raise HTTPException(status_code=503, detail="Model is still loading, try again shortly.")
    return engine


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    settings = get_settings()
    engine = getattr(app.state, "engine", None)
    ready = engine is not None and engine.is_ready
    return HealthResponse(
        status="ok" if ready else "loading",
        model=settings.model_id,
        adapter=settings.adapter_path or None,
        device=engine.device if engine else "unloaded",
    )


@app.post("/api/v1/generate", response_model=GenerateResponse, tags=["inference"])
async def generate(
    request: GenerateRequest, engine: InferenceEngine = Depends(get_engine)
) -> GenerateResponse:
    """Answer a single user prompt (single-turn)."""
    messages = [{"role": "user", "content": request.prompt}]
    text, usage = await run_in_threadpool(
        engine.chat,
        messages,
        max_new_tokens=request.max_new_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
    )
    settings = get_settings()
    return GenerateResponse(
        response=text,
        model=settings.model_id,
        adapter=settings.adapter_path or None,
        usage=usage,
    )


@app.post("/api/v1/chat", response_model=GenerateResponse, tags=["inference"])
async def chat(
    request: ChatRequest, engine: InferenceEngine = Depends(get_engine)
) -> GenerateResponse:
    """Multi-turn chat completion over a full message history."""
    messages = [m.model_dump() for m in request.messages]
    text, usage = await run_in_threadpool(
        engine.chat,
        messages,
        max_new_tokens=request.max_new_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
    )
    settings = get_settings()
    return GenerateResponse(
        response=text,
        model=settings.model_id,
        adapter=settings.adapter_path or None,
        usage=usage,
    )
