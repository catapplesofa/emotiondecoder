import asyncio
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator

from config import Settings
from feedback import FeedbackStore
from model import Classifier, analyze_behavior, load_baselines, load_classifier
from shared_data import shared_dir
from suggestions import load_library, mentions_crisis, suggestions_for

logger = logging.getLogger("emotiondecoder")


class AnalyzeRequest(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def text_must_not_be_empty(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Text must not be empty.")
        return v


class PatternResult(BaseModel):
    name: str
    description: str
    rank: int  # 1 = strongest


class Practice(BaseModel):
    title: str
    text: str


class Link(BaseModel):
    title: str
    url: str


class Suggestion(BaseModel):
    pattern: str
    question: str
    practice: Practice
    based_on: str
    learn_more: Link


class CrisisResource(BaseModel):
    name: str
    contact: str
    url: str


class CrisisInfo(BaseModel):
    message: str
    resources: list[CrisisResource]


class AnalyzeResponse(BaseModel):
    patterns: list[PatternResult]
    suggestions: list[Suggestion] = []
    # Set instead of patterns when the text suggests the person may be at risk.
    crisis: CrisisInfo | None = None


class FeedbackRequest(BaseModel):
    pattern: str
    helpful: bool


class ModelState:
    """Tracks the classifier while it loads in the background."""

    def __init__(self) -> None:
        self.status = "loading"  # "loading" | "ready" | "error"
        self.classifier: Classifier | None = None
        self.error: str | None = None
        self.loaded_in_seconds: float | None = None

    def load(self, loader: Callable[[str], Classifier], model_name: str) -> None:
        started = time.perf_counter()
        logger.info("Loading model %s", model_name)
        try:
            self.classifier = loader(model_name)
        except Exception as exc:  # keep the API up so /health can report the failure
            self.status = "error"
            self.error = f"{type(exc).__name__}: {exc}"
            logger.exception("Model failed to load")
            return
        self.loaded_in_seconds = round(time.perf_counter() - started, 1)
        self.status = "ready"
        logger.info("Model ready in %.1fs", self.loaded_in_seconds)


def _validation_message(exc: RequestValidationError) -> str:
    """Turn pydantic's error list into one readable sentence for the frontend."""
    errors = exc.errors()
    if not errors:
        return "Invalid request."
    first = errors[0]
    message = str(first.get("msg", "Invalid request."))
    message = message.removeprefix("Value error, ")
    field = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
    if first.get("type") == "missing" and field:
        return f"Missing required field: {field}."
    if first.get("type") == "json_invalid":
        return "Request body must be valid JSON."
    return message


def create_app(
    settings: Settings | None = None,
    loader: Callable[[str], Classifier] = load_classifier,
    load_in_background: bool = True,
) -> FastAPI:
    settings = settings or Settings.from_env()
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    state = ModelState()
    library = load_library()
    baselines = load_baselines(settings.model_name)
    if baselines is None:
        logger.warning("No label baselines for %s in shared/label_baselines.json; "
                       "ranking by raw scores without bias correction", settings.model_name)
    feedback_store = FeedbackStore(settings.feedback_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Created here so it belongs to the server's event loop.
        app.state.inference_slots = asyncio.Semaphore(settings.max_concurrent_inferences)
        if load_in_background:
            # Load in a thread so the server starts accepting requests (and
            # answering /health) right away instead of blocking for a minute.
            threading.Thread(
                target=state.load, args=(loader, settings.model_name), daemon=True
            ).start()
        else:
            state.load(loader, settings.model_name)
        yield

    app = FastAPI(title="Blue Hour Labs — Behavior Analyzer", lifespan=lifespan)
    app.state.model = state
    app.state.settings = settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
        expose_headers=["X-Request-ID"],
    )

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000
        # The behavior text is personal, so it is never logged.
        logger.info(
            "%s %s -> %s in %.0fms [%s]",
            request.method, request.url.path, response.status_code, elapsed_ms, request_id,
        )
        response.headers["X-Request-ID"] = request_id
        return response

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={"detail": _validation_message(exc)})

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception):
        request_id = getattr(request.state, "request_id", "-")
        logger.exception("Unhandled error [%s]", request_id)
        return JSONResponse(
            status_code=500,
            content={"detail": "Something went wrong while analyzing. Please try again."},
            headers={"X-Request-ID": request_id},
        )

    if settings.serve_frontend_dir:
        frontend_dir = os.path.abspath(settings.serve_frontend_dir)
        if not os.path.isfile(os.path.join(frontend_dir, "index.html")):
            raise ValueError(f"SERVE_FRONTEND_DIR has no index.html: {frontend_dir}")

        @app.get("/app", include_in_schema=False)
        def app_without_slash():
            return RedirectResponse(url="/app/")

        # The page's in-browser engine reads the shared data files from ./shared/.
        app.mount("/app/shared", StaticFiles(directory=str(shared_dir())), name="shared")
        app.mount("/app", StaticFiles(directory=frontend_dir, html=True), name="frontend")
        logger.info("Serving the frontend from %s at /app/", frontend_dir)

    @app.get("/")
    def root():
        return {"status": "Blue Hour Labs API is running"}

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(status_code=204)

    @app.get("/health")
    def health():
        body = {"status": "ok" if state.status == "ready" else state.status, "model": settings.model_name}
        if state.status == "error":
            body["error"] = state.error
        return JSONResponse(status_code=200 if state.status == "ready" else 503, content=body)

    @app.post("/analyze", response_model=AnalyzeResponse)
    async def analyze(request: AnalyzeRequest, http_request: Request):
        inference_slots: asyncio.Semaphore = http_request.app.state.inference_slots
        if len(request.text) > settings.max_text_length:
            raise HTTPException(
                status_code=422,
                detail=f"Text must be under {settings.max_text_length} characters.",
            )
        # Checked before the model, and regardless of whether it has loaded:
        # someone at risk should see support resources, not pattern analysis.
        if mentions_crisis(request.text):
            logger.info("Crisis language detected; showing support resources [%s]",
                        getattr(http_request.state, "request_id", "-"))
            return {"patterns": [], "suggestions": [], "crisis": library["crisis"]}
        if state.status == "loading":
            raise HTTPException(status_code=503, detail="The model is still loading. Please try again in a minute.")
        if state.status == "error" or state.classifier is None:
            raise HTTPException(status_code=503, detail="The model is unavailable right now. Please try again later.")

        loop = asyncio.get_running_loop()
        deadline = loop.time() + settings.inference_timeout_seconds

        try:
            await asyncio.wait_for(inference_slots.acquire(), timeout=settings.inference_timeout_seconds)
        except TimeoutError:
            raise HTTPException(status_code=503, detail="The server is busy. Please try again shortly.")

        # Run the CPU-bound model in a worker thread. The slot is released only
        # when that thread finishes, even if this request times out first, so a
        # pile of slow requests can't overload the machine.
        future = loop.run_in_executor(None, analyze_behavior, request.text, state.classifier, baselines)
        timed_out = False

        def _finish(done: asyncio.Future) -> None:
            inference_slots.release()
            # Retrieving the exception also stops asyncio from warning
            # "Future exception was never retrieved" after a timeout.
            error = None if done.cancelled() else done.exception()
            if timed_out and error is not None:
                logger.warning("Analysis failed after its request timed out: %r", error)

        future.add_done_callback(_finish)
        try:
            results = await asyncio.wait_for(asyncio.shield(future), timeout=max(0.0, deadline - loop.time()))
        except TimeoutError:
            timed_out = True
            raise HTTPException(status_code=504, detail="Analysis took too long. Please try a shorter description.")
        except Exception:
            # Handled here rather than by the app-wide Exception handler: that one
            # runs outside the CORS middleware, so its 500 reaches the browser
            # without CORS headers and the page can't read it.
            logger.exception("Analysis failed [%s]", getattr(http_request.state, "request_id", "-"))
            raise HTTPException(status_code=500, detail="Something went wrong while analyzing. Please try again.")
        return {"patterns": results, "suggestions": suggestions_for(results, library), "crisis": None}

    @app.post("/feedback")
    def feedback(request: FeedbackRequest, http_request: Request):
        if request.pattern not in library["labels"]:
            raise HTTPException(status_code=422, detail="Unknown pattern.")
        feedback_store.record(
            request.pattern, request.helpful, getattr(http_request.state, "request_id", None)
        )
        return {"status": "recorded"}

    @app.get("/feedback/summary")
    def feedback_summary():
        return feedback_store.summary()

    return app


app = create_app()
