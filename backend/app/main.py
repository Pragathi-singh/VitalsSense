"""Main FastAPI application"""
import sys
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from backend.app.db.database import init_db
from backend.app.services.inference_service import InferenceService
from backend.app.routes import predictions, health, sessions, analytics, diagnostics, insights, auth, reports, chatbot

logger = logging.getLogger(__name__)
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "best_model.keras"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager"""
    # Startup
    logger.info("Starting rPPG API server...")
    init_db()
    
    # Load model from common candidate paths (try multiple fallbacks)
    inference_service = InferenceService.get_instance()
    model_candidates = [
        ROOT_DIR / "models" / "final_model.pt",
        ROOT_DIR / "models" / "best_model.keras",
        ROOT_DIR / "optimized_model" / "rppg_optimized_torchscript.pt",
        ROOT_DIR / "models" / "best_model.pt",
    ]

    loaded = False
    for candidate in model_candidates:
        try:
            if candidate.exists():
                inference_service.load_model(str(candidate))
                logger.info(f"Model loaded successfully from {candidate}")
                loaded = True
                break
            else:
                logger.debug(f"Model candidate not found: {candidate}")
        except Exception as e:
            logger.warning(f"Failed to load model from {candidate}: {e}")

    if not loaded:
        logger.warning(
            f"No model could be loaded from candidates: {[str(p) for p in model_candidates]}. System will operate with model disabled until a valid model is provided."
        )
    
    yield
    
    # Shutdown
    logger.info("Shutting down rPPG API server...")


# Create FastAPI app
app = FastAPI(
    title="rPPG Healthcare AI System",
    description="Remote Photoplethysmography Heart Rate Monitoring",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    # Limit origins during local development so credentialed requests
    # receive an explicit Access-Control-Allow-Origin header.
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    # Also allow localhost origins via regex to be robust to alternate dev ports
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:[0-9]+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Ensure Access-Control-Allow-Origin present on responses when Origin header exists.
# This supplements CORSMiddleware to address dev preflight inconsistencies.
from fastapi import Request


@app.middleware("http")
async def ensure_allow_origin_header(request: Request, call_next):
    response = await call_next(request)
    origin = request.headers.get("origin")
    if origin and "access-control-allow-origin" not in response.headers:
        response.headers["access-control-allow-origin"] = origin
    return response

# Include routers
# Enable auth routes only when explicitly requested via environment variable.
# This keeps the auth implementation in the codebase but prevents it from
# being mounted for now; set ENABLE_AUTH=1 to re-enable.
ENABLE_AUTH = os.getenv("ENABLE_AUTH", "true").lower() in ("1", "true", "yes")
if ENABLE_AUTH:
    app.include_router(auth.router)
    logger.info("Auth routes enabled")
else:
    logger.info("Auth routes disabled. Set ENABLE_AUTH=0 to hide login API.")
app.include_router(predictions.router)
app.include_router(health.router)
app.include_router(sessions.router)
app.include_router(analytics.router)
app.include_router(diagnostics.router)
app.include_router(insights.router)
app.include_router(reports.router)
app.include_router(chatbot.router)


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "rPPG AI Healthcare System API",
        "docs": "/docs",
        "version": "1.0.0"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
