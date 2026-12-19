"""FastAPI application entry point for the RAG Knowledge Assistant."""

from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from backend.app.api.analytics import router as analytics_router
from backend.app.api.clarification import router as clarification_router
from backend.app.api.conversation_memory import router as memory_router
from backend.app.api.orchestrator import router as orchestrator_router
from backend.app.api.query_understanding import router as query_understanding_router
from backend.app.api.response_generation import router as response_generation_router
from backend.app.api.retrieval_agent import router as retrieval_agent_router
from backend.app.api.upload import router as upload_router
from backend.app.database.connection import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="RAG Knowledge Assistant",
    description="Document upload, multi-turn clarification & memory, evidence-grounded QA, and query analytics API.",
    version="4.0.0",
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload_router)
app.include_router(query_understanding_router)
app.include_router(retrieval_agent_router)
app.include_router(response_generation_router)
app.include_router(clarification_router)
app.include_router(memory_router)
app.include_router(orchestrator_router)
app.include_router(analytics_router)


def root():
    """Service metadata dictionary."""
    return {
        "status": "online",
        "service": "RAG Knowledge Assistant",
        "supported_formats": ["pdf", "docx", "txt", "csv"],
        "endpoints": {
            "upload": "POST /api/documents/upload",
            "status": "GET /api/documents/status/{document_id}",
            "list": "GET /api/documents/list",
            "understand": "POST /api/query/understand",
            "clarify": "POST /api/agents/clarify",
            "agent_retrieve": "POST /api/agents/retrieve",
            "agent_generate": "POST /api/agents/generate",
            "memory_get": "GET /api/memory/session/{session_id}",
            "memory_clear": "DELETE /api/memory/session/{session_id}",
            "resolve": "POST /api/query/resolve",
            "analytics_summary": "GET /api/analytics/summary",
            "analytics_gaps": "GET /api/analytics/gaps",
        },
    }


@app.get("/", summary="RAG Knowledge Assistant")
def get_root_or_dashboard(request: Request):
    """Serve the RAG Knowledge Assistant web app to browsers, or JSON status to API clients."""
    accept = request.headers.get("accept", "")
    if "application/json" in accept and "text/html" not in accept:
        return JSONResponse(root())

    index_file = Path(__file__).resolve().parents[2] / "frontend" / "index.html"
    if not index_file.exists():
        index_file = Path("frontend/index.html")
    if index_file.exists():
        return FileResponse(
            index_file,
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
            },
        )
    return JSONResponse(root())


@app.get("/api/health", summary="Health Check")
def health():
    return root()
