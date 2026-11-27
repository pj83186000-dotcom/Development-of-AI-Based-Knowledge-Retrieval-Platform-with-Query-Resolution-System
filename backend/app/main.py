"""FastAPI application entry point for the RAG Knowledge Assistant."""

from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from backend.app.api.orchestrator import router as orchestrator_router
from backend.app.api.query_understanding import router as query_understanding_router
from backend.app.api.response_generation import router as response_generation_router
from backend.app.api.retrieve import router as retrieve_router
from backend.app.api.retrieval_agent import router as retrieval_agent_router
from backend.app.api.upload import router as upload_router
from backend.app.database.connection import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="RAG Knowledge Assistant API",
    description="Document ingestion, semantic retrieval, and evidence-grounded multi-agent question answering API.",
    version="2.0.0",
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
app.include_router(retrieve_router)
app.include_router(query_understanding_router)
app.include_router(retrieval_agent_router)
app.include_router(response_generation_router)
app.include_router(orchestrator_router)


def root():
    """Service metadata dictionary, also called directly by test suites."""
    return {
        "status": "online",
        "service": "RAG Knowledge Assistant",
        "supported_formats": ["pdf", "docx", "txt", "csv"],
        "endpoints": {
            "upload": "POST /api/documents/upload",
            "status": "GET /api/documents/status/{document_id}",
            "list": "GET /api/documents/list",
            "retrieve": "POST /api/query/retrieve",
            "evaluate": "POST /api/query/evaluate",
            "understand": "POST /api/query/understand",
            "agent_retrieve": "POST /api/agents/retrieve",
            "agent_generate": "POST /api/agents/generate",
            "resolve": "POST /api/query/resolve",
            "docs": "GET /docs",
        },
    }


@app.get("/", summary="RAG Knowledge Assistant Dashboard")
def get_root_or_dashboard(request: Request):
    """Serve the RAG Knowledge Assistant Dashboard to browsers, or JSON status to API clients."""
    accept = request.headers.get("accept", "")
    if "application/json" in accept and "text/html" not in accept:
        return JSONResponse(root())

    index_file = Path(__file__).resolve().parents[2] / "frontend" / "index.html"
    if not index_file.exists():
        index_file = Path("frontend/index.html")
    if index_file.exists():
        return FileResponse(index_file)
    return JSONResponse(root())


@app.get("/api/health", summary="Root Health and Service Information")
def health():
    return root()
