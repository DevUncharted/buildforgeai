from fastapi import APIRouter

from app.api.v1.endpoints import ai, compile, documents, health

api_router = APIRouter()

api_router.include_router(health.router, prefix="/health", tags=["health"])
api_router.include_router(compile.router, prefix="/compile", tags=["compile"])
api_router.include_router(ai.router, prefix="/ai", tags=["ai"])
api_router.include_router(documents.router, prefix="/documents", tags=["documents"])
