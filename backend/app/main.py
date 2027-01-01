from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.admin import serving
from app.config import settings
from app.routers import admin, auth, chat, chat_history, interactions, movies, recommend
from app.state import app_state


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[CineMind AI] Đang khởi tạo cơ sở dữ liệu & huấn luyện mô hình ML + Vietnamese NLP...")
    app_state.startup()
    serving.restore()
    print("[CineMind AI] Hệ thống đã sẵn sàng!")
    yield


app = FastAPI(
    title="CineMind AI — Hệ thống Gợi ý Phim Thông minh (3 Khối Chủ Lực: LightGCN + PhoBERT-v2 + Qwen2.5)",
    version="5.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=False,  # xác thực bằng header X-Auth-Token, không dùng cookie
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Content-Type", "X-Auth-Token"],
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Referrer-Policy", "no-referrer")
    if request.url.path.startswith("/api/"):
        resp.headers.setdefault("Cache-Control", "no-store")  # phản hồi có dữ liệu cá nhân
        resp.headers.setdefault("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'")
    return resp

app.include_router(auth.router)
app.include_router(movies.router)
app.include_router(recommend.router)
app.include_router(interactions.router)
app.include_router(chat.router)
app.include_router(chat_history.router)
app.include_router(admin.router)


@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "movies_loaded": len(app_state.engine.movies),
        "recsys_engine": app_state.engine.lightgcn.engine_name,
        "semantic_engine": app_state.engine.semantic.engine_name,
    }
