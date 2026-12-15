from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import analytics, auth, chat, interactions, movies, recommend
from app.state import app_state


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[CineMind AI] Đang khởi tạo cơ sở dữ liệu & huấn luyện mô hình ML + Vietnamese NLP...")
    app_state.startup()
    print("[CineMind AI] Hệ thống đã sẵn sàng!")
    yield


app = FastAPI(
    title="CineMind AI — Hệ thống Gợi ý Phim Thông minh (3 Khối Chủ Lực: LightGCN + PhoBERT-v2 + Qwen2.5)",
    version="5.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(movies.router)
app.include_router(recommend.router)
app.include_router(interactions.router)
app.include_router(chat.router)
app.include_router(analytics.router)


@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "movies_loaded": len(app_state.engine.movies),
        "recsys_engine": app_state.engine.lightgcn.engine_name,
        "semantic_engine": app_state.engine.semantic.engine_name,
    }
