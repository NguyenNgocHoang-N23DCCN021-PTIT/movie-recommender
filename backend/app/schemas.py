from typing import Annotated, List, Literal, Optional
from pydantic import BaseModel, Field, StringConstraints


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    password: str = Field(..., min_length=8, max_length=64)
    display_name: str = Field(default="", max_length=60)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=64)


class DeleteAccountRequest(BaseModel):
    password: str = Field(..., min_length=1, max_length=64)


class MoodSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=400)
    user_id: Optional[int] = None
    top_k: int = Field(default=12, ge=10, le=30)


class RatingRequest(BaseModel):
    user_id: int
    movie_id: int
    rating: float = Field(..., ge=0.5, le=5.0)


class ReviewRequest(BaseModel):
    user_id: int
    movie_id: int
    content: str = Field(..., min_length=2, max_length=1500)
    rating: Optional[float] = Field(default=None, ge=0.5, le=5.0)


class OnboardingRequest(BaseModel):
    user_id: int
    preferred_genres: List[str] = Field(default_factory=list, max_length=100)
    preferred_moods: List[str] = Field(default_factory=list, max_length=100)
    excluded_genres: List[str] = Field(default_factory=list, max_length=100)
    liked_movie_ids: List[int] = Field(default_factory=list, max_length=100)
    skipped: bool = False


class ConstraintsRequest(BaseModel):
    user_id: int
    excluded_genres: List[str] = Field(default_factory=list, max_length=100)
    today_moods: List[str] = Field(default_factory=list, max_length=100)
    only_today: bool = True
    rule_text: str = Field(default="", max_length=300)


class NaturalConstraintRequest(BaseModel):
    user_id: int
    rule_text: str = Field(..., min_length=2, max_length=300)


class DismissMovieRequest(BaseModel):
    user_id: int
    movie_id: int
    reason: str = Field(default="Không quan tâm", max_length=200)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]  # client không được tự chèn vai "system"
    content: str = Field(default="", max_length=4000)


class ChatRequest(BaseModel):
    user_id: Optional[int] = None
    message: str = Field(..., min_length=1, max_length=600)
    history: List[ChatTurn] = Field(default_factory=list, max_length=200)
    ollama_model: Optional[str] = None
    history_id: Optional[int] = Field(default=None, ge=1, lt=2**63)  # đoạn chat đang được lưu, không có thì không lưu


class ShownMovie(BaseModel):
    id: int
    match_percent: float = Field(..., ge=0, le=100, allow_inf_nan=False)


class SavedTurn(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=600)
    response: str = Field(..., min_length=1, max_length=4000)
    movies: List[ShownMovie] = Field(default_factory=list, max_length=20)


class SaveChatRequest(BaseModel):
    user_id: int  # phải khớp với phiên đăng nhập
    turns: List[SavedTurn] = Field(..., min_length=1, max_length=100)


class AIReviewRequest(BaseModel):
    user_id: Optional[int] = None
    perspective: Literal["both", "critic", "audience"] = "both"
    ollama_model: Optional[str] = None


class UserEventRequest(BaseModel):
    user_id: int
    movie_id: int
    event_type: str = Field(..., min_length=2, max_length=40)
    dwell_seconds: float = Field(default=0.0, ge=0.0, le=3600.0)


class ChatFeedbackRequest(BaseModel):
    user_id: Optional[int] = None
    prompt: str = Field(..., min_length=1, max_length=800)
    response: str = Field(..., min_length=1, max_length=2000)
    rating_vote: int = Field(..., ge=-1, le=1)  # 1 = 👍, -1 = 👎
    target_type: Literal["chat", "ai_review"] = "chat"
    movie_id: int = Field(default=0)
    comment: str = Field(default="", max_length=300)


# ---------------------------------------------------------------- trang quản trị
Tag = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)]
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
ImageUrl = Annotated[str, StringConstraints(strip_whitespace=True, max_length=500, pattern=r"^(https://[^\s\"'<>]+)?$")]
Reason = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=300)]


class AdminReasonRequest(BaseModel):
    reason: Reason


class AdminDeleteUserRequest(AdminReasonRequest):
    password: str = Field(..., min_length=1, max_length=64)


Ai1Task = Literal["understanding", "plot", "sentiment", "qwen"]
TrialText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=600)]


class AdminTrialRequest(BaseModel):
    kind: Literal["chat", "sentiment"]
    text: TrialText


class AdminCompareRequest(BaseModel):
    task: Ai1Task
    text: TrialText


class AdminServingRequest(BaseModel):
    task: Ai1Task
    choice: Annotated[str, StringConstraints(pattern=r"^[a-z0-9_]{1,40}$")]


class AdminMovieRequest(BaseModel):
    title_vi: ShortText
    title_en: ShortText
    year: int = Field(..., ge=1888, le=2100)
    runtime: int = Field(..., ge=1, le=900)
    country: Tag
    genres: List[Tag] = Field(..., min_length=1, max_length=10)
    moods: List[Tag] = Field(default_factory=list, max_length=10)
    director: ShortText
    cast: List[Tag] = Field(default_factory=list, max_length=30)
    overview_vi: Annotated[str, StringConstraints(strip_whitespace=True, min_length=10, max_length=3000)]
    poster_url: ImageUrl = ""
    backdrop_url: ImageUrl = ""
    vote_average: float = Field(default=7.0, ge=0, le=10, allow_inf_nan=False)
    popularity: float = Field(default=50.0, ge=0, le=100_000, allow_inf_nan=False)
    metascore: Optional[int] = Field(default=None, ge=0, le=100)
    rotten_tomatoes: Optional[int] = Field(default=None, ge=0, le=100)
    awards: str = Field(default="", max_length=300)
    revenue: int = Field(default=0, ge=0, le=10**13)
    budget: int = Field(default=0, ge=0, le=10**13)
