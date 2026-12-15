from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    password: str = Field(..., min_length=4, max_length=64)
    display_name: str = Field(default="", max_length=60)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=64)


class MoodSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=400)
    user_id: Optional[int] = 1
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
    preferred_genres: List[str] = Field(default_factory=list)
    preferred_moods: List[str] = Field(default_factory=list)
    excluded_genres: List[str] = Field(default_factory=list)
    liked_movie_ids: List[int] = Field(default_factory=list)
    skipped: bool = False


class ConstraintsRequest(BaseModel):
    user_id: int
    excluded_genres: List[str] = Field(default_factory=list)
    today_moods: List[str] = Field(default_factory=list)
    only_today: bool = True
    rule_text: str = ""


class NaturalConstraintRequest(BaseModel):
    user_id: int
    rule_text: str = Field(..., min_length=2, max_length=300)


class DismissMovieRequest(BaseModel):
    user_id: int
    movie_id: int
    reason: str = "Không quan tâm"


class ChatRequest(BaseModel):
    user_id: int = 1
    message: str = Field(..., min_length=1, max_length=600)
    history: List[Dict[str, str]] = Field(default_factory=list)
    ollama_model: Optional[str] = None


class SentimentTestRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)


class AIReviewRequest(BaseModel):
    user_id: int = 1
    perspective: str = Field(default="both")  # "both" | "critic" | "audience"
    ollama_model: Optional[str] = None


class UserEventRequest(BaseModel):
    user_id: int
    movie_id: int
    event_type: str = Field(..., min_length=2, max_length=40)
    dwell_seconds: float = Field(default=0.0, ge=0.0, le=3600.0)


class ChatFeedbackRequest(BaseModel):
    user_id: int = 1
    prompt: str = Field(..., min_length=1, max_length=800)
    response: str = Field(..., min_length=1, max_length=2000)
    rating_vote: int = Field(..., ge=-1, le=1)  # 1 = 👍, -1 = 👎
    target_type: str = Field(default="chat")  # "chat" | "ai_review"
    movie_id: int = Field(default=0)
    comment: str = Field(default="", max_length=300)
