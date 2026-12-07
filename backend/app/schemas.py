from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class MoodSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=400)
    user_id: Optional[int] = 1
    top_k: int = Field(default=12, ge=1, le=30)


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
    liked_movie_ids: List[int] = Field(default_factory=list)


class ChatRequest(BaseModel):
    user_id: int = 1
    message: str = Field(..., min_length=1, max_length=600)
    history: List[Dict[str, str]] = Field(default_factory=list)
    gemini_api_key: Optional[str] = None


class SentimentTestRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)
