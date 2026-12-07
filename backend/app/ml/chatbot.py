"""
RAG LLM Chatbot Tư vấn Phim Tiếng Việt (CineMind Concierge):
Pipeline RAG chuẩn:
  1. Vietnamese NLP Query Understanding (phân tích tâm trạng, thể loại, phủ định, phim tham chiếu)
  2. Personalized Hybrid Retrieval (truy xuất top-5 phim từ Hybrid Engine phù hợp cả câu hỏi lẫn gu user)
  3. Grounded Context Construction (xây ngữ cảnh chính xác để tránh LLM bịa phim không có trong CSDL)
  4. LLM Generation:
     - Tự động gọi Google Gemini API (nếu có GEMINI_API_KEY)
     - Hoặc gọi OpenAI-compatible API / Local Ollama (nếu có OPENAI_API_KEY)
     - Nếu chưa cấu hình API key: trả lời bằng bộ sinh câu trả lời tiếng Việt thông minh dựa trên RAG context
       (vẫn có thẻ phim, lý do XAI, và tôn trọng điều kiện phủ định!)
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import httpx

from app.config import settings
from app.ml.hybrid_engine import HybridRecommenderEngine


class MovieRAGChatbot:
    def __init__(self, engine: HybridRecommenderEngine):
        self.engine = engine

    async def reply(
        self,
        message: str,
        user_id: Optional[int],
        user_name: str,
        user_ratings: List[Tuple[int, float]],
        history: List[Dict[str, str]],
        override_gemini_key: Optional[str] = None,
    ) -> dict:
        # Bước 1 & 2: Vietnamese NLP + Hybrid Retrieval
        search_res = self.engine.mood_semantic_search(
            query=message,
            user_id=user_id,
            user_ratings=user_ratings,
            top_k=5,
        )
        nlp_info = search_res["nlp_analysis"]
        retrieved = search_res["items"]

        # Tạo tóm tắt gu người dùng từ lịch sử
        top_liked_titles = []
        for mid, r in sorted(user_ratings, key=lambda x: -x[1])[:4]:
            if r >= 4.0 and mid in self.engine.movie_by_id:
                top_liked_titles.append(self.engine.movie_by_id[mid]["title_vi"])

        # Bước 3: Xây prompt RAG
        movies_context = "\n".join(
            f"- [{idx+1}] {it['movie']['title_vi']} ({it['movie']['year']}, {it['movie']['country']}) | "
            f"Thể loại: {', '.join(it['movie']['genres'])} | Điểm: {it['movie']['vote_average']}/10 | "
            f"Độ khớp AI: {it['match_percent']}% | Lý do: {'; '.join(it['xai_reasons'])}. "
            f"Tóm tắt: {it['movie']['overview_vi']}"
            for idx, it in enumerate(retrieved)
        )

        system_prompt = (
            "Bạn là CineMind AI — chuyên gia tư vấn điện ảnh thông minh nói tiếng Việt tự nhiên, thân thiện và tinh tế.\n"
            "QUY TẮC BẮT BUỘC (RAG Grounding):\n"
            "1. CHỈ gợi ý các bộ phim nằm trong danh sách [PHIM ĐÃ TRUY XUẤT] bên dưới, tuyệt đối không bịa phim ngoài danh sách.\n"
            "2. Giải thích ngắn gọn, giàu cảm xúc tại sao từng bộ phim hợp với tâm trạng/yêu cầu của người dùng.\n"
            "3. Nếu người dùng có yêu cầu phủ định (ví dụ: không kinh dị, tránh phim buồn), hãy xác nhận rõ bạn đã lọc bỏ thể loại đó.\n"
            "4. Trình bày gọn gàng bằng tiếng Việt (khoảng 120–220 từ), dùng gạch đầu dòng cho 3–4 phim nổi bật nhất."
        )

        user_prompt = (
            f"Người dùng: {user_name}\n"
            f"Phim người dùng từng thích: {', '.join(top_liked_titles) if top_liked_titles else 'Chưa có (người dùng mới)'}\n"
            f"Phân tích NLP tiếng Việt: tâm trạng={nlp_info['moods']}, thể loại={nlp_info['included_genres']}, "
            f"loại trừ={nlp_info['excluded_genres']}, quốc gia={nlp_info['countries']}\n\n"
            f"[PHIM ĐÃ TRUY XUẤT TỪ HỆ THỐNG HYBRID RECSYS]:\n{movies_context}\n\n"
            f"Câu hỏi của người dùng: \"{message}\""
        )

        # Bước 4: Gọi LLM (Gemini -> OpenAI -> Local RAG Fallback)
        gemini_key = (override_gemini_key or settings.GEMINI_API_KEY).strip()
        openai_key = settings.OPENAI_API_KEY.strip()

        reply_text = None
        llm_mode = "local_rag"
        llm_error = None

        if gemini_key:
            try:
                reply_text = await self._call_gemini(gemini_key, system_prompt, user_prompt, history)
                llm_mode = f"gemini ({settings.GEMINI_MODEL})"
            except Exception as e:
                llm_error = f"Gemini API lỗi: {str(e)[:120]}"

        if reply_text is None and openai_key:
            try:
                reply_text = await self._call_openai(openai_key, system_prompt, user_prompt, history)
                llm_mode = f"openai ({settings.OPENAI_MODEL})"
            except Exception as e:
                llm_error = f"OpenAI API lỗi: {str(e)[:120]}"

        if reply_text is None:
            reply_text = self._generate_local_rag_reply(
                user_name=user_name,
                nlp_info=nlp_info,
                retrieved=retrieved,
                filtered_out=search_res["filtered_out_by_negation"],
                top_liked_titles=top_liked_titles,
            )

        return {
            "reply": reply_text,
            "mode": llm_mode,
            "llm_note": llm_error,
            "nlp_analysis": nlp_info,
            "filtered_out_by_negation": search_res["filtered_out_by_negation"],
            "recommended_movies": [
                {
                    "id": it["movie"]["id"],
                    "title_vi": it["movie"]["title_vi"],
                    "year": it["movie"]["year"],
                    "genres": it["movie"]["genres"],
                    "poster_url": it["movie"]["poster_url"],
                    "vote_average": it["movie"]["vote_average"],
                    "match_percent": it["match_percent"],
                    "xai_reasons": it["xai_reasons"],
                }
                for it in retrieved[:4]
            ],
        }

    async def _call_gemini(
        self, api_key: str, system_prompt: str, user_prompt: str, history: List[Dict[str, str]]
    ) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{settings.GEMINI_MODEL}:generateContent?key={api_key}"
        )
        contents = []
        for turn in history[-4:]:
            role = "user" if turn.get("role") == "user" else "model"
            contents.append({"role": role, "parts": [{"text": turn.get("content", "")}]})
        contents.append({"role": "user", "parts": [{"text": user_prompt}]})

        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {"temperature": 0.7, "maxOutputTokens": 600},
        }
        async with httpx.AsyncClient(timeout=25.0) as client:
            r = await client.post(url, json=payload)
            r.raise_for_status()
            data = r.json()
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()

    async def _call_openai(
        self, api_key: str, system_prompt: str, user_prompt: str, history: List[Dict[str, str]]
    ) -> str:
        url = f"{settings.OPENAI_BASE_URL.rstrip('/')}/chat/completions"
        messages = [{"role": "system", "content": system_prompt}]
        for turn in history[-4:]:
            messages.append({"role": turn.get("role", "user"), "content": turn.get("content", "")})
        messages.append({"role": "user", "content": user_prompt})

        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {"model": settings.OPENAI_MODEL, "messages": messages, "temperature": 0.7, "max_tokens": 600}
        async with httpx.AsyncClient(timeout=25.0) as client:
            r = await client.post(url, headers=headers, json=payload)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()

    @staticmethod
    def _generate_local_rag_reply(
        user_name: str,
        nlp_info: dict,
        retrieved: List[dict],
        filtered_out: int,
        top_liked_titles: List[str],
    ) -> str:
        parts = []
        moods = nlp_info.get("moods", [])
        inc = nlp_info.get("included_genres", [])
        exc = nlp_info.get("excluded_genres", [])
        countries = nlp_info.get("countries", [])

        intro = f"Chào {user_name}! Dựa trên phân tích ngữ nghĩa tiếng Việt"
        tags = []
        if moods:
            tags.append(f"tâm trạng **{', '.join(moods)}**")
        if inc:
            tags.append(f"thể loại **{', '.join(inc)}**")
        if countries:
            tags.append(f"điện ảnh **{', '.join(countries)}**")
        if tags:
            intro += f" ({' · '.join(tags)})"
        if top_liked_titles:
            intro += " kết hợp hồ sơ sở thích cá nhân của bạn"
        intro += ", mình gợi ý những bộ phim phù hợp nhất:"
        parts.append(intro)

        if exc:
            parts.append(
                f"*(Đã tự động lọc bỏ **{filtered_out} phim** thuộc thể loại {', '.join(exc)} theo yêu cầu phủ định của bạn.)*"
            )

        for idx, it in enumerate(retrieved[:3], start=1):
            m = it["movie"]
            reason = it["xai_reasons"][0] if it["xai_reasons"] else "Rất hợp gu của bạn"
            short_ov = m["overview_vi"][:135].rstrip() + ("..." if len(m["overview_vi"]) > 135 else "")
            parts.append(
                f"**{idx}. {m['title_vi']} ({m['year']})** — Độ khớp AI **{it['match_percent']}%**\n"
                f"• *{reason}*\n"
                f"• {short_ov}"
            )

        parts.append("Bạn bấm trực tiếp vào thẻ phim bên dưới để xem chi tiết, đánh giá hoặc hỏi mình lọc kỹ hơn nhé!")
        return "\n\n".join(parts)
