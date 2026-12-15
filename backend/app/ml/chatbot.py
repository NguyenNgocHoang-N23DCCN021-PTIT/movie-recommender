"""
RAG Local LLM Chatbot Tư vấn Phim Tiếng Việt (CineMind Concierge v4.0):
Pipeline RAG chuẩn kết hợp Mô hình Ngôn ngữ Mở chạy nội bộ (Ollama Local LLM):
  1. Vietnamese NLP Query Understanding (phân tích tâm trạng, thể loại, phủ định, phim tham chiếu)
  2. Personalized Hybrid Retrieval (truy xuất top-5 phim từ Hybrid Engine: LightGCN + EASE^R + SVD + NeuMF + BGE-M3)
  3. Grounded Context Construction (xây ngữ cảnh chính xác để tránh LLM bịa phim không có trong CSDL)
  4. Local LLM Generation (100% tự chủ, không phụ thuộc Gemini/OpenAI trả phí):
     - Tự động gọi Ollama Local LLM chạy trên máy (mặc định qwen2.5:3b, hỗ trợ chuyển sang qwen3.5:4b, llama3.2...)
     - Nếu Ollama đang tắt: tự động fallback sang Local Grounded RAG (vẫn có thẻ phim, XAI, và tôn trọng phủ định!)
"""

from __future__ import annotations
import json
import re
from typing import Dict, List, Optional, Tuple
import httpx

from app.config import settings
from app.ml.hybrid_engine import HybridRecommenderEngine, format_revenue_short


class MovieRAGChatbot:
    def __init__(self, engine: HybridRecommenderEngine):
        self.engine = engine

    async def check_ollama_status(self) -> dict:
        """Kiểm tra Ollama Local server có đang chạy không và liệt kê các model đã tải trên máy."""
        base_url = settings.OLLAMA_BASE_URL.rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=2.5) as client:
                r = await client.get(f"{base_url}/api/tags")
                r.raise_for_status()
                models = [m.get("name", "") for m in r.json().get("models", []) if m.get("name")]
                return {
                    "online": True,
                    "base_url": base_url,
                    "default_model": settings.OLLAMA_MODEL,
                    "available_models": models,
                }
        except Exception as e:
            return {
                "online": False,
                "base_url": base_url,
                "default_model": settings.OLLAMA_MODEL,
                "available_models": [],
                "error": str(e)[:120],
            }

    @staticmethod
    def _classify_intent(message: str, nlp_info: dict, history: List[Dict[str, str]]) -> str:
        """
        Phân loại ý định 3 nhánh (3-Way Intent Routing):
        1. 'recommend_movie': User đã nêu rõ gu/tâm trạng/thể loại/quốc gia/phim tham chiếu,
           HOẶC user yêu cầu gợi ý luôn ('gợi ý luôn đi', 'chọn đại', 'theo gu của mình').
        2. 'clarify_movie': User hỏi tìm phim quá chung chung ('chán quá có phim gì hay không',
           'gợi ý phim đi', 'xem gì bây giờ') -> chưa vội tung phim, hỏi thêm xem có muốn tư vấn
           nhanh để hiểu rõ gu trước khi gợi ý không!
        3. 'chitchat': Trò chuyện bình thường không liên quan tìm phim ('hiểu tôi nói gì không', 'xin chào'...).
        """
        low = message.lower().strip()

        # Người dùng chủ động bảo gợi ý luôn khỏi cần hỏi thêm
        force_recommend_triggers = [
            "gợi ý luôn", "goi y luon", "chọn luôn", "chon luon", "tùy bạn", "tuy ban",
            "theo gu của mình", "theo gu cua minh", "theo lịch sử", "theo lich su",
            "khỏi hỏi", "khoi hoi", "đưa luôn", "dua luon", "chọn đại", "chon dai",
            "cứ gợi ý", "cu goi y",
        ]
        if any(kw in low for kw in force_recommend_triggers):
            return "recommend_movie"

        # Kiểm tra xem user đã cung cấp thông tin đủ cụ thể chưa
        has_specific_signal = bool(
            nlp_info.get("included_genres")
            or nlp_info.get("excluded_genres")
            or nlp_info.get("moods")
            or nlp_info.get("countries")
            or nlp_info.get("referenced_titles")
        )
        if has_specific_signal:
            return "recommend_movie"

        # Các câu hỏi phim chung chung (vague movie queries)
        movie_triggers = [
            "phim", "xem gì", "xem gi", "coi gì", "coi gi", "gợi ý", "goi y",
            "đề xuất", "de xuat", "tư vấn", "tu van", "review", "đánh giá",
            "movie", "film", "netflix", "bom tấn", "tối nay xem", "cuối tuần xem",
            "tìm giúp", "tim giup", "có bộ nào", "co bo nao",
        ]
        vague_bored_triggers = [
            "chán quá", "chan qua", "buồn chán", "buon chan", "rảnh quá", "ranh qua",
            "không biết xem gì", "khong biet xem gi", "không có gì xem", "khong co gi xem",
            "kiếm gì xem", "kiem gi xem", "kiếm gì coi", "kiem gi coi",
        ]
        asks_for_movie = any(kw in low for kw in movie_triggers) or any(kw in low for kw in vague_bored_triggers)
        if asks_for_movie:
            # Nếu câu có tên riêng / từ khóa cụ thể dài (VD: hỏi về đạo diễn, diễn viên, giải thưởng) -> recommend
            deep_detail_kws = ["đạo diễn", "dao dien", "diễn viên", "dien vien", "oscar", "doanh thu", "metascore", "rotten"]
            if any(kw in low for kw in deep_detail_kws):
                return "recommend_movie"
            # Còn lại là hỏi chung chung -> hỏi lại để hiểu rõ gu trước khi gợi ý!
            return "clarify_movie"

        return "chitchat"

    @staticmethod
    def _format_episodic_memory(user_memories: Optional[List[dict]]) -> str:
        """Đề xuất 1: Xây khối Ký ức Tương tác Tốt (Episodic Few-Shot Memory) từ các phản hồi được user chấm 👍."""
        if not user_memories:
            return ""
        lines = [
            f"- User từng khen 👍 câu trả lời kiểu: \"{m['response'][:180].replace(chr(10), ' ')}...\""
            for m in user_memories[:2]
        ]
        return (
            "\n\n[KÝ ỨC PHONG CÁCH USER YÊU THÍCH (EPISODIC MEMORY — HỌC TỪ PHẢN HỒI 👍)]:\n"
            + "\n".join(lines)
            + "\nHãy giữ giọng văn, độ dài và cách trình bày tinh tế tương tự những câu trả lời mà người dùng từng thích."
        )

    async def reply(
        self,
        message: str,
        user_id: Optional[int],
        user_name: str,
        user_ratings: List[Tuple[int, float]],
        history: List[Dict[str, str]],
        override_ollama_model: Optional[str] = None,
        extra_excluded_genres: Optional[List[str]] = None,
        user_memories: Optional[List[dict]] = None,
    ) -> dict:
        target_model = (override_ollama_model or settings.OLLAMA_MODEL).strip() or settings.OLLAMA_MODEL

        # Bước 0: Phân tích NLP trên câu gốc của user & Phân loại Ý định 3 nhánh
        raw_parsed = self.engine.nlp.parse_query(message, self.engine.known_titles).to_dict()
        intent = self._classify_intent(message, raw_parsed, history)

        # Nhánh A: Trò chuyện tự do (chitchat) -> trả lời trực tiếp, không ép gợi ý phim
        if intent == "chitchat":
            chat_sys = (
                "Bạn là CineMind AI — trợ lý điện ảnh thông minh nói tiếng Việt tự nhiên, gần gũi và lịch sự.\n"
                "Người dùng đang trò chuyện bình thường chứ CHƯA yêu cầu gợi ý phim.\n"
                "QUY TẮC:\n"
                "1. Trả lời TRỰC TIẾP, tự nhiên và ngắn gọn (1–3 câu) đúng vào câu người dùng vừa hỏi.\n"
                "2. KHÔNG tự ý liệt kê danh sách phim khi người dùng chưa hỏi.\n"
                "3. Nếu phù hợp, chỉ nhắc nhẹ 1 câu rằng bạn luôn sẵn sàng gợi ý phim hoặc review phim khi họ cần."
            )
            chat_user = f"Người dùng ({user_name}) vừa nói: \"{message}\""

            reply_text = None
            llm_mode = "local_rag"
            llm_error = None
            try:
                reply_text = await self._call_ollama(
                    model=target_model,
                    system_prompt=chat_sys,
                    user_prompt=chat_user,
                    history=history,
                    json_mode=False,
                )
                if reply_text:
                    llm_mode = f"ollama ({target_model})"
            except Exception as e:
                llm_error = f"Ollama Local ({target_model}) chưa sẵn sàng: {str(e)[:100]}"

            if not reply_text:
                reply_text = (
                    f"Mình hiểu rõ bạn đang nói gì chứ {user_name}! Mình là CineMind AI — trợ lý điện ảnh tiếng Việt. "
                    f"Khi nào bạn muốn tìm phim theo tâm trạng, lọc thể loại hay hỏi review phim thì cứ nhắn mình nhé!"
                )

            return {
                "reply": reply_text,
                "mode": llm_mode,
                "intent": intent,
                "llm_note": llm_error,
                "nlp_analysis": raw_parsed,
                "filtered_out_by_negation": 0,
                "suggested_replies": [],
                "recommended_movies": [],
            }

        # Nhánh B: User hỏi phim quá chung chung ('chán quá có phim gì hay không') -> Hỏi thêm để tư vấn chuẩn gu!
        if intent == "clarify_movie":
            clarify_sys = (
                "Bạn là CineMind AI — chuyên gia tư vấn điện ảnh thông minh nói tiếng Việt tự nhiên, tinh tế và biết lắng nghe.\n"
                "Người dùng vừa hỏi tìm phim một cách CHUNG CHUNG (ví dụ: 'chán quá có phim gì hay không', 'xem gì bây giờ').\n"
                "QUY TẮC BẮT BUỘC:\n"
                "1. TUYỆT ĐỐI CHƯA vội liệt kê tên bất kỳ bộ phim nào lúc này.\n"
                "2. Đồng cảm ngắn gọn với tâm trạng của người dùng (1 câu).\n"
                "3. Hỏi rõ xem họ CÓ MUỐN được bạn tư vấn nhanh 1–2 câu để hiểu rõ gu rồi gợi ý cho chuẩn không — "
                "gợi mở nhẹ nhàng các hướng như: muốn phim cười xả stress, hành động cuốn hút, hack não, hay chữa lành nhẹ nhàng; "
                "và có thể loại nào muốn tránh hôm nay không (hoặc nếu lười chọn thì nói 'gợi ý luôn' để bạn đề xuất ngay theo sở thích)."
            )
            clarify_user = f"Người dùng ({user_name}) vừa nhắn: \"{message}\""

            reply_text = None
            llm_mode = "local_rag"
            llm_error = None
            try:
                reply_text = await self._call_ollama(
                    model=target_model,
                    system_prompt=clarify_sys,
                    user_prompt=clarify_user,
                    history=history,
                    json_mode=False,
                )
                if reply_text:
                    llm_mode = f"ollama ({target_model})"
            except Exception as e:
                llm_error = f"Ollama Local ({target_model}) chưa sẵn sàng: {str(e)[:100]}"

            if not reply_text:
                reply_text = (
                    f"Nghe là thấy {user_name} đang hơi chán rồi nè! Để mình gợi ý đúng bộ phim xem vào là cuốn ngay, "
                    f"bạn có muốn mình tư vấn nhanh 1 chút để hiểu rõ gu lúc này không?\n\n"
                    f"• Bạn đang muốn kiểu **cười xả stress (Hài hước)**, **hành động mãn nhãn**, **hack não đấu trí**, hay **chữa lành nhẹ nhàng**?\n"
                    f"• Hôm nay có thể loại nào bạn muốn **tránh** (ví dụ: không kinh dị, không phim buồn) không?\n\n"
                    f"*(Hoặc nếu lười chọn, bạn cứ bấm **“Gợi ý luôn theo gu của mình”** bên dưới nhé!)*"
                )

            return {
                "reply": reply_text,
                "mode": llm_mode,
                "intent": intent,
                "llm_note": llm_error,
                "nlp_analysis": raw_parsed,
                "filtered_out_by_negation": 0,
                "suggested_replies": [
                    "Muốn xem phim hài hước, giải trí xả stress",
                    "Muốn xem phim hành động hoặc hack não cuốn hút",
                    "Muốn xem phim chữa lành nhẹ nhàng, không kinh dị",
                    "Thôi gợi ý luôn theo gu của mình đi",
                ],
                "recommended_movies": [],
            }

        # Nhánh C ('recommend_movie'): Vietnamese NLP + Hybrid Retrieval (tôn trọng ràng buộc thể loại bị chặn hôm nay)
        search_res = self.engine.mood_semantic_search(
            query=message,
            user_id=user_id,
            user_ratings=user_ratings,
            extra_excluded_genres=extra_excluded_genres,
            top_k=5,
        )
        nlp_info = search_res["nlp_analysis"]
        if extra_excluded_genres:
            nlp_info["excluded_genres"] = sorted(set(nlp_info.get("excluded_genres", [])) | set(extra_excluded_genres))
        retrieved = search_res["items"]

        # Tạo tóm tắt gu người dùng từ lịch sử
        top_liked_titles = []
        for mid, r in sorted(user_ratings, key=lambda x: -x[1])[:4]:
            if r >= 4.0 and mid in self.engine.movie_by_id:
                top_liked_titles.append(self.engine.movie_by_id[mid]["title_vi"])

        # Bước 3: Xây prompt RAG
        movies_context = "\n".join(
            f"- {it['movie']['title_vi']} ({it['movie']['year']}, {it['movie']['country']}) | "
            f"Thể loại: {', '.join(it['movie']['genres'])} | Điểm: {it['movie']['vote_average']}/10 | "
            f"Độ khớp AI: {it['match_percent']}% | Lý do: {'; '.join(it['xai_reasons'])}. "
            f"Tóm tắt: {it['movie']['overview_vi']}"
            for it in retrieved
        )

        memory_block = self._format_episodic_memory(user_memories)
        system_prompt = (
            "Bạn là CineMind AI — chuyên gia tư vấn điện ảnh thông minh nói tiếng Việt tự nhiên, thân thiện và tinh tế.\n"
            "QUY TẮC BẮT BUỘC (RAG Grounding):\n"
            "1. Trả lời trực tiếp câu hỏi của người dùng bằng giọng điệu tự nhiên (KHÔNG copy thô các ký hiệu `[1]`, `| Thể loại: | Điểm:` từ dữ liệu).\n"
            "2. CHỈ gợi ý các bộ phim nằm trong danh sách [PHIM ĐÃ TRUY XUẤT] bên dưới, tuyệt đối không bịa phim ngoài danh sách.\n"
            "3. Giải thích ngắn gọn, giàu cảm xúc tại sao từng bộ phim hợp với tâm trạng/yêu cầu của người dùng.\n"
            "4. Nếu người dùng có yêu cầu phủ định (ví dụ: không kinh dị, tránh phim buồn), hãy xác nhận rõ bạn đã lọc bỏ thể loại đó.\n"
            "5. Trình bày gọn gàng bằng tiếng Việt (khoảng 120–200 từ), dùng gạch đầu dòng cho 3 phim nổi bật nhất."
            + memory_block
        )

        user_prompt = (
            f"Người dùng: {user_name}\n"
            f"Phim người dùng từng thích: {', '.join(top_liked_titles) if top_liked_titles else 'Chưa có (người dùng mới)'}\n"
            f"Phân tích NLP tiếng Việt: tâm trạng={nlp_info['moods']}, thể loại={nlp_info['included_genres']}, "
            f"loại trừ={nlp_info['excluded_genres']}, quốc gia={nlp_info['countries']}\n\n"
            f"[PHIM ĐÃ TRUY XUẤT TỪ HỆ THỐNG HYBRID RECSYS]:\n{movies_context}\n\n"
            f"Câu hỏi của người dùng: \"{message}\""
        )

        # Bước 4: Gọi Ollama Local LLM (100% chạy trên máy) -> Fallback Local Grounded RAG nếu Ollama đang tắt
        reply_text = None
        llm_mode = "local_rag"
        llm_error = None

        try:
            reply_text = await self._call_ollama(
                model=target_model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                history=history,
                json_mode=False,
            )
            if reply_text:
                llm_mode = f"ollama ({target_model})"
        except Exception as e:
            llm_error = f"Ollama Local ({target_model}) chưa sẵn sàng, đang dùng Local RAG: {str(e)[:110]}"

        if not reply_text:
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
            "intent": intent,
            "episodic_memories_used": len(user_memories or []),
            "llm_note": llm_error,
            "nlp_analysis": nlp_info,
            "filtered_out_by_negation": search_res["filtered_out_by_negation"],
            "suggested_replies": [],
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

    async def _call_ollama(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        history: List[Dict[str, str]],
        json_mode: bool = False,
    ) -> str:
        url = f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/chat"
        messages = [{"role": "system", "content": system_prompt}]
        for turn in history[-4:]:
            role = "user" if turn.get("role") == "user" else "assistant"
            messages.append({"role": role, "content": turn.get("content", "")})
        messages.append({"role": "user", "content": user_prompt})

        payload: dict = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.45 if json_mode else 0.65,
                "num_predict": 900 if json_mode else 550,
            },
        }
        if json_mode:
            payload["format"] = "json"
        if "qwen3" in model.lower() or "deepseek-r1" in model.lower():
            payload["think"] = False

        async with httpx.AsyncClient(timeout=60.0) as client:
            r = await client.post(url, json=payload)
            r.raise_for_status()
            raw = r.json().get("message", {}).get("content", "")
            # Loại bỏ thẻ <think>...</think> nếu model reasoning có sinh ra
            cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
            return cleaned

    async def classify_sentiment_with_llm(
        self,
        text: str,
        override_ollama_model: Optional[str] = None,
    ) -> Optional[dict]:
        """
        Model 1 Multi-Task: Dùng trực tiếp Qwen2.5-3B (Ollama Local) phân loại cảm xúc tiếng Việt 3 nhãn gốc (NEG/NEU/POS).
        Trả về dict chuẩn SentimentResult hoặc None nếu Ollama đang tắt (để fallback tức thời).
        """
        target_model = (override_ollama_model or settings.OLLAMA_MODEL).strip() or settings.OLLAMA_MODEL
        sys_p = (
            "Bạn là Model 1 (Chuyên gia Phân tích Cảm xúc Tiếng Việt của CineMind AI).\n"
            "Hãy phân loại bình luận sau vào ĐÚNG 1 trong 3 nhãn gốc: NEG (Tiêu cực), NEU (Trung lập), POS (Tích cực).\n"
            "Lưu ý trọng số khía cạnh phim: nếu câu khen nhân vật/hình ảnh nhưng chê phim/kịch bản dở -> nhãn là NEG.\n"
            "BẮT BUỘC trả về duy nhất JSON hợp lệ:\n"
            '{"label": "NEG|NEU|POS", "confidence": 0.0-1.0, "score": -1.0..1.0, "reason": "giải thích 1 câu ngắn"}'
        )
        try:
            raw = await self._call_ollama(
                model=target_model,
                system_prompt=sys_p,
                user_prompt=f"Bình luận tiếng Việt cần phân loại: \"{text}\"",
                history=[],
                json_mode=True,
            )
            start, end = raw.find("{"), raw.rfind("}")
            if start == -1 or end == -1:
                return None
            data = json.loads(raw[start : end + 1])
            lbl = str(data.get("label", "NEU")).upper().strip()
            if lbl not in ("NEG", "NEU", "POS"):
                lbl = "NEU"
            lbl_vi = {"NEG": "Tiêu cực", "NEU": "Trung lập", "POS": "Tích cực"}[lbl]
            conf = float(max(0.5, min(0.99, float(data.get("confidence", 0.85)))))
            default_sc = 0.75 if lbl == "POS" else (-0.75 if lbl == "NEG" else 0.0)
            score = float(max(-1.0, min(1.0, float(data.get("score", default_sc)))))
            if lbl == "NEG" and score > 0:
                score = -abs(score)
            elif lbl == "POS" and score < 0:
                score = abs(score)
            implied = round(max(1.0, min(5.0, 3.0 + score * 2.0)), 2)
            return {
                "label": lbl,
                "label_vi": lbl_vi,
                "score": round(score, 3),
                "confidence": round(conf, 3),
                "implied_rating": implied,
                "engine": f"Model 1: Ollama Local ({target_model})",
                "reason": str(data.get("reason", "")),
                "matched_positive": [],
                "matched_negative": [],
            }
        except Exception:
            return None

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

    async def generate_dual_movie_review(
        self,
        movie: dict,
        perspective: str,
        ml_stats: dict,
        community_reviews: List[dict],
        user_predicted_score: Optional[float] = None,
        override_ollama_model: Optional[str] = None,
        user_memories: Optional[List[dict]] = None,
    ) -> dict:
        """
        Sinh bài AI Review phim không spoil theo 2 góc nhìn tách biệt:
        1. Góc nhìn Chuyên gia phê bình điện ảnh (nghệ thuật, đạo diễn, kịch bản, Metascore, Rotten Tomatoes, Oscar)
        2. Góc nhìn Người xem / User thực tế (trải nghiệm giải trí, cảm xúc, nhịp phim, ai nên xem, điểm khán giả)
        Sử dụng Ollama Local LLM (JSON mode) + fallback thông minh grounded 100% vào dữ liệu thật.
        """
        rev_str = format_revenue_short(movie.get("revenue") or 0) or "Chưa công bố"
        meta = movie.get("metascore")
        rt = movie.get("rotten_tomatoes")
        awards = movie.get("awards") or "Chưa ghi nhận giải thưởng lớn"
        ml_avg = ml_stats.get("avg_rating")
        ml_cnt = ml_stats.get("count", 0)

        critic_score_label = " · ".join(
            p for p in [
                f"Metascore {meta}/100" if meta is not None else "",
                f"🍅 {rt}% Rotten Tomatoes" if rt is not None else "",
            ] if p
        ) or f"Đánh giá chuyên môn từ dữ liệu TMDB ({movie['vote_average']}/10)"

        audience_score_label = " · ".join(
            p for p in [
                f"★ {movie['vote_average']}/10 TMDB",
                f"{ml_avg:.2f}/5★ MovieLens ({ml_cnt} lượt)" if ml_avg and ml_cnt > 0 else "",
                f"Doanh thu {rev_str}" if rev_str != "Chưa công bố" else "",
            ] if p
        )

        recent_comments = "; ".join(r["content"][:100] for r in community_reviews[:4]) or "Chưa có bình luận nội bộ"
        movie_facts = (
            f"Tên phim: {movie['title_vi']} ({movie['title_en']}, {movie['year']})\n"
            f"Thời lượng: {movie['runtime']} phút | Thể loại: {', '.join(movie['genres'])} | Tâm trạng: {', '.join(movie.get('moods', []))}\n"
            f"Đạo diễn: {movie['director']} | Diễn viên: {', '.join(movie.get('cast', [])[:5])}\n"
            f"Điểm chuyên gia: {critic_score_label} | Giải thưởng: {awards}\n"
            f"Điểm khán giả: {audience_score_label}\n"
            f"Tóm tắt: {movie['overview_vi']}\n"
            f"Bình luận cộng đồng: {recent_comments}"
        )

        system_prompt = (
            "Bạn là hệ thống AI Review Điện ảnh song song 2 góc nhìn bằng tiếng Việt tự nhiên, sắc sảo và KHÔNG SPOIL kết phim.\n"
            "BẮT BUỘC trả về duy nhất một đối tượng JSON hợp lệ (không bọc markdown ```json) đúng cấu trúc:\n"
            "{\n"
            '  "critic_review": {\n'
            '    "headline": "Tiêu đề ngắn gọn sắc sảo kiểu nhà phê bình",\n'
            '    "analysis": "Đoạn phân tích 3-4 câu sâu sắc về tay nghề đạo diễn, cấu trúc kịch bản, diễn xuất, giá trị nghệ thuật dựa trên dữ liệu phim",\n'
            '    "strengths": ["Điểm mạnh nghệ thuật 1", "Điểm mạnh nghệ thuật 2", "Điểm mạnh nghệ thuật 3"],\n'
            '    "caveats": ["Lưu ý/Hạn chế khách quan 1", "Lưu ý 2"],\n'
            '    "verdict": "Kết luận ngắn gọn 1 câu của nhà phê bình"\n'
            "  },\n"
            '  "audience_review": {\n'
            '    "headline": "Tiêu đề gần gũi kiểu review của khán giả vừa xem xong",\n'
            '    "analysis": "Đoạn cảm nhận 3-4 câu chân thật như người xem thực tế (mức độ cuốn hút, cảm xúc, nhịp phim, xem có bị buồn ngủ không)",\n'
            '    "who_should_watch": "Mô tả nhóm người xem sẽ cực kỳ thích phim này",\n'
            '    "watch_vibe": "Bối cảnh xem lý tưởng (VD: xem cuối tuần cùng gia đình / xem một mình tối muộn...)",\n'
            '    "verdict": "Chốt hạ 1 câu kiểu người dùng: Có đáng dành thời gian xem không?"\n'
            "  }\n"
            "}"
            + self._format_episodic_memory(user_memories)
        )

        user_prompt = f"Hãy viết bài AI review phim theo 2 góc nhìn (Chuyên gia & Người xem) dựa trên dữ liệu thực tế sau:\n\n{movie_facts}"

        target_model = (override_ollama_model or settings.OLLAMA_MODEL).strip() or settings.OLLAMA_MODEL
        parsed_json = None
        mode = "local_ai_grounded"
        llm_note = None

        try:
            raw = await self._call_ollama(
                model=target_model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                history=[],
                json_mode=True,
            )
            parsed_json = self._extract_json_block(raw)
            if parsed_json:
                mode = f"ollama ({target_model})"
            else:
                llm_note = f"Ollama ({target_model}) trả JSON chưa đúng khuôn, fallback sang Local AI Grounded."
        except Exception as e:
            llm_note = f"Ollama Local ({target_model}) fallback sang Local AI: {str(e)[:90]}"

        if parsed_json is None:
            parsed_json = self._build_local_dual_review(
                movie=movie,
                ml_avg=ml_avg,
                ml_cnt=ml_cnt,
                rev_str=rev_str,
                user_predicted_score=user_predicted_score,
            )

        critic = parsed_json.get("critic_review", {})
        audience = parsed_json.get("audience_review", {})
        critic["persona"] = "Nhà phê bình điện ảnh (Góc nhìn Chuyên gia)"
        critic["score_label"] = critic_score_label
        audience["persona"] = "Khán giả đại chúng (Góc nhìn Người xem thực tế)"
        audience["score_label"] = audience_score_label

        return {
            "movie_id": movie["id"],
            "perspective": perspective,
            "mode": mode,
            "llm_note": llm_note,
            "critic_review": critic if perspective in ("both", "critic") else None,
            "audience_review": audience if perspective in ("both", "audience") else None,
        }

    @staticmethod
    def _extract_json_block(text: str) -> Optional[dict]:
        cleaned = text.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1:
            return None
        try:
            data = json.loads(cleaned[start : end + 1])
            if "critic_review" in data and "audience_review" in data:
                return data
        except Exception:
            return None
        return None

    @staticmethod
    def _build_local_dual_review(
        movie: dict,
        ml_avg: Optional[float],
        ml_cnt: int,
        rev_str: str,
        user_predicted_score: Optional[float],
    ) -> dict:
        title = movie["title_vi"]
        year = movie["year"]
        runtime = movie["runtime"]
        director = movie["director"]
        cast = ", ".join(movie.get("cast", [])[:3]) or "dàn diễn viên thực lực"
        genres = movie.get("genres", ["Tâm lý"])
        moods = movie.get("moods", ["sâu lắng"])
        meta = movie.get("metascore")
        rt = movie.get("rotten_tomatoes")
        va = float(movie.get("vote_average") or 7.5)
        awards = movie.get("awards") or ""
        rev = int(movie.get("revenue") or 0)

        # --- 1. Góc nhìn Chuyên gia phê bình ---
        if (meta is not None and meta >= 80) or (rt is not None and rt >= 88):
            c_tier = "kiệt tác điện ảnh được giới phê bình ca ngợi rộng rãi"
            c_headline = f"Chuẩn mực nghệ thuật của dòng phim {genres[0]} ({year})"
            c_verdict = "Tác phẩm xuất sắc về cả ngôn ngữ điện ảnh lẫn chiều sâu kịch bản, rất đáng xem để thưởng thức nghệ thuật thứ bảy."
        elif (meta is not None and meta >= 65) or (rt is not None and rt >= 70):
            c_tier = "tác phẩm chắc tay, cân bằng tốt giữa nghệ thuật và tính đại chúng"
            c_headline = f"Dấu ấn đạo diễn rõ nét trong một tác phẩm {genres[0]} chỉn chu"
            c_verdict = "Một bộ phim có chất lượng chuyên môn vững vàng, ghi điểm nhờ cách kể chuyện mạch lạc và diễn xuất thuyết phục."
        else:
            c_tier = "tác phẩm thiên về giải trí và trải nghiệm thị giác hơn là tính hàn lâm"
            c_headline = f"Đánh giá khách quan: Giải trí ổn định nhưng còn tranh cãi về chiều sâu"
            c_verdict = "Dù không phải tác phẩm chiều lòng giới phê bình khó tính nhất, phim vẫn hoàn thành tròn trịa vai trò giải trí theo đúng thể loại."

        award_sentence = (
            f" Ghi nhận giải thưởng ({awards}) càng củng cố vị thế chuyên môn của phim."
            if awards
            else ""
        )
        critic_analysis = (
            f"Dưới bàn tay chỉ đạo của đạo diễn {director}, '{title}' ({year}) được nhìn nhận là {c_tier}. "
            f"Cấu trúc kịch bản khai thác hiệu quả chất liệu {', '.join(genres[:2])} trong thời lượng {runtime} phút, "
            f"kết hợp màn hóa thân nổi bật của {cast}.{award_sentence}"
        )

        strengths = [
            f"Dấu ấn dàn dựng chắc tay của đạo diễn {director} cùng nhịp kể chuyện hợp lý ({runtime} phút).",
            f"Diễn xuất có chiều sâu từ {cast}, tạo sự kết nối cảm xúc rõ rệt.",
        ]
        if meta is not None and meta >= 75:
            strengths.append(f"Được giới phê bình đồng thuận cao (Metascore {meta}/100{f', 🍅 {rt}%' if rt else ''}).")
        elif rev >= 300_000_000:
            strengths.append(f"Sức hút thương mại ấn tượng toàn cầu với doanh thu phòng vé {rev_str}.")
        else:
            strengths.append(f"Không khí phim đặc trưng ({', '.join(moods[:2])}), bám sát tinh thần thể loại {genres[0]}.")

        caveats = []
        if runtime >= 145:
            caveats.append(f"Thời lượng khá dài ({runtime} phút), đòi hỏi người xem kiên nhẫn theo dõi trọn mạch phim.")
        if year <= 1985:
            caveats.append(f"Ra mắt năm {year} nên tiết tấu và kỹ thuật quay mang phong cách cổ điển, chậm rãi hơn phim hiện đại.")
        if meta is not None and meta < 65:
            caveats.append("Một số tình tiết kịch bản còn an toàn hoặc dễ đoán dưới góc nhìn phê bình khắt khe.")
        if not caveats:
            caveats.append("Nhịp phim cần sự tập trung để cảm nhận trọn vẹn các lớp ẩn ý và chi tiết cài cắm.")

        # --- 2. Góc nhìn Người xem thực tế (User perspective) ---
        ml_phrase = (
            f"Cộng đồng người xem MovieLens chấm trung bình {ml_avg:.2f}/5★ qua {ml_cnt} lượt đánh giá"
            if ml_avg and ml_cnt > 0
            else f"Khán giả trên TMDB chấm {va}/10"
        )
        if va >= 8.0 or (ml_avg and ml_avg >= 4.0):
            a_headline = "Xem cực cuốn, rất xứng đáng nằm trong danh sách phải xem ít nhất một lần!"
            a_feel = "cực kỳ lôi cuốn, dễ nhập tâm và đọng lại nhiều cảm xúc sau khi hết phim"
            a_verdict = "Rất đáng dành thời gian thưởng thức — hầu hết người xem xong đều đánh giá cao và muốn giới thiệu lại cho bạn bè."
        elif va >= 7.0:
            a_headline = "Trải nghiệm xem dễ chịu, giải trí tốt và có nhiều phân đoạn đáng nhớ"
            a_feel = "dễ xem, mạch truyện rõ ràng và mang lại trải nghiệm giải trí trọn vẹn"
            a_verdict = "Lựa chọn rất an toàn cho buổi tối thư giãn, xem xong thấy thoải mái và không hề phí thời gian."
        else:
            a_headline = "Phim xem giải trí nhẹ nhàng, hợp với fan đúng gu thể loại"
            a_feel = "thiên về giải trí đơn thuần, không cần suy nghĩ quá nhiều khi xem"
            a_verdict = "Phù hợp để bật xem thư giãn nếu bạn vốn thích thể loại này hoặc thích dàn diễn viên chính."

        personal_hint = (
            f" Hệ thống AI dự đoán bạn sẽ chấm khoảng {user_predicted_score:.1f}/5★ dựa trên gu xem phim của bạn."
            if user_predicted_score
            else ""
        )
        audience_analysis = (
            f"Đứng ở góc độ người xem bình thường, '{title}' mang lại cảm giác {a_feel}. "
            f"{ml_phrase}"
            f"{f', từng bùng nổ phòng vé với {rev_str}' if rev >= 150_000_000 else ''}. "
            f"Không khí chủ đạo của phim nghiêng về {', '.join(moods[:3])}, rất dễ cuốn theo câu chuyện của {cast}.{personal_hint}"
        )

        who_should_watch = f"Người yêu thích thể loại {', '.join(genres[:3])}, muốn tìm cảm giác {', '.join(moods[:2])}."
        if "Gia đình" in genres or "Hoạt hình" in genres:
            watch_vibe = "Tuyệt vời để xem cùng gia đình, bạn bè hoặc xả stress buổi tối cuối tuần."
        elif "Kinh dị" in genres or "Giật gân" in genres:
            watch_vibe = "Hợp xem buổi tối tắt đèn cùng hội bạn để tăng độ hồi hộp kịch tính."
        elif "Hack não" in genres or "Bí ẩn" in genres:
            watch_vibe = "Nên xem lúc tỉnh táo, tập trung để cùng suy luận và tận hưởng các cú lật bất ngờ."
        else:
            watch_vibe = "Phù hợp xem một mình buổi tối thư giãn hoặc hẹn hò xem phim cuối tuần."

        return {
            "critic_review": {
                "headline": c_headline,
                "analysis": critic_analysis,
                "strengths": strengths,
                "caveats": caveats,
                "verdict": c_verdict,
            },
            "audience_review": {
                "headline": a_headline,
                "analysis": audience_analysis,
                "who_should_watch": who_should_watch,
                "watch_vibe": watch_vibe,
                "verdict": a_verdict,
            },
        }
