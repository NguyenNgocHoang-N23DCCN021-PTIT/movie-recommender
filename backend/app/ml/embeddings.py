"""
Mô-đun Biểu diễn Ngữ nghĩa Tiếng Việt & Vector Search (Semantic Embeddings):
- Chế độ Transformer (USE_TRANSFORMERS=true): Dùng `intfloat/multilingual-e5-small` hoặc
  `bkai-foundation-models/vietnamese-bi-encoder` / `BAAI/bge-m3` (+ FAISS nếu có).
- Chế độ Nhanh (mặc định trên CPU): Kết hợp TF-IDF word + character n-gram tiếng Việt
  và TruncatedSVD (Latent Semantic Analysis) tạo không gian vector ngữ nghĩa dày (Dense Semantic Space)
  cho phép tìm kiếm ngữ nghĩa & độ tương đồng phim chính xác trong < 1ms.
"""

from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from app.config import ARTIFACTS_DIR, settings
from app.textutils import normalize_vi, strip_accents


class SemanticMovieIndex:
    def __init__(self):
        self.movie_ids: List[int] = []
        self.id_to_idx: Dict[int, int] = {}
        self.tfidf_word: TfidfVectorizer | None = None
        self.tfidf_char: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None
        self.lexical_matrix = None  # TF-IDF word+char thưa cho truy xuất RAG

        self.tfidf_matrix: np.ndarray | None = None  # Sparse/Dense TF-IDF cho Content-Based cổ điển
        self.lsa_vectors: np.ndarray | None = None  # LSA dense fallback cho query encoding nếu thiếu Transformer
        self.semantic_vectors: np.ndarray | None = None  # Dense normalized embeddings
        self.faiss_index = None
        self.transformer_model = None
        self.engine_name: str = "Vietnamese TF-IDF + LSA Dense Embeddings"

        if settings.USE_TRANSFORMERS:
            self._try_load_transformer()

    def _try_load_transformer(self):
        try:
            from sentence_transformers import SentenceTransformer
            self.transformer_model = SentenceTransformer(settings.EMBEDDING_MODEL)
            self.engine_name = f"Sentence-Transformer ({settings.EMBEDDING_MODEL})"
            print(f"[SemanticIndex] Đã nạp Transformer: {settings.EMBEDDING_MODEL}")
        except Exception as e:
            print(f"[SemanticIndex] Dùng Vietnamese TF-IDF + LSA (không nạp Transformer: {e})")
            self.transformer_model = None

    @staticmethod
    def _build_movie_document(m: dict) -> str:
        """Tạo văn bản giàu ngữ nghĩa tiếng Việt cho mỗi bộ phim."""
        genres_str = " ".join(m.get("genres", []))
        moods_str = " ".join(m.get("moods", []))
        cast_str = " ".join(m.get("cast", []))
        # Lặp lại thể loại & tâm trạng để tăng trọng số ngữ nghĩa cốt lõi
        doc = (
            f"{m['title_vi']} {m['title_en']} "
            f"{genres_str} {genres_str} "
            f"{moods_str} {moods_str} "
            f"đạo diễn {m.get('director', '')} "
            f"diễn viên {cast_str} "
            f"quốc gia {m.get('country', '')} "
            f"{m.get('overview_vi', '')}"
        )
        # Bổ sung phiên bản không dấu để hỗ trợ người dùng gõ thiếu dấu tiếng Việt
        norm = normalize_vi(doc)
        return f"{norm} {strip_accents(norm)}"

    def fit(self, movies: List[dict]):
        self.movie_ids = [m["id"] for m in movies]
        self.id_to_idx = {mid: i for i, mid in enumerate(self.movie_ids)}
        docs = [self._build_movie_document(m) for m in movies]

        # 1. TF-IDF cổ điển (dùng cả cho benchmark so sánh TF-IDF vs Semantic)
        self.tfidf_word = TfidfVectorizer(ngram_range=(1, 2), max_features=6000, sublinear_tf=True)
        X_word = self.tfidf_word.fit_transform(docs)

        self.tfidf_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=6000, sublinear_tf=True)
        X_char = self.tfidf_char.fit_transform(docs)

        from scipy.sparse import hstack
        X_combined = hstack([X_word * 1.2, X_char * 0.6]).tocsr()
        self.tfidf_matrix = normalize(X_word, norm="l2").toarray()
        # Ma trận thưa word+char KHÔNG nén: dùng cho RAG. LSA 48 chiều bóp mất chi tiết cốt truyện khi kho phim lớn
        # (đo trên ~970 phim: recall@5 của LSA 0,13 so với 0,73 của TF-IDF).
        self.lexical_matrix = normalize(X_combined, norm="l2").tocsr()

        # 2. Luôn tính sẵn LSA dense fallback để đảm bảo encode_query không bao giờ lỗi chiều
        n_comp = min(48, len(movies) - 1, X_combined.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
        dense_lsa = self.svd.fit_transform(X_combined)
        self.lsa_vectors = normalize(dense_lsa, norm="l2").astype(np.float32)

        # 3. Ưu tiên nạp Precomputed Embeddings + FAISS Index đã train từ Colab trong backend/artifacts/
        emb_path = ARTIFACTS_DIR / "movie_embeddings.npy"
        faiss_path = ARTIFACTS_DIR / "movie_faiss.index"
        if emb_path.exists():
            try:
                loaded_emb = np.load(emb_path).astype(np.float32)
                if loaded_emb.shape[0] == len(movies):
                    self.semantic_vectors = normalize(loaded_emb, norm="l2").astype(np.float32)
                    self.engine_name = f"Precomputed Embeddings (Loaded: {emb_path.name}, dim={loaded_emb.shape[1]})"
                    if faiss_path.exists():
                        try:
                            import faiss
                            self.faiss_index = faiss.read_index(str(faiss_path))
                            self.engine_name += " + FAISS"
                        except Exception:
                            self.faiss_index = None
                    print(f"[SemanticIndex] Đã nạp embeddings từ {emb_path} {loaded_emb.shape}")
                    return
            except Exception as e:
                print(f"[SemanticIndex] Không nạp được {emb_path.name} ({e}) -> tính tự động.")

        # 4. Nếu không có artifact sẵn -> dùng Transformer (nếu bật) hoặc LSA
        if self.transformer_model is not None:
            raw_docs = [
                f"passage: {m['title_vi']}. Thể loại: {', '.join(m['genres'])}. "
                f"Tâm trạng: {', '.join(m.get('moods', []))}. {m['overview_vi']}"
                for m in movies
            ]
            emb = self.transformer_model.encode(raw_docs, normalize_embeddings=True, show_progress_bar=False)
            self.semantic_vectors = np.asarray(emb, dtype=np.float32)
        else:
            self.semantic_vectors = self.lsa_vectors

    def _encode_query_lexical(self, query_text: str):
        from scipy.sparse import hstack

        norm = normalize_vi(query_text)
        q_doc = f"{norm} {strip_accents(norm)}"
        return normalize(
            hstack([self.tfidf_word.transform([q_doc]) * 1.2, self.tfidf_char.transform([q_doc]) * 0.6]), norm="l2"
        ).tocsr()

    def search_by_text(self, query_text: str, top_k: int = 20) -> List[Tuple[int, float]]:
        if self.semantic_vectors is None:
            return []

        # Nếu có Transformer cùng số chiều với semantic_vectors -> dùng FAISS/cosine trên Transformer
        if self.transformer_model is not None:
            q_vec = np.asarray(
                self.transformer_model.encode([f"query: {query_text}"], normalize_embeddings=True)[0],
                dtype=np.float32,
            )
            if q_vec.shape[0] == self.semantic_vectors.shape[1]:
                if self.faiss_index is not None:
                    scores, idxs = self.faiss_index.search(q_vec[None, :], min(top_k, len(self.movie_ids)))
                    return [(self.movie_ids[int(i)], float(s)) for i, s in zip(idxs[0], scores[0]) if i >= 0]
                scores = self.semantic_vectors @ q_vec
                top_idx = np.argsort(-scores)[:top_k]
                return [(self.movie_ids[i], float(scores[i])) for i in top_idx]

        # Không có Transformer: so khớp TF-IDF word+char trực tiếp (không qua LSA)
        scores = np.asarray((self.lexical_matrix @ self._encode_query_lexical(query_text).T).todense()).ravel()
        top_idx = np.argsort(-scores)[:top_k]
        return [(self.movie_ids[i], float(scores[i])) for i in top_idx]

    def get_similar_movies(self, movie_id: int, top_k: int = 6) -> List[Tuple[int, float]]:
        if self.semantic_vectors is None or movie_id not in self.id_to_idx:
            return []
        idx = self.id_to_idx[movie_id]
        vec = self.semantic_vectors[idx]
        scores = self.semantic_vectors @ vec
        scores[idx] = -1.0
        top_idx = np.argsort(-scores)[:top_k]
        return [(self.movie_ids[i], float(scores[i])) for i in top_idx]

    def content_scores_from_profile(
        self, rated_items: List[Tuple[int, float]], use_tfidf: bool = False
    ) -> Dict[int, float]:
        """Tính điểm Content-Based cho toàn bộ phim dựa trên lịch sử chấm điểm + cảm xúc của user."""
        mat = self.tfidf_matrix if use_tfidf else self.semantic_vectors
        if mat is None or not rated_items:
            return {}

        profile = np.zeros(mat.shape[1], dtype=np.float32)
        total_w = 0.0
        for mid, rating in rated_items:
            if mid not in self.id_to_idx:
                continue
            # Trọng số có dấu: rating > 3 kéo gần, rating < 3 đẩy xa
            w = rating - 3.0
            if abs(w) < 0.05:
                w = 0.1
            profile += w * mat[self.id_to_idx[mid]]
            total_w += abs(w)

        if total_w == 0 or np.linalg.norm(profile) == 0:
            return {}

        profile = profile / (np.linalg.norm(profile) + 1e-8)
        sims = mat @ profile
        # Chuyển cosine [-1, 1] về thang điểm dự đoán [1.0, 5.0]
        return {self.movie_ids[i]: float(np.clip(3.2 + sims[i] * 1.9, 1.0, 5.0)) for i in range(len(self.movie_ids))}
