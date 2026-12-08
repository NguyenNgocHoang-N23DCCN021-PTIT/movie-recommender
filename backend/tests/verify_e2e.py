"""Kiểm thử toàn diện Backend API, ML Hybrid Engine, Vietnamese NLP, RAG Chatbot & Benchmark."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient
from app.main import app


def main():
    with TestClient(app) as client:
        h = client.get("/api/health").json()
        print("1. HEALTH:", h)
        assert h["status"] == "healthy"
        assert h["movies_loaded"] >= 60

        rec1 = client.get("/api/recommend/personalized/1?top_k=3").json()
        print("2. USER 1 (Fan Chữa Lành):", [(x["movie"]["title_vi"], x["match_percent"]) for x in rec1["items"]])

        rec2 = client.get("/api/recommend/personalized/2?top_k=3").json()
        print("3. USER 2 (Fan Sci-Fi):", [(x["movie"]["title_vi"], x["match_percent"]) for x in rec2["items"]])

        rec4 = client.get("/api/recommend/personalized/4?top_k=3").json()
        print("4. USER 4 (Cold-Start):", rec4["profile_stage"], "interactions=", rec4["interaction_count"])

        mood = client.post(
            "/api/recommend/mood-search",
            json={
                "query": "Tối nay mưa buồn muốn xem phim chữa lành, nhẹ nhàng, không kinh dị",
                "user_id": 1,
                "top_k": 3,
            },
        ).json()
        print("5. MOOD NLP:", mood["nlp_analysis"])
        print("   Filtered by negation:", mood["filtered_out_by_negation"])
        print("   Top 3:", [(x["movie"]["title_vi"], x["match_percent"]) for x in mood["items"]])
        assert "Kinh dị" in mood["nlp_analysis"]["excluded_genres"]
        assert mood["filtered_out_by_negation"] > 0

        sent = client.post(
            "/api/analytics/test-sentiment",
            json={"text": "Phim quá xuất sắc, kịch bản hack não cực kỳ cuốn hút!"},
        ).json()
        print("6. VIETNAMESE SENTIMENT:", sent)
        assert sent["label"] == "POS"

        sent_neg = client.post(
            "/api/analytics/test-sentiment",
            json={"text": "Phim không hay, nhịp phim lê thê và quá chán."},
        ).json()
        print("   NEGATIVE SENTIMENT:", sent_neg)
        assert sent_neg["label"] == "NEG"

        chat = client.post(
            "/api/chat",
            json={"user_id": 1, "message": "Gợi ý phim Việt Nam cảm động về gia đình, tránh kinh dị"},
        ).json()
        print("7. RAG CHATBOT MODE:", chat["mode"])
        print("   Recommended:", [m["title_vi"] for m in chat["recommended_movies"]])
        assert len(chat["recommended_movies"]) >= 3

        bm = client.get("/api/analytics/benchmark").json()
        print("8. BENCHMARK SUMMARY:", bm["dataset_summary"])
        for m in bm["models"]:
            print(
                f"   {m['model']:32s} | RMSE={m['rmse']:.4f} | MAE={m['mae']:.4f} "
                f"| P@10={m['precision_at_k']:.4f} | R@10={m['recall_at_k']:.4f} "
                f"| NDCG@10={m['ndcg_at_k']:.4f} | Cov={m['coverage']}%"
            )

    print("\nALL END-TO-END CHECKS PASSED!")


if __name__ == "__main__":
    main()
