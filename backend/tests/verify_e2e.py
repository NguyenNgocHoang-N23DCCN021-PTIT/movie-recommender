"""
Kiểm thử toàn diện E2E CineMind AI v2.0:
- Health & 999 movies + Critic + Box Office Revenue
- Top Charts Rankings (Trending, Box Office, Critics' Choice, Top Rated, Oscar Winners)
- Auth (Register new user -> Cold-Start needs_onboarding -> Skip / Complete -> Login -> Logout)
- Returning User Dynamic Constraints ('Không được đề xuất phim kinh dị cho tôi hôm nay') -> 0 violations & >= 10 movies
- Dismiss Movie ('Không quan tâm') -> instant replacement
- Vietnamese NLP Mood Search + Negation + Aspect-Based Sentiment
- RAG Chatbot + 6-Model Benchmark
"""

import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient
from app.database import get_conn
from app.main import app


def main():
    test_username = f"e2e_user_{uuid.uuid4().hex[:6]}"
    created_uid = None

    try:
        with TestClient(app) as client:
            # 1. Health
            h = client.get("/api/health").json()
            print("1. HEALTH:", h)
            assert h["status"] == "healthy"
            assert h["movies_loaded"] >= 60

            # 2. Top Charts Rankings (Trending, Box Office, Critics, Top Rated, Oscar)
            rk = client.get("/api/movies/rankings?top_n=12").json()
            charts = rk["charts"]
            for key in ["trending", "box_office", "critics_choice", "top_rated", "oscar_winners"]:
                items = charts[key]["items"]
                assert len(items) >= 10, f"Chart {key} has fewer than 10 items!"
                print(f"2. CHART [{key}]: {len(items)} items | #1 = {items[0]['title_vi']} ({items[0]['rank_badge']})")

            # 3. Auth: Register brand-new user (Cold-Start)
            reg_res = client.post(
                "/api/auth/register",
                json={"username": test_username, "password": "password123", "display_name": "Test ColdStart"},
            )
            assert reg_res.status_code == 200, reg_res.text
            reg_data = reg_res.json()
            created_uid = reg_data["user"]["id"]
            token = reg_data["token"]
            assert reg_data["needs_onboarding"] is True
            print(f"3. AUTH REGISTER: uid={created_uid}, needs_onboarding={reg_data['needs_onboarding']}")

            # Verify /api/auth/me restores session
            me = client.get("/api/auth/me", headers={"X-Auth-Token": token}).json()
            assert me["authenticated"] is True and me["user"]["id"] == created_uid

            # Test Skip Onboarding -> still returns >= 12 great movies
            skip_res = client.post(
                "/api/recommend/onboarding",
                json={"user_id": created_uid, "skipped": True},
            ).json()
            assert skip_res["user"]["onboarding_status"] == "skipped"
            rec_new = client.get(f"/api/recommend/personalized/{created_uid}?top_k=12").json()
            assert len(rec_new["items"]) >= 12
            assert rec_new["needs_onboarding"] is False
            print(f"   COLD-START SKIPPED -> Returned {len(rec_new['items'])} recommendations (>= 10 OK)")

            # Test Login with password
            login_res = client.post(
                "/api/auth/login", json={"username": test_username, "password": "password123"}
            )
            assert login_res.status_code == 200
            client.post("/api/auth/logout", headers={"X-Auth-Token": token})

            # 4. Returning User (User 1) Dynamic Constraint: "Không đề xuất phim kinh dị cho tôi hôm nay"
            c_res = client.post(
                "/api/recommend/constraints/natural",
                json={
                    "user_id": 1,
                    "rule_text": "Không được đề xuất phim kinh dị cho tôi hôm nay, muốn phim chữa lành",
                },
            ).json()
            assert "Kinh dị" in c_res["parsed"]["excluded_genres"]
            rec1 = client.get("/api/recommend/personalized/1?top_k=12").json()
            assert len(rec1["items"]) >= 12
            horror_leaks = [x["movie"]["title_vi"] for x in rec1["items"] if "Kinh dị" in x["movie"]["genres"]]
            assert len(horror_leaks) == 0, f"Horror movies leaked: {horror_leaks}"
            print(
                f"4. RETURNING USER CONSTRAINT: returned={len(rec1['items'])} movies | "
                f"horror_leaks=0 | filtered_out={rec1['active_constraints']['filtered_out_movies']}"
            )

            # 5. Dismiss a movie -> verify it disappears and count remains >= 12
            first_mid = rec1["items"][0]["movie"]["id"]
            client.post("/api/recommend/dismiss", json={"user_id": 1, "movie_id": first_mid})
            rec1_after = client.get("/api/recommend/personalized/1?top_k=12").json()
            assert len(rec1_after["items"]) >= 12
            assert all(x["movie"]["id"] != first_mid for x in rec1_after["items"])
            print(f"5. DISMISS MOVIE #{first_mid}: replaced cleanly, still {len(rec1_after['items'])} recommendations")

            # Clean constraints back for Demo User 1
            client.post("/api/recommend/constraints/clear/1")

            # 6. Vietnamese Mood Search (>= 10 items + Negation)
            mood = client.post(
                "/api/recommend/mood-search",
                json={
                    "query": "Tối nay mưa buồn muốn xem phim chữa lành, nhẹ nhàng, không kinh dị",
                    "user_id": 1,
                    "top_k": 12,
                },
            ).json()
            assert len(mood["items"]) >= 10
            assert "Kinh dị" in mood["nlp_analysis"]["excluded_genres"]
            print(f"6. MOOD SEARCH: {len(mood['items'])} items | filtered={mood['filtered_out_by_negation']}")

            # 7. Aspect-Based Vietnamese Sentiment
            sent_mixed = client.post(
                "/api/analytics/test-sentiment",
                json={"text": "phim dở nhưng nhân vật đẹp quá đẹp"},
            ).json()
            assert sent_mixed["label"] == "NEG"
            print("7. ASPECT SENTIMENT:", sent_mixed["label_vi"], sent_mixed["score"], sent_mixed["implied_rating"])

            # 8. RAG Chatbot
            chat = client.post(
                "/api/chat",
                json={"user_id": 1, "message": "Gợi ý phim cảm động về gia đình, tránh kinh dị"},
            ).json()
            assert len(chat["recommended_movies"]) >= 3
            print("8. RAG CHATBOT:", chat["mode"], [m["title_vi"] for m in chat["recommended_movies"][:3]])

            # 9. Continual Learning v3.0 Checks (Time-Decay, review_bounce, Bandit Exploration, Context, MLOps)
            from app.ml.continual_learning import compute_time_decay_weight
            import datetime
            w_now = compute_time_decay_weight(datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"))
            w_30d = compute_time_decay_weight((datetime.datetime.utcnow() - datetime.timedelta(days=30)).strftime("%Y-%m-%d %H:%M:%S"))
            assert w_now > 0.98 and 0.45 <= w_30d <= 0.55, f"Time-decay unexpected: {w_now}, {w_30d}"

            # Check Bandit Exploration slots & Time Context on personalized recommendations
            rec_cl = client.get(f"/api/recommend/personalized/{created_uid}?top_k=12").json()
            explore_items = [x for x in rec_cl["items"] if x.get("is_exploration")]
            assert len(explore_items) == 2, f"Expected 2 Bandit exploration slots, got {len(explore_items)}"
            assert rec_cl["learning_telemetry"]["time_context"]["slot"] in {"weekday_day", "weekday_evening", "late_night", "weekend"}

            # Simulate: User opens top recommended movie -> opens AI Review -> clicks X to close (review_bounce!)
            target_mid = rec_cl["items"][0]["movie"]["id"]
            client.post("/api/interactions/event", json={"user_id": created_uid, "movie_id": target_mid, "event_type": "view_detail", "dwell_seconds": 12.0})
            client.post("/api/interactions/event", json={"user_id": created_uid, "movie_id": target_mid, "event_type": "ai_review_viewed", "dwell_seconds": 18.0})
            rb = client.post("/api/interactions/event", json={"user_id": created_uid, "movie_id": target_mid, "event_type": "review_bounce", "dwell_seconds": 22.0}).json()
            assert rb["weight"] == -0.65

            lp = client.get(f"/api/interactions/learning-profile/{created_uid}").json()
            assert lp["review_bounce_count"] == 1
            assert len(lp["bandit_arms"]) > 0

            # After review_bounce, top #1 movie should be demoted out of #1 spot!
            rec_after_bounce = client.get(f"/api/recommend/personalized/{created_uid}?top_k=12").json()
            assert len(rec_after_bounce["items"]) >= 12
            assert rec_after_bounce["items"][0]["movie"]["id"] != target_mid, "Bounced movie was not demoted from #1!"
            print(
                f"9. CONTINUAL LEARNING: time_decay(30d)={w_30d:.2f} | exploration_slots={len(explore_items)} "
                f"| review_bounce demoted movie #{target_mid} cleanly!"
            )

            # Check MLOps model versions
            mv = client.get("/api/analytics/model-versions").json()
            assert len(mv["versions"]) >= 1
            print("10. MLOPS VERSIONS:", mv["versions"][0]["version_tag"], mv["versions"][0]["status"])

            # 11. Benchmark 6 models
            bm = client.get("/api/analytics/benchmark").json()
            print("11. BENCHMARK:", bm["dataset_summary"])
            for m in bm["models"]:
                print(
                    f"   {m['model']:32s} | RMSE={m['rmse']:.4f} | P@10={m['precision_at_k']:.4f} "
                    f"| R@10={m['recall_at_k']:.4f} | NDCG@10={m['ndcg_at_k']:.4f} | Cov={m['coverage']}%"
                )

        print("\nALL V3.0 CONTINUAL LEARNING & E2E CHECKS PASSED!")
    finally:
        # Dọn dẹp tài khoản test để giữ CSDL sạch
        if created_uid is not None:
            conn = get_conn()
            conn.execute("DELETE FROM user_events WHERE user_id = ?", (created_uid,))
            conn.execute("DELETE FROM bandit_genre_stats WHERE user_id = ?", (created_uid,))
            conn.execute("DELETE FROM auth_sessions WHERE user_id = ?", (created_uid,))
            conn.execute("DELETE FROM users WHERE id = ?", (created_uid,))
            conn.commit()
            conn.close()


if __name__ == "__main__":
    main()
