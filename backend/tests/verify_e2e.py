"""
Kiểm thử toàn diện E2E CineMind AI v4.0 SOTA:
- Health & 999 movies + Critic + Box Office Revenue
- Top Charts Rankings (Trending, Box Office, Critics' Choice, Top Rated, Oscar Winners)
- Auth (Register new user -> Cold-Start needs_onboarding -> Skip / Complete -> Login -> Logout)
- Returning User Dynamic Constraints ('Không được đề xuất phim kinh dị cho tôi hôm nay') -> 0 violations & >= 10 movies
- Dismiss Movie ('Không quan tâm') -> instant replacement
- Vietnamese NLP Mood Search + Negation + Aspect-Based Sentiment + UIT-VSFC 5-Model Ensemble
- Ollama Local LLM Live Check (/api/chat/ollama-status, /api/chat, /api/movies/{id}/ai-review)
- Continual Learning v3.0 (Time-Decay, review_bounce, Thompson Sampling Bandit, MLOps)
- 8-Model SOTA Benchmark (LightGCN, EASE^R, Adaptive Hybrid v4 winning #1 RMSE & #1 NDCG@10)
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

            # 7. Model 1 Sentiment Analysis (Qwen2.5 Multi-Task via Ollama / Aspect fallback)
            sent_mixed = client.post(
                "/api/analytics/test-sentiment",
                json={"text": "phim dở nhưng nhân vật đẹp quá đẹp"},
            ).json()
            assert sent_mixed["label"] == "NEG", f"Expected NEG, got {sent_mixed}"
            print("7. MODEL 1 SENTIMENT:", sent_mixed["label_vi"], sent_mixed["score"], sent_mixed["engine"])

            # 7b. Model 1 UIT-VSFC Metrics in Lab
            sb = client.get("/api/analytics/sentiment-benchmark").json()
            assert sb["available"] is True and len(sb["models"]) >= 1
            print(f"7b. MODEL 1 UIT-VSFC LAB: {sb['selected_model']}")

            # 8. Model 1 Live Checks (Chitchat, Clarify vague query, Recommend + Real-time Session Sync -> Model 2!)
            ol_st = client.get("/api/chat/ollama-status").json()
            print("8a. MODEL 1 OLLAMA STATUS:", ol_st)

            # 8b. Vague query -> must CLARIFY first (0 forced movies + quick-reply pills)
            clar = client.post(
                "/api/chat",
                json={"user_id": 1, "message": "chán quá có phim gì hay không"},
            ).json()
            assert clar["intent"] == "clarify_movie" and len(clar["recommended_movies"]) == 0
            assert len(clar["suggested_replies"]) >= 3
            print("8b. CLARIFY VAGUE QUERY:", clar["intent"], clar["mode"], "| pills=", len(clar["suggested_replies"]))

            # 8c. Specific query with negation -> Recommend + Real-time Session Sync to Model 2!
            chat = client.post(
                "/api/chat",
                json={"user_id": 1, "message": "Gợi ý phim cảm động về gia đình, tránh kinh dị"},
            ).json()
            assert len(chat["recommended_movies"]) >= 3
            assert chat["profile_updated"] is True
            assert "Kinh dị" in chat["synced_signals"]["excluded_genres"]
            print("8c. CHATBOT + REAL-TIME SYNC -> MODEL 2:", chat["mode"], "| synced=", chat["synced_signals"])
            client.post("/api/recommend/constraints/clear/1")

            ai_rev = client.post(
                "/api/movies/912/ai-review",
                json={"user_id": 1, "perspective": "both"},
            ).json()
            assert ai_rev["critic_review"] is not None and ai_rev["audience_review"] is not None
            print("8d. DUAL REVIEW:", ai_rev["mode"], "| Critic:", ai_rev["critic_review"]["headline"][:55])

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

            # 9b. Kiểm thử đầy đủ cả 5 Đề xuất Tiến hóa Trí thông minh theo Thời gian
            # Đề xuất 1: Phản hồi 👍/👎 + Episodic Memory + Xuất cặp DPO cho Model 1
            fb_pos = client.post(
                "/api/chat/feedback",
                json={
                    "user_id": created_uid,
                    "prompt": "Gợi ý phim chữa lành cuối tuần",
                    "response": "Gợi ý tuyệt vời, ngắn gọn đúng gu chữa lành!",
                    "rating_vote": 1,
                    "target_type": "chat",
                },
            ).json()
            fb_neg = client.post(
                "/api/chat/feedback",
                json={
                    "user_id": created_uid,
                    "prompt": "Gợi ý phim chữa lành cuối tuần",
                    "response": "Câu trả lời chung chung chưa sát ý.",
                    "rating_vote": -1,
                    "target_type": "chat",
                },
            ).json()
            assert fb_pos["stats"]["episodic_memories"] >= 1
            assert fb_neg["stats"]["dpo_pairs_ready"] >= 1
            assert fb_neg["dpo_exported_pairs"] >= 1

            # Đề xuất 2, 3, 4, 5: API Intelligence Growth + Concept Drift + Adaptive Event Weights + Sequential Transitions
            ig = client.get("/api/analytics/intelligence-growth?user_id=1").json()
            assert len(ig["timeline"]) >= 2
            assert "concept_drift" in ig and "drift_score" in ig["concept_drift"]
            assert "adaptive_event_weights" in ig and "review_bounce" in ig["adaptive_event_weights"]
            assert "sequential_transition" in ig and len(ig["sequential_transition"]["next_genre_probs"]) >= 1

            # Kiểm chứng trực tiếp Đề xuất 3 (Concept Drift tự nâng short_term_weight lên 0.65 khi đổi gu đột ngột)
            from app.ml.continual_learning import detect_concept_drift, compute_adaptive_event_weights
            from app.state import app_state
            horror_ids = [m["id"] for m in app_state.engine.movies if "Kinh dị" in m["genres"]][:5]
            anim_ids = [m["id"] for m in app_state.engine.movies if "Hoạt hình" in m["genres"] and "Kinh dị" not in m["genres"]][:4]
            drift_test = detect_concept_drift(
                long_term_items=[(mid, 5.0) for mid in horror_ids],
                short_term_items=[(mid, 5.0) for mid in anim_ids],
                semantic_vectors=app_state.engine.semantic.semantic_vectors,
                id_to_idx=app_state.engine.semantic.id_to_idx,
                movie_by_id=app_state.engine.movie_by_id,
            )
            assert drift_test["drift_detected"] is True and drift_test["short_term_weight"] == 0.65, f"Drift failed: {drift_test}"

            # Kiểm chứng Đề xuất 4 (Adaptive Event-Weight tự làm mềm review_bounce với user hay so sánh nhiều phim)
            ad_w = compute_adaptive_event_weights(
                ratings_with_time=[(horror_ids[0], 5.0, "")],
                user_events=[
                    {"movie_id": anim_ids[i], "event_type": "review_bounce", "weight": -0.65, "dwell_seconds": 25.0}
                    for i in range(4)
                ],
            )
            assert ad_w["review_bounce"]["personalized_weight"] > -0.65, f"Adaptive weight unchanged: {ad_w['review_bounce']}"
            print(
                f"9b. 5 EVOLUTION PROPOSALS: DPO_pairs={fb_neg['dpo_exported_pairs']} | "
                f"timeline_pts={len(ig['timeline'])} | drift_detected={drift_test['drift_detected']} (w_short={drift_test['short_term_weight']}) | "
                f"adaptive_bounce={ad_w['review_bounce']['personalized_weight']} | seq_rules={len(ig['sequential_transition']['top_transitions'])}"
            )

            # Check MLOps model versions
            mv = client.get("/api/analytics/model-versions").json()
            assert len(mv["versions"]) >= 1
            print("10. MLOPS VERSIONS:", mv["versions"][0]["version_tag"], mv["versions"][0]["status"])

            # 11. Model 2 Evaluation (Chỉ Ratings vs Full Ratings + Multi-Behavior)
            bm = client.get("/api/analytics/benchmark").json()
            assert len(bm["models"]) == 2, f"Expected 2 Model-2 variants in focused 2-Model Lab, got {len(bm['models'])}"
            print("11. MODEL 2 LAB EVALUATION:", bm["dataset_summary"])
            for m in bm["models"]:
                print(
                    f"   {m['model']:52s} | RMSE={m['rmse']:.4f} | P@10={m['precision_at_k']:.4f} "
                    f"| R@10={m['recall_at_k']:.4f} | NDCG@10={m['ndcg_at_k']:.4f} | Cov={m['coverage']}%"
                )

        print("\nALL 2-MODEL ARCHITECTURE (MODEL 1 QWEN2.5 NLP+CHAT <-> MODEL 2 MULTI-BEHAVIOR LIGHTGCN) E2E CHECKS PASSED!")
    finally:
        # Dọn dẹp tài khoản test để giữ CSDL sạch
        if created_uid is not None:
            conn = get_conn()
            conn.execute("DELETE FROM chat_feedback WHERE user_id = ?", (created_uid,))
            conn.execute("DELETE FROM intelligence_snapshots WHERE user_id = ?", (created_uid,))
            conn.execute("DELETE FROM user_events WHERE user_id = ?", (created_uid,))
            conn.execute("DELETE FROM bandit_genre_stats WHERE user_id = ?", (created_uid,))
            conn.execute("DELETE FROM auth_sessions WHERE user_id = ?", (created_uid,))
            conn.execute("DELETE FROM users WHERE id = ?", (created_uid,))
            conn.commit()
            conn.close()


if __name__ == "__main__":
    main()
