import React, { useEffect, useRef, useState } from 'react';
import {
  X,
  Star,
  Sparkles,
  Send,
  ThumbsUp,
  ThumbsDown,
  Minus,
  Clock,
  Globe,
  User,
  BrainCircuit,
  Award,
  Users,
  Bot,
} from 'lucide-react';
import { api } from '../api/client';
import PosterImage from './PosterImage';

export default function MovieDetailModal({
  movieId,
  recContext,
  userId,
  onClose,
  onSelectMovie,
  onInteractionSaved,
  onImplicitFeedback,
}) {
  const [detail, setDetail] = useState(null);
  const [loading, setLoading] = useState(true);
  const [selectedStar, setSelectedStar] = useState(0);
  const [reviewText, setReviewText] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [lastSentiment, setLastSentiment] = useState(null);

  // AI Dual-Perspective Review state
  const [aiPerspective, setAiPerspective] = useState('both'); // 'both' | 'critic' | 'audience'
  const [aiReview, setAiReview] = useState(null);
  const [aiReviewLoading, setAiReviewLoading] = useState(false);
  const [aiReviewError, setAiReviewError] = useState('');
  const [aiReviewVote, setAiReviewVote] = useState(0);
  const [aiReviewFeedbackMsg, setAiReviewFeedbackMsg] = useState('');

  // Implicit Feedback Refs (Theo dõi thời gian xem & phát hiện review_bounce khi bấm X thoát ra)
  const openedAtRef = useRef(Date.now());
  const didViewReviewRef = useRef(false);
  const didPositiveActionRef = useRef(false);

  useEffect(() => {
    if (!movieId) return;
    openedAtRef.current = Date.now();
    didViewReviewRef.current = false;
    didPositiveActionRef.current = false;

    setLoading(true);
    setLastSentiment(null);
    setAiReview(null);
    setAiReviewError('');
    setAiReviewVote(0);
    setAiReviewFeedbackMsg('');

    // Ghi nhận hành vi ngầm mở xem chi tiết phim
    api.trackEvent(userId, movieId, 'view_detail', 0).catch(() => {});

    api
      .getMovieDetail(movieId, userId)
      .then((data) => {
        setDetail(data);
        setSelectedStar(data.user_rating || 0);
        if (data.user_rating && data.user_rating >= 3.5) {
          didPositiveActionRef.current = true;
        }
      })
      .finally(() => setLoading(false));
  }, [movieId, userId]);

  if (!movieId) return null;

  const emitCloseImplicitSignal = async () => {
    const dwellSeconds = (Date.now() - openedAtRef.current) / 1000;
    const movieTitle = detail?.movie?.title_vi || 'phim này';

    // Trường hợp đặc biệt của Đề xuất 2: Đã mở xem review phim rồi bấm X thoát ra xem phim khác mà KHÔNG đánh giá/chọn
    if (didViewReviewRef.current && !didPositiveActionRef.current) {
      await api.trackEvent(userId, movieId, 'review_bounce', dwellSeconds).catch(() => {});
      if (onImplicitFeedback) onImplicitFeedback('review_bounce', movieTitle);
      return;
    }

    // Đóng nhanh dưới 5 giây mà không tương tác -> quick_bounce
    if (!didPositiveActionRef.current && dwellSeconds < 5) {
      await api.trackEvent(userId, movieId, 'quick_bounce', dwellSeconds).catch(() => {});
      if (onImplicitFeedback) onImplicitFeedback('quick_bounce', movieTitle);
    }
  };

  const handleCloseModal = async () => {
    await emitCloseImplicitSignal();
    onClose();
  };

  const handleSwitchMovie = async (nextMovieId, nextCtx) => {
    await emitCloseImplicitSignal();
    onSelectMovie(nextMovieId, nextCtx);
  };

  const handleGenerateAIReview = async (targetPerspective = aiPerspective) => {
    setAiPerspective(targetPerspective);
    setAiReviewLoading(true);
    setAiReviewError('');
    didViewReviewRef.current = true;
    api.trackEvent(userId, movieId, 'ai_review_viewed', (Date.now() - openedAtRef.current) / 1000).catch(() => {});
    try {
      const savedOllamaModel = localStorage.getItem('cinemind_ollama_model') || null;
      const res = await api.getMovieAIReview(movieId, userId, targetPerspective, savedOllamaModel);
      setAiReview(res);
      setAiReviewVote(0);
      setAiReviewFeedbackMsg('');
    } catch (err) {
      setAiReviewError(err.message || 'Không tạo được bài AI review lúc này.');
    } finally {
      setAiReviewLoading(false);
    }
  };

  const handleQuickRate = async (star) => {
    const prev = selectedStar;
    setSelectedStar(star);
    didPositiveActionRef.current = true;
    try {
      await api.rateMovie(userId, movieId, star);
      onInteractionSaved();
    } catch {
      setSelectedStar(prev); // lưu thất bại -> trả lại số sao cũ, lỗi hiện bằng thông báo đỏ
    }
  };

  const handleSubmitReview = async (e) => {
    e.preventDefault();
    if (!reviewText.trim()) return;
    didPositiveActionRef.current = true;
    setSubmitting(true);
    try {
      const res = await api.submitReview(userId, movieId, reviewText.trim(), selectedStar || null);
      setLastSentiment(res.sentiment_analysis);
      setReviewText('');
      const refreshed = await api.getMovieDetail(movieId, userId);
      setDetail(refreshed);
      setSelectedStar(refreshed.user_rating || selectedStar);
      onInteractionSaved();
    } catch {
      // lỗi đã hiện bằng thông báo đỏ, giữ nguyên nội dung review để người dùng gửi lại
    } finally {
      setSubmitting(false);
    }
  };

  const movie = detail?.movie;
  const breakdown = recContext?.score_breakdown;

  return (
    <div
      onClick={(e) => {
        if (e.target === e.currentTarget) handleCloseModal();
      }}
      className="fixed inset-0 z-50 flex items-center justify-center p-3 sm:p-6 bg-black/80 backdrop-blur-md"
    >
      <div className="relative w-full max-w-4xl max-h-[90vh] overflow-y-auto rounded-3xl bg-[#11131e] border border-white/15 shadow-2xl">
        <button
          onClick={handleCloseModal}
          className="sticky top-4 float-right mr-4 z-30 p-2 rounded-full bg-black/70 hover:bg-rose-600 text-white border border-white/15 transition"
          title="Đóng cửa sổ"
        >
          <X className="w-5 h-5" />
        </button>

        {loading || !movie ? (
          <div className="p-16 text-center text-slate-400">Đang tải thông tin phim & vector tương đồng...</div>
        ) : (
          <div className="p-6 sm:p-8 space-y-8 clear-both">
            {/* Header Grid */}
            <div className="grid grid-cols-1 md:grid-cols-12 gap-6">
              <div className="md:col-span-4">
                <div className="aspect-[2/3] rounded-2xl overflow-hidden border border-white/15 shadow-xl">
                  <PosterImage movie={movie} />
                </div>
              </div>

              <div className="md:col-span-8 space-y-4">
                <div>
                  <div className="flex flex-wrap gap-2 mb-2">
                    {movie.genres.map((g) => (
                      <span
                        key={g}
                        className="text-xs px-2.5 py-1 rounded-full bg-rose-500/15 border border-rose-500/30 text-rose-300 font-medium"
                      >
                        {g}
                      </span>
                    ))}
                  </div>
                  <h2 className="text-2xl sm:text-3xl font-extrabold text-white">{movie.title_vi}</h2>
                  <p className="text-xs text-slate-400 mt-1">{movie.title_en}</p>
                </div>

                <div className="flex flex-wrap gap-3 items-center text-xs sm:text-sm text-slate-300">
                  <span className="inline-flex items-center gap-1 text-amber-400 font-bold">
                    <Star className="w-4 h-4 fill-amber-400" /> {movie.vote_average}/10
                  </span>
                  {movie.metascore != null && (
                    <span
                      className={`px-2 py-0.5 rounded-md font-extrabold text-xs ${
                        movie.metascore >= 70
                          ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                          : movie.metascore >= 50
                          ? 'bg-amber-500/20 text-amber-300 border border-amber-500/40'
                          : 'bg-rose-500/20 text-rose-300 border border-rose-500/40'
                      }`}
                      title="Điểm giới phê bình chuyên gia (Metacritic)"
                    >
                      Metascore {movie.metascore}
                    </span>
                  )}
                  {movie.rotten_tomatoes != null && (
                    <span
                      className="px-2 py-0.5 rounded-md bg-rose-500/15 border border-rose-500/35 text-rose-300 font-bold text-xs"
                      title="Tỷ lệ đánh giá tích cực từ giới phê bình (Rotten Tomatoes)"
                    >
                      🍅 {movie.rotten_tomatoes}%
                    </span>
                  )}
                  {movie.revenue_formatted && (
                    <span
                      className="px-2 py-0.5 rounded-md bg-amber-500/20 border border-amber-500/40 text-amber-300 font-extrabold text-xs"
                      title="Doanh thu phòng vé toàn cầu (Box Office)"
                    >
                      💰 Doanh thu {movie.revenue_formatted}
                    </span>
                  )}
                  <span className="inline-flex items-center gap-1">
                    <Clock className="w-4 h-4 text-slate-400" /> {movie.runtime} phút
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <Globe className="w-4 h-4 text-slate-400" /> {movie.country} ({movie.year})
                  </span>
                </div>

                {movie.awards && (
                  <div className="text-xs px-3 py-2 rounded-xl bg-amber-500/10 border border-amber-500/25 text-amber-200">
                    🏆 <strong>Giải thưởng:</strong> {movie.awards}
                  </div>
                )}

                <p className="text-sm text-slate-200 leading-relaxed">{movie.overview_vi}</p>

                <div className="text-xs text-slate-400 space-y-1">
                  <div>
                    <strong className="text-slate-200">Đạo diễn:</strong> {movie.director}
                  </div>
                  <div>
                    <strong className="text-slate-200">Diễn viên:</strong> {movie.cast.join(', ')}
                  </div>
                  <div className="flex flex-wrap gap-1.5 pt-1">
                    {movie.moods.map((m) => (
                      <span key={m} className="px-2 py-0.5 rounded bg-white/5 text-violet-300">
                        #{m}
                      </span>
                    ))}
                  </div>
                </div>

                {/* XAI Breakdown if opened from AI Recs */}
                {breakdown && (
                  <div className="p-4 rounded-2xl bg-violet-500/10 border border-violet-500/25 space-y-2.5">
                    <div className="text-xs font-bold text-violet-300 flex items-center gap-1.5">
                      <BrainCircuit className="w-4 h-4" />
                      Phân rã điểm Hybrid AI (Explainable AI)
                    </div>
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-center">
                      {Object.entries(breakdown).map(([k, v]) => (
                        <div key={k} className="p-2 rounded-xl bg-black/30 border border-white/5">
                          <div className="text-[10px] text-slate-400 uppercase">{k.replace(/_/g, ' ')}</div>
                          <div className="text-sm font-extrabold text-white mt-0.5">{v}</div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>

            {/* AI Dual-Perspective Review Panel (Expert Critic + Everyday Audience/User) */}
            <div className="p-5 rounded-2xl bg-gradient-to-br from-violet-500/10 via-[#151828] to-rose-500/10 border border-violet-500/25 space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div>
                  <h3 className="font-extrabold text-white flex items-center gap-2 text-base">
                    <Bot className="w-5 h-5 text-violet-400" />
                    AI Review Phim (2 Góc nhìn: Chuyên gia & Người xem)
                  </h3>
                  <p className="text-xs text-slate-400 mt-0.5">
                    Chọn góc nhìn bạn muốn AI phân tích không spoil dựa trên Metascore, Rotten Tomatoes, Oscar, Doanh thu & đánh giá thật từ khán giả.
                  </p>
                </div>

                <button
                  type="button"
                  disabled={aiReviewLoading}
                  onClick={() => handleGenerateAIReview(aiPerspective)}
                  className="px-4 py-2.5 rounded-xl bg-gradient-to-r from-violet-600 to-rose-600 hover:from-violet-500 hover:to-rose-500 disabled:opacity-50 text-xs sm:text-sm font-bold text-white shadow-lg shadow-violet-600/25 inline-flex items-center justify-center gap-1.5 shrink-0 transition"
                >
                  <Sparkles className={`w-4 h-4 ${aiReviewLoading ? 'animate-spin' : ''}`} />
                  {aiReviewLoading ? 'AI đang phân tích...' : aiReview ? 'Tạo lại AI Review' : 'Nhờ AI Review phim này'}
                </button>
              </div>

              {/* Perspective Switcher Pills */}
              <div className="flex flex-wrap gap-2">
                {[
                  { id: 'both', label: '⚡ So sánh cả 2 góc nhìn' },
                  { id: 'critic', label: '🎓 Góc nhìn Chuyên gia phê bình' },
                  { id: 'audience', label: '🍿 Góc nhìn Người xem (User)' },
                ].map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    disabled={aiReviewLoading}
                    onClick={() => {
                      setAiPerspective(opt.id);
                      if (aiReview) handleGenerateAIReview(opt.id);
                    }}
                    className={`px-3.5 py-1.5 rounded-full text-xs font-bold border transition ${
                      aiPerspective === opt.id
                        ? 'bg-violet-600 border-violet-400 text-white shadow'
                        : 'bg-white/5 border-white/10 text-slate-300 hover:bg-white/10'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>

              {aiReviewError && (
                <div className="p-3 rounded-xl bg-rose-500/15 border border-rose-500/35 text-xs text-rose-200">
                  {aiReviewError}
                </div>
              )}

              {aiReview && (
                <div className="space-y-3">
                  <div
                    className={`grid grid-cols-1 ${
                      aiReview.critic_review && aiReview.audience_review ? 'md:grid-cols-2' : ''
                    } gap-4`}
                  >
                    {/* Critic Perspective Card */}
                    {aiReview.critic_review && (
                      <div className="p-4 rounded-2xl bg-[#0e111b]/90 border border-emerald-500/30 space-y-3">
                        <div className="flex items-start justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <div className="w-8 h-8 rounded-xl bg-emerald-500/15 border border-emerald-500/35 flex items-center justify-center shrink-0">
                              <Award className="w-4 h-4 text-emerald-400" />
                            </div>
                            <div>
                              <div className="text-xs font-extrabold text-emerald-300">
                                {aiReview.critic_review.persona}
                              </div>
                              <div className="text-[11px] text-slate-400">
                                {aiReview.critic_review.score_label}
                              </div>
                            </div>
                          </div>
                        </div>

                        <h4 className="font-bold text-sm text-white leading-snug">
                          “{aiReview.critic_review.headline}”
                        </h4>
                        <p className="text-xs text-slate-300 leading-relaxed">
                          {aiReview.critic_review.analysis}
                        </p>

                        {aiReview.critic_review.strengths?.length > 0 && (
                          <div className="space-y-1">
                            <div className="text-[11px] font-bold text-emerald-400 uppercase">Điểm sáng chuyên môn</div>
                            <ul className="space-y-1 text-xs text-slate-300">
                              {aiReview.critic_review.strengths.map((s, idx) => (
                                <li key={idx} className="flex items-start gap-1.5">
                                  <span className="text-emerald-400">✓</span>
                                  <span>{s}</span>
                                </li>
                              ))}
                            </ul>
                          </div>
                        )}

                        {aiReview.critic_review.caveats?.length > 0 && (
                          <div className="space-y-1">
                            <div className="text-[11px] font-bold text-amber-400 uppercase">Lưu ý khách quan</div>
                            <ul className="space-y-1 text-xs text-slate-400">
                              {aiReview.critic_review.caveats.map((c, idx) => (
                                <li key={idx} className="flex items-start gap-1.5">
                                  <span className="text-amber-400">•</span>
                                  <span>{c}</span>
                                </li>
                              ))}
                            </ul>
                          </div>
                        )}

                        <div className="pt-2.5 border-t border-white/10 text-xs text-emerald-200 font-medium">
                          <strong>Kết luận chuyên gia:</strong> {aiReview.critic_review.verdict}
                        </div>
                      </div>
                    )}

                    {/* Audience / Everyday User Perspective Card */}
                    {aiReview.audience_review && (
                      <div className="p-4 rounded-2xl bg-[#0e111b]/90 border border-amber-500/30 space-y-3">
                        <div className="flex items-start justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <div className="w-8 h-8 rounded-xl bg-amber-500/15 border border-amber-500/35 flex items-center justify-center shrink-0">
                              <Users className="w-4 h-4 text-amber-400" />
                            </div>
                            <div>
                              <div className="text-xs font-extrabold text-amber-300">
                                {aiReview.audience_review.persona}
                              </div>
                              <div className="text-[11px] text-slate-400">
                                {aiReview.audience_review.score_label}
                              </div>
                            </div>
                          </div>
                        </div>

                        <h4 className="font-bold text-sm text-white leading-snug">
                          “{aiReview.audience_review.headline}”
                        </h4>
                        <p className="text-xs text-slate-300 leading-relaxed">
                          {aiReview.audience_review.analysis}
                        </p>

                        <div className="space-y-2 text-xs">
                          <div className="p-2.5 rounded-xl bg-white/[0.04] border border-white/5">
                            <span className="text-amber-300 font-bold">🎯 Hợp với ai: </span>
                            <span className="text-slate-300">{aiReview.audience_review.who_should_watch}</span>
                          </div>
                          <div className="p-2.5 rounded-xl bg-white/[0.04] border border-white/5">
                            <span className="text-rose-300 font-bold">🍿 Không khí xem lý tưởng: </span>
                            <span className="text-slate-300">{aiReview.audience_review.watch_vibe}</span>
                          </div>
                        </div>

                        <div className="pt-2.5 border-t border-white/10 text-xs text-amber-200 font-medium">
                          <strong>Chốt từ góc nhìn người xem:</strong> {aiReview.audience_review.verdict}
                        </div>
                      </div>
                    )}
                  </div>

                  <div className="text-[11px] text-slate-500 flex flex-wrap items-center justify-between gap-2 pt-1">
                    <span>
                      Engine: {aiReview.mode} {aiReview.llm_note ? `(${aiReview.llm_note})` : ''}
                    </span>
                    <div className="flex items-center gap-2">
                      <span className="text-slate-400">Bài review có hữu ích?</span>
                      <button
                        type="button"
                        onClick={async () => {
                          didPositiveActionRef.current = true;
                          setAiReviewVote(1);
                          const res = await api.sendChatFeedback({
                            userId,
                            prompt: `AI Review 2 góc nhìn: ${movie.title_vi}`,
                            response: `${aiReview.critic_review?.headline || ''} | ${aiReview.audience_review?.headline || ''}`,
                            ratingVote: 1,
                            targetType: 'ai_review',
                            movieId,
                          });
                          setAiReviewFeedbackMsg(res.message);
                        }}
                        className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full border text-[11px] transition ${
                          aiReviewVote === 1
                            ? 'bg-emerald-500/25 border-emerald-400 text-emerald-300 font-bold'
                            : 'bg-white/5 border-white/10 text-slate-300 hover:text-emerald-300'
                        }`}
                      >
                        <ThumbsUp className="w-3 h-3" /> Hữu ích
                      </button>
                      <button
                        type="button"
                        onClick={async () => {
                          setAiReviewVote(-1);
                          const res = await api.sendChatFeedback({
                            userId,
                            prompt: `AI Review 2 góc nhìn: ${movie.title_vi}`,
                            response: `${aiReview.critic_review?.headline || ''} | ${aiReview.audience_review?.headline || ''}`,
                            ratingVote: -1,
                            targetType: 'ai_review',
                            movieId,
                          });
                          setAiReviewFeedbackMsg(res.message);
                        }}
                        className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full border text-[11px] transition ${
                          aiReviewVote === -1
                            ? 'bg-rose-500/25 border-rose-400 text-rose-300 font-bold'
                            : 'bg-white/5 border-white/10 text-slate-300 hover:text-rose-300'
                        }`}
                      >
                        <ThumbsDown className="w-3 h-3" /> Chưa ổn
                      </button>
                    </div>
                  </div>
                  {aiReviewFeedbackMsg && (
                    <div className="text-[11px] text-emerald-300">{aiReviewFeedbackMsg}</div>
                  )}
                </div>
              )}
            </div>

            {/* Interactive Rating + Vietnamese Review Sentiment Box */}
            <div className="p-5 rounded-2xl bg-white/[0.04] border border-white/10 space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div>
                  <h3 className="font-bold text-white flex items-center gap-2">
                    <Sparkles className="w-4 h-4 text-amber-400" />
                    Chấm điểm & Bình luận Tiếng Việt (Cập nhật ML Real-time)
                  </h3>
                  <p className="text-xs text-slate-400 mt-0.5">
                    Hệ thống phân tích sắc thái bình luận tiếng Việt để tự động tinh chỉnh gợi ý cho bạn.
                  </p>
                </div>

                {/* Star Rating */}
                <div className="flex items-center gap-1">
                  {[1, 2, 3, 4, 5].map((s) => (
                    <button
                      key={s}
                      onClick={() => handleQuickRate(s)}
                      className="p-1 hover:scale-110 transition"
                      title={`Chấm ${s} sao`}
                    >
                      <Star
                        className={`w-6 h-6 ${
                          s <= selectedStar ? 'text-amber-400 fill-amber-400' : 'text-slate-600'
                        }`}
                      />
                    </button>
                  ))}
                  {selectedStar > 0 && (
                    <span className="ml-2 text-xs font-bold text-amber-300">{selectedStar}/5★</span>
                  )}
                </div>
              </div>

              <form onSubmit={handleSubmitReview} className="flex flex-col sm:flex-row gap-2">
                <input
                  type="text"
                  value={reviewText}
                  onChange={(e) => setReviewText(e.target.value)}
                  placeholder="Viết cảm nhận tiếng Việt... VD: Phim quá xuất sắc, kịch bản hack não nhưng đoạn kết hơi buồn"
                  className="flex-1 px-4 py-3 rounded-xl bg-[#090a0f] border border-white/15 text-sm text-white placeholder:text-slate-500 focus:outline-none focus:border-rose-500"
                />
                <button
                  type="submit"
                  disabled={submitting || !reviewText.trim()}
                  className="px-5 py-3 rounded-xl bg-rose-600 hover:bg-rose-500 disabled:opacity-50 font-bold text-sm text-white inline-flex items-center justify-center gap-2 transition"
                >
                  <Send className="w-4 h-4" />
                  {submitting ? 'Đang phân tích...' : 'Gửi & Phân tích'}
                </button>
              </form>

              {lastSentiment && (
                <div className="p-3.5 rounded-xl bg-emerald-500/10 border border-emerald-500/30 text-xs flex flex-wrap items-center gap-3">
                  <span className="font-bold text-emerald-300">
                    Kết quả Vietnamese Sentiment NLP: {lastSentiment.label_vi} ({Math.round(lastSentiment.confidence * 100)}%)
                  </span>
                  <span className="text-slate-300">
                    Điểm cảm xúc: <strong>{lastSentiment.score}</strong> → Quy đổi:{' '}
                    <strong>{lastSentiment.implied_rating}★</strong>
                  </span>
                  <span className="text-slate-400 ml-auto">Engine: {lastSentiment.engine}</span>
                </div>
              )}

              {/* Community Reviews */}
              {detail.reviews?.length > 0 && (
                <div className="space-y-2.5 pt-2">
                  <div className="flex items-center justify-between text-xs text-slate-400">
                    <span className="font-semibold text-slate-200">
                      Bình luận cộng đồng ({detail.sentiment_summary.total})
                    </span>
                    <div className="flex gap-3">
                      <span className="text-emerald-400">Tích cực: {detail.sentiment_summary.positive}</span>
                      <span className="text-slate-400">Trung lập: {detail.sentiment_summary.neutral}</span>
                      <span className="text-rose-400">Tiêu cực: {detail.sentiment_summary.negative}</span>
                    </div>
                  </div>
                  <div className="space-y-2 max-h-48 overflow-y-auto pr-1">
                    {detail.reviews.map((rv) => (
                      <div key={rv.id} className="p-3 rounded-xl bg-black/30 border border-white/5 text-xs space-y-1">
                        <div className="flex items-center justify-between">
                          <span className="font-bold text-slate-200 inline-flex items-center gap-1.5">
                            <User className="w-3.5 h-3.5 text-slate-400" />
                            {rv.display_name}
                          </span>
                          <span
                            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-bold ${
                              rv.sentiment_label === 'POS'
                                ? 'bg-emerald-500/15 text-emerald-300'
                                : rv.sentiment_label === 'NEG'
                                ? 'bg-rose-500/15 text-rose-300'
                                : 'bg-slate-500/15 text-slate-300'
                            }`}
                          >
                            {rv.sentiment_label === 'POS' && <ThumbsUp className="w-3 h-3" />}
                            {rv.sentiment_label === 'NEG' && <ThumbsDown className="w-3 h-3" />}
                            {rv.sentiment_label === 'NEU' && <Minus className="w-3 h-3" />}
                            {rv.sentiment_label_vi} ({Math.round((rv.confidence || 0.7) * 100)}%)
                          </span>
                        </div>
                        <p className="text-slate-300">{rv.content}</p>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {/* Similar Movies */}
            {detail.similar_movies?.length > 0 && (
              <div className="space-y-3">
                <h3 className="font-bold text-white text-base">
                  Phim tương đồng ngữ nghĩa (Vietnamese Semantic Vector)
                </h3>
                <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-3">
                  {detail.similar_movies.map((sm) => (
                    <div
                      key={sm.movie.id}
                      onClick={() => handleSwitchMovie(sm.movie.id, null)}
                      className="rounded-xl overflow-hidden bg-white/5 border border-white/10 hover:border-rose-500/50 cursor-pointer transition group"
                    >
                      <div className="aspect-[2/3] relative">
                        <PosterImage movie={sm.movie} />
                        <span className="absolute top-1.5 left-1.5 px-1.5 py-0.5 rounded bg-black/80 text-[10px] font-bold text-emerald-300">
                          {sm.match_percent}%
                        </span>
                      </div>
                      <div className="p-2">
                        <div className="text-[11px] font-bold text-white line-clamp-2 group-hover:text-rose-400">
                          {sm.movie.title_vi}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
