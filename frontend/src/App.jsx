import React, { useEffect, useState, useCallback } from 'react';
import { Sparkles, Film, Filter, MessageSquareText, Trophy, Search, ArrowDownCircle } from 'lucide-react';
import { api, setStoredToken } from './api/client';
import Navbar from './components/Navbar';
import HeroBanner from './components/HeroBanner';
import MoodSearchBar from './components/MoodSearchBar';
import TodayPreferencesBar from './components/TodayPreferencesBar';
import LearningStatusBar from './components/LearningStatusBar';
import RankingRow from './components/RankingRow';
import MovieCard from './components/MovieCard';
import MovieDetailModal from './components/MovieDetailModal';
import OnboardingModal from './components/OnboardingModal';
import AuthModal from './components/AuthModal';
import ChatbotWidget from './components/ChatbotWidget';
import AnalyticsDashboard from './components/AnalyticsDashboard';

export default function App() {
  const [activeTab, setActiveTab] = useState('discover'); // 'discover' | 'charts' | 'lab'
  const [demoUsers, setDemoUsers] = useState([]);
  const [currentUser, setCurrentUser] = useState(null);
  const [isAuthenticated, setIsAuthenticated] = useState(false);
  const [activeUserId, setActiveUserId] = useState(1);

  const [recData, setRecData] = useState(null);
  const [recCount, setRecCount] = useState(12); // Luôn >= 10 phim
  const [rankings, setRankings] = useState(null);

  const [allMovies, setAllMovies] = useState([]);
  const [totalCatalog, setTotalCatalog] = useState(0);
  const [catalogLimit, setCatalogLimit] = useState(24);
  const [genres, setGenres] = useState([]);
  const [selectedGenre, setSelectedGenre] = useState('Tất cả');
  const [selectedSort, setSelectedSort] = useState('popularity');
  const [catalogSearch, setCatalogSearch] = useState('');

  const [moodResult, setMoodResult] = useState(null);
  const [moodLoading, setMoodLoading] = useState(false);

  const [detailMovieId, setDetailMovieId] = useState(null);
  const [detailRecContext, setDetailRecContext] = useState(null);
  const [showOnboarding, setShowOnboarding] = useState(false);
  const [showAuthModal, setShowAuthModal] = useState(false);
  const [chatOpen, setChatOpen] = useState(false);
  const [toast, setToast] = useState('');
  const [learningRefreshKey, setLearningRefreshKey] = useState(0);

  const showToast = (msg) => {
    setToast(msg);
    setTimeout(() => setToast(''), 3800);
  };

  const loadRecommendations = useCallback(async (uid, k = recCount) => {
    const rRes = await api.getPersonalized(uid, Math.max(10, k));
    setRecData(rRes);
    if (rRes?.user) {
      setCurrentUser(rRes.user);
    }
    return rRes;
  }, [recCount]);

  // Khởi tạo phiên đăng nhập + bảng xếp hạng + danh sách thể loại
  useEffect(() => {
    api.getGenres().then((g) => setGenres(g.genres || []));
    api.getRankings(12).then((rk) => setRankings(rk));

    api.getMe().then((me) => {
      const demos = me.demo_users || [];
      setDemoUsers(demos);
      if (me.authenticated && me.user) {
        setIsAuthenticated(true);
        setCurrentUser(me.user);
        setActiveUserId(me.user.id);
        if (me.needs_onboarding) {
          setShowOnboarding(true);
        }
      } else {
        setIsAuthenticated(false);
        const firstDemo = demos[0] || { id: 1, display_name: 'Minh Anh', username: 'minh_anh', rating_count: 14 };
        setCurrentUser(firstDemo);
        setActiveUserId(firstDemo.id);
      }
    });
  }, []);

  useEffect(() => {
    if (activeUserId) {
      loadRecommendations(activeUserId, recCount);
    }
  }, [activeUserId, recCount, loadRecommendations]);

  useEffect(() => {
    api
      .getMovies({
        genre: selectedGenre !== 'Tất cả' ? selectedGenre : undefined,
        sort: selectedSort,
        q: catalogSearch.trim() || undefined,
        limit: catalogLimit,
      })
      .then((m) => {
        setAllMovies(m.movies || []);
        setTotalCatalog(m.total || 0);
      });
  }, [selectedGenre, selectedSort, catalogSearch, catalogLimit]);

  const handleAuthSuccess = (user, authed, needsOnboarding) => {
    setCurrentUser(user);
    setIsAuthenticated(authed);
    setActiveUserId(user.id);
    setMoodResult(null);
    api.getUsers().then((r) => setDemoUsers(r.users || []));
    if (needsOnboarding) {
      setShowOnboarding(true);
    }
    showToast(`Chào mừng ${user.display_name.split('(')[0].trim()}!`);
  };

  const handleLogout = async () => {
    await api.logout();
    setStoredToken('');
    setIsAuthenticated(false);
    const fallback = demoUsers[0] || { id: 1 };
    setActiveUserId(fallback.id);
    setMoodResult(null);
    showToast('Đã đăng xuất — chuyển về chế độ xem Demo.');
  };

  const handleMoodSearch = async (query) => {
    setMoodLoading(true);
    try {
      const res = await api.moodSearch(query, activeUserId, 12);
      setMoodResult(res);
    } finally {
      setMoodLoading(false);
    }
  };

  const handleInteractionSaved = () => {
    loadRecommendations(activeUserId, recCount);
    setLearningRefreshKey((k) => k + 1);
    api.getUsers().then((r) => setDemoUsers(r.users || []));
    showToast('Đã cập nhật mô hình Hybrid ML theo tương tác mới của bạn!');
  };

  const handleImplicitFeedback = (eventType, title) => {
    loadRecommendations(activeUserId, recCount);
    setLearningRefreshKey((k) => k + 1);
    if (eventType === 'review_bounce') {
      showToast(`🧠 AI ghi nhận bạn xem review "${title}" rồi bấm X bỏ qua — tự giảm ưu tiên gu tương tự!`);
    }
  };

  const handleConstraintsUpdated = (updatedUser, msg) => {
    if (updatedUser) setCurrentUser(updatedUser);
    loadRecommendations(activeUserId, recCount);
    setLearningRefreshKey((k) => k + 1);
    if (msg) showToast(msg);
  };

  const handleDismissMovie = async (movieId, title) => {
    await api.dismissMovie(activeUserId, movieId);
    loadRecommendations(activeUserId, recCount);
    setLearningRefreshKey((k) => k + 1);
    showToast(`Đã ẩn "${title}" — AI đã thay thế phim mới vào danh sách đề xuất!`);
  };

  const featuredItem = recData?.items?.[0];
  const charts = rankings?.charts;
  const isNewUser = (recData?.interaction_count || 0) === 0;

  return (
    <div className="min-h-screen bg-[#090a0f] text-slate-100 flex flex-col">
      <Navbar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        currentUser={currentUser}
        isAuthenticated={isAuthenticated}
        onOpenAuth={() => setShowAuthModal(true)}
        onLogout={handleLogout}
        onOpenOnboarding={() => setShowOnboarding(true)}
        onToggleChat={() => setChatOpen((o) => !o)}
      />

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6 sm:py-8 space-y-10">
        {activeTab === 'discover' && (
          <>
            {/* Hero Featured Recommendation */}
            <HeroBanner
              featuredItem={featuredItem}
              profileStage={recData?.profile_stage}
              adaptiveWeights={recData?.adaptive_weights}
              onOpenDetail={(mid, ctx) => {
                setDetailMovieId(mid);
                setDetailRecContext(ctx);
              }}
              onOpenChat={() => setChatOpen(true)}
            />

            {/* Cold-Start Prompt Banner for new / 0-rating user */}
            {isNewUser && (
              <div className="p-4 sm:p-5 rounded-2xl bg-gradient-to-r from-amber-500/15 via-rose-500/10 to-violet-500/15 border border-amber-500/30 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
                <div>
                  <div className="font-bold text-amber-300 text-sm">
                    Bạn là người dùng mới (Cold-Start • 0 lịch sử xem)
                  </div>
                  <p className="text-xs text-slate-300 mt-0.5">
                    Trả lời 4 câu hỏi nhanh để AI định vị gu phim tức thì — hoặc bỏ qua nếu bạn chỉ muốn xem các bảng xếp hạng nổi bật!
                  </p>
                </div>
                <button
                  onClick={() => setShowOnboarding(true)}
                  className="px-4 py-2 rounded-xl bg-amber-500 hover:bg-amber-400 text-black font-bold text-xs shrink-0 transition"
                >
                  Mở khảo sát gu phim
                </button>
              </div>
            )}

            {/* Vietnamese Mood & Natural Language Search */}
            <MoodSearchBar
              onSearch={handleMoodSearch}
              onClear={() => setMoodResult(null)}
              searchResult={moodResult}
              loading={moodLoading}
            />

            {/* Mood Search Results Grid (>= 10 movies) */}
            {moodResult && (
              <section className="space-y-4">
                <div className="flex items-center justify-between">
                  <h2 className="text-xl font-extrabold text-white flex items-center gap-2">
                    <Sparkles className="w-5 h-5 text-emerald-400" />
                    Kết quả AI ({moodResult.items.length} phim) cho: &ldquo;{moodResult.query}&rdquo;
                  </h2>
                  <button
                    onClick={() => setMoodResult(null)}
                    className="text-xs text-rose-400 hover:underline font-semibold"
                  >
                    Xóa kết quả tìm kiếm
                  </button>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-4">
                  {moodResult.items.map((item) => (
                    <MovieCard
                      key={item.movie.id}
                      item={item}
                      onSelect={(mid, ctx) => {
                        setDetailMovieId(mid);
                        setDetailRecContext(ctx);
                      }}
                      onDismiss={handleDismissMovie}
                    />
                  ))}
                </div>
              </section>
            )}

            {/* Personalized Recommendations Section (>= 10 movies) + Today Preferences Bar */}
            <section className="space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-2">
                <div>
                  <h2 className="text-xl sm:text-2xl font-extrabold text-white flex items-center gap-2">
                    <Sparkles className="w-5 h-5 text-rose-500" />
                    Đề xuất Cá nhân hóa cho {currentUser?.display_name?.split('(')[0]?.trim() || 'bạn'} ({recData?.items?.length || 0} phim)
                  </h2>
                  <p className="text-xs text-slate-400 mt-0.5">
                    Model 2 · Multi-Behavior LightGCN (Ratings + Hành vi Web/Chat/Review) • Đồng bộ tức thời với Model 1 (Chatbot) • Luôn ≥ 10 phim
                  </p>
                </div>

                <div className="flex items-center gap-2 text-xs">
                  <span className="text-slate-400">Số phim gợi ý:</span>
                  {[12, 15, 18].map((n) => (
                    <button
                      key={n}
                      onClick={() => setRecCount(n)}
                      className={`px-2.5 py-1 rounded-lg font-bold border transition ${
                        recCount === n
                          ? 'bg-rose-600 border-rose-500 text-white'
                          : 'bg-white/5 border-white/10 text-slate-300 hover:bg-white/10'
                      }`}
                    >
                      {n}
                    </button>
                  ))}
                </div>
              </div>

              {/* Today's Dynamic Constraints Control Bar (for returning users & everyone) */}
              <TodayPreferencesBar
                userId={activeUserId}
                user={currentUser}
                activeConstraints={recData?.active_constraints}
                onUpdated={handleConstraintsUpdated}
              />

              {/* Live Continual Learning Status Strip (Time-Decay, Implicit Bounce, Bandit, Time-of-Day) */}
              <LearningStatusBar
                userId={activeUserId}
                telemetry={recData?.learning_telemetry}
                refreshKey={learningRefreshKey}
              />

              <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-4">
                {(recData?.items || []).map((item) => (
                  <MovieCard
                    key={item.movie.id}
                    item={item}
                    onSelect={(mid, ctx) => {
                      setDetailMovieId(mid);
                      setDetailRecContext(ctx);
                    }}
                    onDismiss={handleDismissMovie}
                  />
                ))}
              </div>
            </section>

            {/* Real-world Curated Top Charts Carousels (Netflix / Box Office Mojo / Metacritic / IMDb style) */}
            {charts && (
              <div className="space-y-10 pt-4 border-t border-white/10">
                <RankingRow
                  chart={charts.trending}
                  variant="trending"
                  onSelectMovie={(mid) => {
                    setDetailMovieId(mid);
                    setDetailRecContext(null);
                  }}
                />
                <RankingRow
                  chart={charts.box_office}
                  variant="box_office"
                  onSelectMovie={(mid) => {
                    setDetailMovieId(mid);
                    setDetailRecContext(null);
                  }}
                />
                <RankingRow
                  chart={charts.critics_choice}
                  variant="critics_choice"
                  onSelectMovie={(mid) => {
                    setDetailMovieId(mid);
                    setDetailRecContext(null);
                  }}
                />
                <RankingRow
                  chart={charts.top_rated}
                  variant="top_rated"
                  onSelectMovie={(mid) => {
                    setDetailMovieId(mid);
                    setDetailRecContext(null);
                  }}
                />
              </div>
            )}

            {/* Full 999-Movie Catalog with Search, Genre & Sort */}
            <section className="space-y-4 pt-6 border-t border-white/10">
              <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
                <h2 className="text-xl font-extrabold text-white flex items-center gap-2">
                  <Film className="w-5 h-5 text-violet-400" />
                  Kho Phim Tiếng Việt ({totalCatalog} phim)
                </h2>
                <div className="flex flex-wrap items-center gap-2">
                  <div className="relative">
                    <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                    <input
                      type="text"
                      value={catalogSearch}
                      onChange={(e) => setCatalogSearch(e.target.value)}
                      placeholder="Tìm tên phim, đạo diễn..."
                      className="pl-8 pr-3 py-1.5 rounded-xl bg-white/5 border border-white/10 text-xs text-white placeholder:text-slate-500 focus:outline-none focus:border-rose-500 w-48"
                    />
                  </div>
                  <Filter className="w-4 h-4 text-slate-400 hidden sm:block" />
                  <select
                    value={selectedGenre}
                    onChange={(e) => setSelectedGenre(e.target.value)}
                    className="px-3 py-1.5 rounded-xl bg-white/5 border border-white/10 text-xs text-slate-200 focus:outline-none"
                  >
                    <option value="Tất cả" className="bg-[#12141f]">Tất cả thể loại</option>
                    {genres.map((g) => (
                      <option key={g} value={g} className="bg-[#12141f]">{g}</option>
                    ))}
                  </select>
                  <select
                    value={selectedSort}
                    onChange={(e) => setSelectedSort(e.target.value)}
                    className="px-3 py-1.5 rounded-xl bg-white/5 border border-white/10 text-xs text-slate-200 focus:outline-none"
                  >
                    <option value="popularity" className="bg-[#12141f]">Sắp xếp: Trending</option>
                    <option value="revenue" className="bg-[#12141f]">Sắp xếp: Doanh thu cao nhất</option>
                    <option value="critics" className="bg-[#12141f]">Sắp xếp: Chuyên gia (Metascore)</option>
                    <option value="rating" className="bg-[#12141f]">Sắp xếp: Điểm khán giả</option>
                    <option value="year" className="bg-[#12141f]">Sắp xếp: Mới phát hành</option>
                  </select>
                </div>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-4">
                {allMovies.map((m) => (
                  <MovieCard
                    key={m.id}
                    item={m}
                    onSelect={(mid) => {
                      setDetailMovieId(mid);
                      setDetailRecContext(null);
                    }}
                  />
                ))}
              </div>

              {allMovies.length < totalCatalog && (
                <div className="text-center pt-2">
                  <button
                    onClick={() => setCatalogLimit((l) => l + 24)}
                    className="inline-flex items-center gap-2 px-6 py-2.5 rounded-xl bg-white/5 hover:bg-white/10 border border-white/15 text-xs font-bold text-slate-200 transition"
                  >
                    <ArrowDownCircle className="w-4 h-4 text-rose-400" />
                    Xem thêm phim ({allMovies.length}/{totalCatalog})
                  </button>
                </div>
              )}
            </section>
          </>
        )}

        {/* Dedicated Top Charts Tab */}
        {activeTab === 'charts' && charts && (
          <div className="space-y-10">
            <div>
              <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-amber-500/15 border border-amber-500/30 text-amber-300 text-xs font-bold mb-2">
                <Trophy className="w-3.5 h-3.5" /> Bảng Xếp Hạng Điện Ảnh Thực Tế
              </span>
              <h1 className="text-2xl sm:text-3xl font-extrabold text-white">
                Top Phim Trending, Doanh Thu Phòng Vé & Chuyên Gia Bình Chọn
              </h1>
              <p className="text-sm text-slate-400 mt-1">
                Tổng hợp từ dữ liệu thực tế {rankings?.total_catalog || 999} bộ phim (TMDB Trending & Box Office USD, Metacritic, Rotten Tomatoes, Oscar & IMDb Bayesian Rating).
              </p>
            </div>

            <RankingRow chart={charts.trending} variant="trending" onSelectMovie={(mid) => { setDetailMovieId(mid); setDetailRecContext(null); }} />
            <RankingRow chart={charts.box_office} variant="box_office" onSelectMovie={(mid) => { setDetailMovieId(mid); setDetailRecContext(null); }} />
            <RankingRow chart={charts.critics_choice} variant="critics_choice" onSelectMovie={(mid) => { setDetailMovieId(mid); setDetailRecContext(null); }} />
            <RankingRow chart={charts.top_rated} variant="top_rated" onSelectMovie={(mid) => { setDetailMovieId(mid); setDetailRecContext(null); }} />
            <RankingRow chart={charts.oscar_winners} variant="oscar_winners" onSelectMovie={(mid) => { setDetailMovieId(mid); setDetailRecContext(null); }} />
          </div>
        )}

        {/* ML & NLP Lab Tab */}
        {activeTab === 'lab' && <AnalyticsDashboard userId={activeUserId} />}
      </main>

      <footer className="border-t border-white/10 py-6 text-center text-xs text-slate-500">
        CineMind AI — Kiến trúc 2 Mô hình Khép kín • Model 1: Qwen2.5 Multi-Task NLP &amp; Chatbot (Ollama) ⇄ Model 2: Multi-Behavior LightGCN RecSys
      </footer>

      {!chatOpen && (
        <button
          onClick={() => setChatOpen(true)}
          className="fixed bottom-6 right-6 z-40 flex items-center gap-2 px-5 py-3.5 rounded-full bg-gradient-to-r from-rose-600 to-violet-600 hover:from-rose-500 hover:to-violet-500 text-white font-bold text-sm shadow-2xl shadow-rose-600/40 hover:scale-105 transition"
        >
          <MessageSquareText className="w-5 h-5" />
          Hỏi Trợ lý AI
        </button>
      )}

      {/* Modals & Drawers */}
      <MovieDetailModal
        movieId={detailMovieId}
        recContext={detailRecContext}
        userId={activeUserId}
        onClose={() => setDetailMovieId(null)}
        onSelectMovie={(mid, ctx) => {
          setDetailMovieId(mid);
          setDetailRecContext(ctx);
        }}
        onInteractionSaved={handleInteractionSaved}
        onImplicitFeedback={handleImplicitFeedback}
      />

      {showOnboarding && (
        <OnboardingModal
          userId={activeUserId}
          userName={currentUser?.display_name?.split('(')[0]?.trim() || 'Bạn'}
          isNewUser={isNewUser}
          genres={genres}
          movies={allMovies.length ? allMovies : charts?.trending?.items || []}
          onClose={() => setShowOnboarding(false)}
          onSaved={handleConstraintsUpdated}
        />
      )}

      <AuthModal
        isOpen={showAuthModal}
        onClose={() => setShowAuthModal(false)}
        demoUsers={demoUsers}
        activeUserId={activeUserId}
        onAuthSuccess={handleAuthSuccess}
      />

      <ChatbotWidget
        isOpen={chatOpen}
        onClose={() => setChatOpen(false)}
        userId={activeUserId}
        onOpenMovie={(mid) => {
          setDetailMovieId(mid);
          setDetailRecContext(null);
        }}
        onProfileSynced={(signals) => {
          loadRecommendations(activeUserId, recCount);
          setLearningRefreshKey((k) => k + 1);
          const parts = [];
          if (signals?.included_genres?.length) parts.push(`thích ${signals.included_genres.join(', ')}`);
          if (signals?.excluded_genres?.length) parts.push(`tránh ${signals.excluded_genres.join(', ')}`);
          if (signals?.moods?.length) parts.push(`tâm trạng ${signals.moods.join(', ')}`);
          showToast(
            `🔄 Model 1 đã đồng bộ gu (${parts.join(' · ') || 'phiên chat'}) sang Model 2 — trang chủ đã cập nhật!`
          );
        }}
      />

      {toast && (
        <div className="fixed bottom-6 left-1/2 -translate-x-1/2 z-50 px-5 py-3 rounded-2xl bg-emerald-600 text-white text-xs sm:text-sm font-bold shadow-2xl">
          ✓ {toast}
        </div>
      )}
    </div>
  );
}
