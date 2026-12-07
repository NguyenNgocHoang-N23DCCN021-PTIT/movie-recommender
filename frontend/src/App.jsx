import React, { useEffect, useState, useCallback } from 'react';
import { Sparkles, Film, Filter, MessageSquareText } from 'lucide-react';
import { api } from './api/client';
import Navbar from './components/Navbar';
import HeroBanner from './components/HeroBanner';
import MoodSearchBar from './components/MoodSearchBar';
import MovieCard from './components/MovieCard';
import MovieDetailModal from './components/MovieDetailModal';
import OnboardingModal from './components/OnboardingModal';
import ChatbotWidget from './components/ChatbotWidget';
import AnalyticsDashboard from './components/AnalyticsDashboard';

export default function App() {
  const [activeTab, setActiveTab] = useState('discover');
  const [users, setUsers] = useState([]);
  const [activeUserId, setActiveUserId] = useState(1);

  const [recData, setRecData] = useState(null);
  const [allMovies, setAllMovies] = useState([]);
  const [genres, setGenres] = useState([]);
  const [countries, setCountries] = useState([]);
  const [selectedGenre, setSelectedGenre] = useState('Tất cả');
  const [selectedCountry, setSelectedCountry] = useState('Tất cả');

  const [moodResult, setMoodResult] = useState(null);
  const [moodLoading, setMoodLoading] = useState(false);

  const [detailMovieId, setDetailMovieId] = useState(null);
  const [detailRecContext, setDetailRecContext] = useState(null);
  const [showOnboarding, setShowOnboarding] = useState(false);
  const [chatOpen, setChatOpen] = useState(false);
  const [toast, setToast] = useState('');

  const showToast = (msg) => {
    setToast(msg);
    setTimeout(() => setToast(''), 3500);
  };

  const loadUsersAndRecs = useCallback(async (uid) => {
    const [uRes, rRes] = await Promise.all([api.getUsers(), api.getPersonalized(uid, 12)]);
    setUsers(uRes.users || []);
    setRecData(rRes);
  }, []);

  useEffect(() => {
    api.getGenres().then((g) => {
      setGenres(g.genres || []);
      setCountries(g.countries || []);
    });
    api.getMovies().then((m) => setAllMovies(m.movies || []));
  }, []);

  useEffect(() => {
    loadUsersAndRecs(activeUserId);
  }, [activeUserId, loadUsersAndRecs]);

  useEffect(() => {
    api
      .getMovies({
        genre: selectedGenre !== 'Tất cả' ? selectedGenre : undefined,
        country: selectedCountry !== 'Tất cả' ? selectedCountry : undefined,
      })
      .then((m) => setAllMovies(m.movies || []));
  }, [selectedGenre, selectedCountry]);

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
    loadUsersAndRecs(activeUserId);
    showToast('Đã cập nhật mô hình Hybrid ML theo tương tác mới của bạn!');
  };

  const activeUser = users.find((u) => u.id === activeUserId);
  const featuredItem = recData?.items?.[0];

  return (
    <div className="min-h-screen bg-[#090a0f] text-slate-100 flex flex-col">
      <Navbar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        users={users}
        activeUserId={activeUserId}
        onSelectUser={(id) => {
          setActiveUserId(id);
          setMoodResult(null);
        }}
        onOpenOnboarding={() => setShowOnboarding(true)}
        onToggleChat={() => setChatOpen((o) => !o)}
      />

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6 sm:py-8 space-y-10">
        {activeTab === 'discover' ? (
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

            {/* Cold-Start Prompt Banner for new user */}
            {recData?.interaction_count === 0 && (
              <div className="p-4 sm:p-5 rounded-2xl bg-gradient-to-r from-amber-500/15 via-rose-500/10 to-violet-500/15 border border-amber-500/30 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
                <div>
                  <div className="font-bold text-amber-300 text-sm">
                    Trạng thái Cold-Start: Người dùng mới (0 lượt đánh giá)
                  </div>
                  <p className="text-xs text-slate-300 mt-0.5">
                    Hãy chọn 2–5 phim hoặc thể loại yêu thích để xem hệ thống Adaptive Hybrid cá nhân hóa ngay lập tức!
                  </p>
                </div>
                <button
                  onClick={() => setShowOnboarding(true)}
                  className="px-4 py-2 rounded-xl bg-amber-500 hover:bg-amber-400 text-black font-bold text-xs shrink-0 transition"
                >
                  Bắt đầu Onboarding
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

            {/* Mood Search Results Grid */}
            {moodResult && (
              <section className="space-y-4">
                <div className="flex items-center justify-between">
                  <h2 className="text-xl font-extrabold text-white flex items-center gap-2">
                    <Sparkles className="w-5 h-5 text-emerald-400" />
                    Kết quả AI cho: &ldquo;{moodResult.query}&rdquo;
                  </h2>
                  <button
                    onClick={() => setMoodResult(null)}
                    className="text-xs text-rose-400 hover:underline font-semibold"
                  >
                    Xóa bộ lọc tìm kiếm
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
                    />
                  ))}
                </div>
              </section>
            )}

            {/* Personalized Adaptive Hybrid Recommendations */}
            <section className="space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-2">
                <div>
                  <h2 className="text-xl sm:text-2xl font-extrabold text-white flex items-center gap-2">
                    <Sparkles className="w-5 h-5 text-rose-500" />
                    Gợi ý Cá nhân hóa (Adaptive Hybrid AI)
                  </h2>
                  <p className="text-xs text-slate-400 mt-0.5">
                    Kết hợp Neural CF (NeuMF) + SVD + Vector Ngữ nghĩa Tiếng Việt + Cảm xúc Bình luận ({recData?.interaction_count || 0} tương tác đã học)
                  </p>
                </div>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-4">
                {(recData?.items || []).map((item) => (
                  <MovieCard
                    key={item.movie.id}
                    item={item}
                    onSelect={(mid, ctx) => {
                      setDetailMovieId(mid);
                      setDetailRecContext(ctx);
                    }}
                  />
                ))}
              </div>
            </section>

            {/* Full Movie Catalog with Filters */}
            <section className="space-y-4 pt-4 border-t border-white/10">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <h2 className="text-xl font-extrabold text-white flex items-center gap-2">
                  <Film className="w-5 h-5 text-violet-400" />
                  Kho Phim Tiếng Việt ({allMovies.length} phim)
                </h2>
                <div className="flex flex-wrap items-center gap-2">
                  <Filter className="w-4 h-4 text-slate-400" />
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
                    value={selectedCountry}
                    onChange={(e) => setSelectedCountry(e.target.value)}
                    className="px-3 py-1.5 rounded-xl bg-white/5 border border-white/10 text-xs text-slate-200 focus:outline-none"
                  >
                    <option value="Tất cả" className="bg-[#12141f]">Tất cả quốc gia</option>
                    {countries.map((c) => (
                      <option key={c} value={c} className="bg-[#12141f]">{c}</option>
                    ))}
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
            </section>
          </>
        ) : (
          <AnalyticsDashboard />
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-white/10 py-6 text-center text-xs text-slate-500">
        CineMind AI — Đồ án Cuối kỳ Hệ thống Thông minh • Hybrid ML (NeuMF + SVD) • Vietnamese NLP • RAG LLM Chatbot
      </footer>

      {/* Floating Chat Trigger */}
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
      />

      {showOnboarding && (
        <OnboardingModal
          userId={activeUserId}
          userName={activeUser?.display_name || 'Bạn'}
          genres={genres}
          movies={allMovies}
          onClose={() => setShowOnboarding(false)}
          onSaved={handleInteractionSaved}
        />
      )}

      <ChatbotWidget
        isOpen={chatOpen}
        onClose={() => setChatOpen(false)}
        userId={activeUserId}
        onOpenMovie={(mid) => {
          setDetailMovieId(mid);
          setDetailRecContext(null);
        }}
      />

      {/* Toast Notification */}
      {toast && (
        <div className="fixed bottom-6 left-1/2 -translate-x-1/2 z-50 px-5 py-3 rounded-2xl bg-emerald-600 text-white text-xs sm:text-sm font-bold shadow-2xl">
          ✓ {toast}
        </div>
      )}
    </div>
  );
}
