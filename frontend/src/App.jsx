import React, { useEffect, useState, useCallback, useRef } from 'react';
import { Sparkles, MessageSquareText, Trophy } from 'lucide-react';
import { api, setStoredToken } from './api/client';
import Navbar from './components/Navbar';
import MoodSearchBar from './components/MoodSearchBar';
import TodayPreferencesBar from './components/TodayPreferencesBar';
import LearningStatusBar from './components/LearningStatusBar';
import RankingRow from './components/RankingRow';
import MovieCard from './components/MovieCard';
import MovieDetailModal from './components/MovieDetailModal';
import OnboardingModal from './components/OnboardingModal';
import AuthModal from './components/AuthModal';
import ChatbotWidget from './components/ChatbotWidget';

// Nói rõ khi máy chủ đang dùng phương án dự phòng vì một phần hệ thống tạm nghỉ
function DegradedNote({ degraded }) {
  if (!degraded) return null;
  return (
    <p role="status" className="px-4 py-2.5 rounded-xl bg-amber-500/10 border border-amber-500/30 text-sm text-amber-200">
      {degraded.message}
    </p>
  );
}

export default function App() {
  const [activeTab, setActiveTab] = useState('discover'); // 'discover' | 'charts'
  const [demoUsers, setDemoUsers] = useState([]);
  const [currentUser, setCurrentUser] = useState(null);
  const [isAuthenticated, setIsAuthenticated] = useState(false);
  // null cho tới khi biết đang xem bằng tài khoản nào (tránh tải nhầm đề xuất của user 1 lúc mở trang)
  const [activeUserId, setActiveUserId] = useState(null);
  const activeUserRef = useRef(null);
  activeUserRef.current = activeUserId;

  const [sessionDown, setSessionDown] = useState(null);
  const [recData, setRecData] = useState(null);
  const [recCount, setRecCount] = useState(12); // Luôn >= 10 phim
  const [rankings, setRankings] = useState(null);

  const [allMovies, setAllMovies] = useState([]); // danh sách phim cho câu 4 của khảo sát gu
  const [genres, setGenres] = useState([]);

  const [moodResult, setMoodResult] = useState(null);
  const [moodLoading, setMoodLoading] = useState(false);

  const [detailMovieId, setDetailMovieId] = useState(null);
  const [detailRecContext, setDetailRecContext] = useState(null);
  const [showOnboarding, setShowOnboarding] = useState(false);
  const [showAuthModal, setShowAuthModal] = useState(false);
  const [chatOpen, setChatOpen] = useState(false);
  const [toast, setToast] = useState('');
  const [toastError, setToastError] = useState(false);
  const [learningRefreshKey, setLearningRefreshKey] = useState(0);

  const showToast = (msg, isError = false) => {
    setToast(msg);
    setToastError(isError);
    setTimeout(() => setToast(''), isError ? 6000 : 3800);
  };

  // Lỗi từ API (401, 500...) hiện thành thông báo đỏ, không còn bị "nuốt" im lặng
  useEffect(() => {
    const onApiError = (e) => {
      const { status, message } = e.detail || {};
      if (status === 401) {
        showToast('Phiên đăng nhập đã hết hạn. Hãy tải lại trang hoặc đăng nhập lại.', true);
      } else if (status === 503) {
        showToast(message, true); // một phần hệ thống đang nghỉ, máy chủ đã gửi sẵn câu dễ hiểu
      } else {
        showToast(`Lỗi máy chủ: ${message || status}`, true);
      }
    };
    window.addEventListener('cinemind-api-error', onApiError);
    return () => window.removeEventListener('cinemind-api-error', onApiError);
  }, []);

  // Chế độ Demo: backend chỉ cho GHI (khảo sát gu, chấm sao, ẩn phim, bộ lọc...) khi có token phiên.
  // Trước đây chế độ Demo không có token -> mọi thao tác ghi bị 401 và khảo sát gu bị kẹt.
  // Nay tự mở phiên demo cho tài khoản demo đang xem.
  const startDemoSession = useCallback(async (demoUser) => {
    try {
      const res = await api.demoLogin(demoUser.id);
      setStoredToken(res.token);
      setCurrentUser(res.user);
      setActiveUserId(res.user.id);
      return res;
    } catch {
      setStoredToken('');
      setCurrentUser(demoUser);
      setActiveUserId(demoUser.id);
      return null;
    }
  }, []);

  const loadRecommendations = useCallback(async (uid, k = recCount) => {
    const rRes = await api.getPersonalized(uid, Math.max(10, k));
    // Bỏ qua kết quả về muộn của tài khoản cũ (đổi tài khoản / tải lại trang khi request trước chưa xong)
    if (uid !== activeUserRef.current) return rRes;
    setRecData(rRes);
    if (rRes?.user) {
      setCurrentUser(rRes.user);
    }
    return rRes;
  }, [recCount]);

  // Khởi tạo phiên đăng nhập + bảng xếp hạng + danh sách thể loại
  useEffect(() => {
    let retry;
    const loadSession = () => {
      // Lỗi đã hiện bằng thông báo đỏ; mỗi phần tải riêng để một phần hỏng không chặn phần khác
      api.getGenres().then((g) => setGenres(g.genres || [])).catch(() => {});
      api.getRankings(12).then((rk) => setRankings(rk)).catch(() => {});
      api.getMe().then((me) => {
        setSessionDown(null);
        const demos = me.demo_users || [];
        setDemoUsers(demos);
        if (me.authenticated && me.user) {
          // Tài khoản demo (kể cả khi đã có phiên) vẫn hiển thị là "Demo" để nhất quán sau khi tải lại trang
          setIsAuthenticated(!me.user.is_demo);
          setCurrentUser(me.user);
          setActiveUserId(me.user.id);
          if (me.needs_onboarding) {
            setShowOnboarding(true);
          }
        } else {
          setIsAuthenticated(false);
          const firstDemo = demos[0] || { id: 1, display_name: 'Minh Anh', username: 'minh_anh', rating_count: 14 };
          startDemoSession(firstDemo);
        }
      }).catch((err) => {
        // Máy chủ chưa trả được tài khoản: nói rõ, vẫn cho xem bảng xếp hạng, 15 giây sau tự thử lại
        setSessionDown({ message: `${err.message} Trang sẽ tự thử lại.` });
        retry = setTimeout(loadSession, 15000);
      });
    };
    loadSession();
    return () => clearTimeout(retry);
  }, [startDemoSession]);

  useEffect(() => {
    if (activeUserId) {
      loadRecommendations(activeUserId, recCount).catch(() => {});
    }
  }, [activeUserId, recCount, loadRecommendations]);

  // Đang hiện danh sách dự phòng thì cứ 15 giây thử lại, phần gợi ý sống lại là trang tự về bình thường
  const recDegraded = recData?.degraded;
  useEffect(() => {
    if (!recDegraded || !activeUserId) return undefined;
    const t = setInterval(() => loadRecommendations(activeUserId, recCount).catch(() => {}), 15000);
    return () => clearInterval(t);
  }, [recDegraded, activeUserId, recCount, loadRecommendations]);

  useEffect(() => {
    api
      .getMovies({ sort: 'popularity', limit: 30 })
      .then((m) => setAllMovies(m.movies || []))
      .catch(() => setAllMovies([]));
  }, []);

  const handleAuthSuccess = (user, authed, needsOnboarding) => {
    setCurrentUser(user);
    setIsAuthenticated(authed && !user.is_demo);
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
    const fallback = demoUsers[0] || { id: 1, display_name: 'Minh Anh', username: 'minh_anh' };
    await startDemoSession(fallback);
    setMoodResult(null);
    showToast('Đã đăng xuất — chuyển về chế độ xem Demo.');
  };

  const handleMoodSearch = async (query) => {
    setMoodLoading(true);
    try {
      const res = await api.moodSearch(query, activeUserId, 12);
      setMoodResult(res);
    } catch {
      // lỗi đã hiện bằng thông báo đỏ
    } finally {
      setMoodLoading(false);
    }
  };

  const handleInteractionSaved = () => {
    loadRecommendations(activeUserId, recCount);
    setLearningRefreshKey((k) => k + 1);
    api.getUsers().then((r) => setDemoUsers(r.users || []));
    showToast('Đã cập nhật gợi ý theo tương tác mới của bạn!');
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
    try {
      await api.dismissMovie(activeUserId, movieId);
    } catch {
      return; // lỗi đã hiện bằng thông báo đỏ
    }
    loadRecommendations(activeUserId, recCount);
    setLearningRefreshKey((k) => k + 1);
    showToast(`Đã ẩn "${title}" — AI đã thay thế phim mới vào danh sách đề xuất!`);
  };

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

            {/* Cold-Start Prompt Banner for new / 0-rating user */}
            {isNewUser && !sessionDown && (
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
                <DegradedNote degraded={moodResult.degraded} />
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
                    Dựa trên gu xem và đánh giá của bạn • Luôn có ít nhất 10 phim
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

              <DegradedNote degraded={sessionDown || recDegraded} />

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

            {/* Trang chủ chỉ giữ 2 bảng: Top Trending Hiện Tại + Top Khán Giả Yêu Thích Nhất */}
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
                  chart={charts.top_rated}
                  variant="top_rated"
                  onSelectMovie={(mid) => {
                    setDetailMovieId(mid);
                    setDetailRecContext(null);
                  }}
                />
              </div>
            )}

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
                Tổng hợp từ {rankings?.total_catalog || 0} bộ phim trong hệ thống (TMDB Trending & Box Office USD, Metacritic, Rotten Tomatoes, Oscar & IMDb Bayesian Rating).
              </p>
            </div>

            {(() => {
              const empty = ['box_office', 'critics_choice', 'oscar_winners'].filter((k) => !(charts[k]?.items?.length));
              if (!empty.length) return null;
              return (
                <div className="p-4 rounded-2xl bg-amber-500/10 border border-amber-500/30 text-xs text-amber-200">
                  Chưa có dữ liệu cho: {empty.map((k) => charts[k]?.title || k).join(', ')}. Bộ dữ liệu mẫu {rankings?.total_catalog} phim
                  chưa có doanh thu, điểm chuyên gia và giải Oscar. Nạp bộ 999 phim (MovieLens + TMDB) và chạy
                  <code className="mx-1">data/fetch_revenue_data.py</code>, <code className="mx-1">data/fetch_critic_scores.py</code> để các bảng này hiện ra.
                </div>
              );
            })()}

            <RankingRow chart={charts.trending} variant="trending" onSelectMovie={(mid) => { setDetailMovieId(mid); setDetailRecContext(null); }} />
            <RankingRow chart={charts.box_office} variant="box_office" onSelectMovie={(mid) => { setDetailMovieId(mid); setDetailRecContext(null); }} />
            <RankingRow chart={charts.critics_choice} variant="critics_choice" onSelectMovie={(mid) => { setDetailMovieId(mid); setDetailRecContext(null); }} />
            <RankingRow chart={charts.top_rated} variant="top_rated" onSelectMovie={(mid) => { setDetailMovieId(mid); setDetailRecContext(null); }} />
            <RankingRow chart={charts.oscar_winners} variant="oscar_winners" onSelectMovie={(mid) => { setDetailMovieId(mid); setDetailRecContext(null); }} />
          </div>
        )}
      </main>

      <footer className="border-t border-white/10 py-6 text-center text-xs text-slate-500">
        CineMind AI · Gợi ý phim thông minh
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

      {/* Chỉ dựng khi mở: lần nào cũng bắt đầu ở mục Đăng nhập, không giữ tên và mật khẩu của người trước */}
      {showAuthModal && (
        <AuthModal
          isOpen
          onClose={() => setShowAuthModal(false)}
          demoUsers={demoUsers}
          activeUserId={activeUserId}
          onAuthSuccess={handleAuthSuccess}
        />
      )}

      {/* key theo tài khoản: đổi người dùng là khung chat mở mới, không giữ hay gửi kèm đoạn chat của người trước */}
      <ChatbotWidget
        key={activeUserId ?? 'guest'}
        isOpen={chatOpen}
        onClose={() => setChatOpen(false)}
        userId={activeUserId}
        canSave={isAuthenticated}
        onOpenMovie={(mid) => {
          setDetailMovieId(mid);
          setDetailRecContext(null);
        }}
        onProfileSynced={(signals) => {
          // Câu trả lời về muộn của tài khoản cũ thì bỏ qua
          if (activeUserId !== activeUserRef.current) return;
          loadRecommendations(activeUserId, recCount);
          setLearningRefreshKey((k) => k + 1);
          const parts = [];
          if (signals?.included_genres?.length) parts.push(`thích ${signals.included_genres.join(', ')}`);
          if (signals?.excluded_genres?.length) parts.push(`tránh ${signals.excluded_genres.join(', ')}`);
          if (signals?.moods?.length) parts.push(`tâm trạng ${signals.moods.join(', ')}`);
          showToast(
            parts.length
              ? `🔄 Đã hiểu bạn ${parts.join(', ')}. Trang chủ đã đổi phim theo!`
              : '🔄 Trang chủ đã đổi phim theo câu bạn vừa hỏi!'
          );
        }}
      />

      {toast && (
        <div
          className={`fixed bottom-6 left-1/2 -translate-x-1/2 z-[60] px-5 py-3 rounded-2xl text-white text-xs sm:text-sm font-bold shadow-2xl ${
            toastError ? 'bg-rose-700' : 'bg-emerald-600'
          }`}
        >
          {toastError ? '⚠ ' : '✓ '}{toast}
        </div>
      )}
    </div>
  );
}
