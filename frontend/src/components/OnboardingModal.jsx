import React, { useState } from 'react';
import { X, Sparkles, Check, RotateCcw, ArrowRight, ArrowLeft, ShieldBan, SkipForward } from 'lucide-react';
import { api } from '../api/client';
import PosterImage from './PosterImage';

const MOOD_CARDS = [
  { id: 'chữa lành', title: 'Chữa lành & Bình yên', desc: 'Nhẹ nhàng, ấm áp, xả stress cuối ngày', emoji: '🌿' },
  { id: 'hack não', title: 'Hack não & Plot Twist', desc: 'Đấu trí, bất ngờ, suy luận cực cuốn', emoji: '🧠' },
  { id: 'mãn nhãn', title: 'Hành động & Bom tấn', desc: 'Kỹ xảo hoành tráng, nhịp phim dồn dập', emoji: '🔥' },
  { id: 'vui vẻ', title: 'Hài hước & Giải trí', desc: 'Cười sảng khoái, dễ xem cùng bạn bè', emoji: '😄' },
  { id: 'cảm động', title: 'Cảm động & Nhân văn', desc: 'Chạm đến trái tim, tình cảm gia đình', emoji: '💛' },
  { id: 'lãng mạn', title: 'Lãng mạn & Thanh xuân', desc: 'Tình yêu đẹp, sâu lắng, giàu cảm xúc', emoji: '🌹' },
  { id: 'rùng rợn', title: 'Kinh dị & Bí ẩn', desc: 'Hồi hộp, rùng rợn, kích thích cảm giác mạnh', emoji: '👻' },
  { id: 'truyền cảm hứng', title: 'Truyền cảm hứng', desc: 'Tiếp thêm động lực sống và ước mơ', emoji: '✨' },
];

export default function OnboardingModal({
  userId,
  userName,
  isNewUser,
  genres,
  movies,
  onClose,
  onSaved,
}) {
  const [step, setStep] = useState(1);
  const [selectedMoods, setSelectedMoods] = useState([]);
  const [selectedGenres, setSelectedGenres] = useState([]);
  const [excludedGenres, setExcludedGenres] = useState([]);
  const [selectedMovies, setSelectedMovies] = useState([]);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');

  const toggleItem = (list, setter, val) => {
    setter(list.includes(val) ? list.filter((x) => x !== val) : [...list, val]);
  };

  const handleFinish = async () => {
    setSaving(true);
    setError('');
    try {
      const res = await api.saveOnboarding(userId, {
        preferredGenres: selectedGenres,
        preferredMoods: selectedMoods,
        excludedGenres,
        likedMovieIds: selectedMovies,
        skipped: false,
      });
      onSaved(res.user, res.message);
      onClose();
    } catch (err) {
      setError(`Chưa lưu được khảo sát: ${err.message}. Thử tải lại trang hoặc đăng nhập lại.`);
    } finally {
      setSaving(false);
    }
  };

  // Bỏ qua / đóng: luôn đóng được hộp thoại, kể cả khi máy chủ lỗi
  const handleSkip = async () => {
    setSaving(true);
    try {
      const res = await api.saveOnboarding(userId, { skipped: true });
      onSaved(res.user, res.message);
    } catch {
      // không chặn người dùng: lỗi đã hiện bằng thông báo đỏ
    } finally {
      setSaving(false);
      onClose();
    }
  };

  const handleReset = async () => {
    setSaving(true);
    setError('');
    try {
      const res = await api.resetUser(userId);
      onSaved(res.user, res.message);
      onClose();
    } catch (err) {
      setError(`Chưa reset được: ${err.message}`);
    } finally {
      setSaving(false);
    }
  };

  const hasAnySelection =
    selectedMoods.length > 0 ||
    selectedGenres.length > 0 ||
    excludedGenres.length > 0 ||
    selectedMovies.length > 0;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/85 backdrop-blur-md">
      <div className="w-full max-w-3xl max-h-[90vh] overflow-y-auto rounded-3xl bg-[#11131e] border border-white/15 p-6 sm:p-8 space-y-6 shadow-2xl">
        {/* Header */}
        <div className="flex items-start justify-between gap-4">
          <div>
            <div className="flex items-center gap-2 mb-2">
              <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-amber-500/15 border border-amber-500/30 text-amber-300 text-xs font-bold">
                <Sparkles className="w-3.5 h-3.5" /> Khảo sát Gu Phim (Cold-Start AI)
              </span>
              <span className="text-xs font-bold text-slate-400">Bước {step} / 4</span>
            </div>
            <h2 className="text-xl sm:text-2xl font-extrabold text-white">
              Chào {userName}! Hãy giúp AI hiểu gu xem phim của bạn
            </h2>
            <p className="text-xs text-slate-400 mt-1">
              {isNewUser
                ? 'Bạn là người dùng mới chưa có lịch sử xem. Trả lời nhanh để AI gợi ý ngay ≥ 12 phim chuẩn gu — hoặc bấm Bỏ qua nếu bạn muốn tự khám phá.'
                : 'Cập nhật lại sở thích ban đầu của bạn bất cứ lúc nào.'}
            </p>
          </div>
          <button
            onClick={handleSkip}
            disabled={saving}
            className="p-2 rounded-full bg-white/5 hover:bg-white/15 text-slate-300"
            title="Đóng / Bỏ qua"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Progress Bar */}
        <div className="grid grid-cols-4 gap-2">
          {[1, 2, 3, 4].map((s) => (
            <div
              key={s}
              className={`h-1.5 rounded-full transition-all ${
                s <= step ? 'bg-gradient-to-r from-rose-500 to-violet-500' : 'bg-white/10'
              }`}
            />
          ))}
        </div>

        {/* Step 1: Mood Question */}
        {step === 1 && (
          <div className="space-y-3">
            <h3 className="text-base font-bold text-white">
              Câu 1: Bạn thường thích cảm giác nào khi xem phim?
            </h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              {MOOD_CARDS.map((m) => {
                const active = selectedMoods.includes(m.id);
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => toggleItem(selectedMoods, setSelectedMoods, m.id)}
                    className={`p-3.5 rounded-2xl border text-left transition flex items-start gap-3 ${
                      active
                        ? 'bg-rose-600/20 border-rose-500 text-white shadow-md shadow-rose-600/15'
                        : 'bg-white/[0.03] border-white/10 text-slate-200 hover:bg-white/[0.07]'
                    }`}
                  >
                    <span className="text-2xl leading-none">{m.emoji}</span>
                    <div className="flex-1">
                      <div className="text-sm font-bold flex items-center justify-between">
                        {m.title}
                        {active && <Check className="w-4 h-4 text-rose-400" />}
                      </div>
                      <div className="text-[11px] text-slate-400 mt-0.5">{m.desc}</div>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* Step 2: Favorite Genres */}
        {step === 2 && (
          <div className="space-y-3">
            <h3 className="text-base font-bold text-white">
              Câu 2: Những thể loại phim bạn yêu thích nhất? ({selectedGenres.length} đã chọn)
            </h3>
            {genres.length === 0 && (
              <p className="text-xs text-amber-300">Chưa tải được danh sách thể loại, hãy kiểm tra backend đang chạy.</p>
            )}
            <div className="flex flex-wrap gap-2">
              {genres.map((g) => {
                const active = selectedGenres.includes(g);
                return (
                  <button
                    key={g}
                    type="button"
                    onClick={() => {
                      toggleItem(selectedGenres, setSelectedGenres, g);
                      if (excludedGenres.includes(g)) {
                        setExcludedGenres(excludedGenres.filter((x) => x !== g));
                      }
                    }}
                    className={`px-4 py-2 rounded-full text-xs sm:text-sm font-semibold border transition ${
                      active
                        ? 'bg-rose-600 border-rose-500 text-white shadow-md shadow-rose-600/25'
                        : 'bg-white/5 border-white/10 text-slate-300 hover:bg-white/10'
                    }`}
                  >
                    {active && <Check className="w-3.5 h-3.5 inline mr-1" />}
                    {g}
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* Step 3: Excluded Genres (Negative Preferences) */}
        {step === 3 && (
          <div className="space-y-3">
            <h3 className="text-base font-bold text-white flex items-center gap-2">
              <ShieldBan className="w-5 h-5 text-rose-400" />
              Câu 3: Có thể loại nào bạn KHÔNG muốn được đề xuất không?
            </h3>
            <p className="text-xs text-slate-400">
              Hệ thống sẽ tự động loại bỏ hoàn toàn các thể loại bạn chọn ở đây (không bắt buộc — nếu xem được tất cả bạn cứ bấm Tiếp theo).
            </p>
            <div className="flex flex-wrap gap-2">
              {genres.map((g) => {
                const blocked = excludedGenres.includes(g);
                return (
                  <button
                    key={g}
                    type="button"
                    onClick={() => {
                      toggleItem(excludedGenres, setExcludedGenres, g);
                      if (selectedGenres.includes(g)) {
                        setSelectedGenres(selectedGenres.filter((x) => x !== g));
                      }
                    }}
                    className={`px-4 py-2 rounded-full text-xs sm:text-sm font-semibold border transition ${
                      blocked
                        ? 'bg-rose-700/80 border-rose-400 text-white'
                        : 'bg-white/5 border-white/10 text-slate-300 hover:bg-white/10'
                    }`}
                  >
                    {blocked ? `🚫 Tránh ${g}` : g}
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* Step 4: Pick 2-5 Liked Movies */}
        {step === 4 && (
          <div className="space-y-3">
            <h3 className="text-base font-bold text-white">
              Câu 4: Chọn 2–5 bộ phim bạn từng xem và yêu thích ({selectedMovies.length} đã chọn)
            </h3>
            <p className="text-xs text-slate-400">
              AI sẽ dùng vector ngữ nghĩa & lọc cộng tác từ những phim này để gợi ý ngay các tác phẩm cùng gu!
            </p>
            <div className="grid grid-cols-3 sm:grid-cols-4 md:grid-cols-6 gap-2.5 max-h-72 overflow-y-auto pr-1">
              {movies.slice(0, 30).map((m) => {
                const active = selectedMovies.includes(m.id);
                return (
                  <div
                    key={m.id}
                    onClick={() => toggleItem(selectedMovies, setSelectedMovies, m.id)}
                    className={`relative rounded-xl overflow-hidden cursor-pointer border-2 transition ${
                      active ? 'border-rose-500 scale-[0.97]' : 'border-transparent hover:border-white/25'
                    }`}
                  >
                    <div className="aspect-[2/3]">
                      <PosterImage movie={m} />
                    </div>
                    <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/90 to-transparent p-1.5">
                      <div className="text-[10px] font-bold text-white line-clamp-1">{m.title_vi}</div>
                    </div>
                    {active && (
                      <div className="absolute inset-0 bg-rose-600/35 flex items-center justify-center">
                        <div className="w-7 h-7 rounded-full bg-rose-600 text-white flex items-center justify-center shadow-lg">
                          <Check className="w-4 h-4" />
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {error && (
          <div className="px-4 py-3 rounded-xl bg-rose-600/15 border border-rose-500/40 text-rose-200 text-xs font-semibold">
            {error}
          </div>
        )}

        {/* Footer Controls */}
        <div className="flex flex-wrap items-center justify-between gap-3 pt-4 border-t border-white/10">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleSkip}
              disabled={saving}
              className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 text-xs font-bold text-slate-300 hover:text-white transition"
            >
              <SkipForward className="w-3.5 h-3.5" />
              Bỏ qua khảo sát
            </button>

            {!isNewUser && (
              <button
                type="button"
                onClick={handleReset}
                disabled={saving}
                className="inline-flex items-center gap-1.5 px-3 py-2.5 rounded-xl bg-white/5 hover:bg-rose-500/15 border border-white/10 text-xs font-semibold text-slate-400 hover:text-rose-300 transition"
                title="Đưa tài khoản này về 0 tương tác để test lại Cold-Start"
              >
                <RotateCcw className="w-3.5 h-3.5" /> Reset Cold-Start
              </button>
            )}
          </div>

          <div className="flex items-center gap-2">
            {step > 1 && (
              <button
                type="button"
                onClick={() => setStep((s) => s - 1)}
                className="inline-flex items-center gap-1 px-4 py-2.5 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 text-xs font-bold text-slate-200 transition"
              >
                <ArrowLeft className="w-3.5 h-3.5" /> Quay lại
              </button>
            )}

            {step < 4 ? (
              <button
                type="button"
                onClick={() => setStep((s) => s + 1)}
                className="inline-flex items-center gap-1.5 px-5 py-2.5 rounded-xl bg-rose-600 hover:bg-rose-500 text-xs sm:text-sm font-bold text-white shadow-lg shadow-rose-600/25 transition"
              >
                Tiếp theo <ArrowRight className="w-4 h-4" />
              </button>
            ) : (
              <button
                type="button"
                onClick={hasAnySelection ? handleFinish : handleSkip}
                disabled={saving}
                className="px-6 py-2.5 rounded-xl bg-gradient-to-r from-rose-600 to-violet-600 hover:from-rose-500 hover:to-violet-500 disabled:opacity-50 text-xs sm:text-sm font-bold text-white shadow-lg shadow-rose-600/25 transition"
              >
                {saving ? 'Đang cập nhật ML...' : 'Hoàn tất & Xem đề xuất AI'}
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
