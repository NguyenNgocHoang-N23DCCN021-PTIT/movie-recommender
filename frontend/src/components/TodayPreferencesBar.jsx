import React, { useEffect, useState } from 'react';
import {
  SlidersHorizontal,
  ShieldBan,
  Sparkles,
  RotateCcw,
  Send,
  ChevronDown,
  ChevronUp,
  Clock,
} from 'lucide-react';
import { api } from '../api/client';

const QUICK_MOODS = [
  { id: 'chữa lành', label: '🌿 Chữa lành' },
  { id: 'nhẹ nhàng', label: '☁️ Nhẹ nhàng' },
  { id: 'vui vẻ', label: '😄 Vui vẻ' },
  { id: 'hack não', label: '🧠 Hack não' },
  { id: 'cảm động', label: '💛 Cảm động' },
  { id: 'lãng mạn', label: '🌹 Lãng mạn' },
  { id: 'kịch tính', label: '⚡ Kịch tính' },
  { id: 'mãn nhãn', label: '🔥 Mãn nhãn' },
];

const QUICK_EXCLUDE_GENRES = [
  'Kinh dị',
  'Hành động',
  'Giật gân',
  'Hình sự',
  'Lịch sử',
  'Hoạt hình',
  'Lãng mạn',
  'Khoa học viễn tưởng',
  'Tâm lý',
];

const SAMPLE_RULES = [
  'Không được đề xuất phim kinh dị cho tôi hôm nay',
  'Hôm nay tránh phim kinh dị và hành động, muốn xem phim chữa lành',
  'Tối nay không xem hoạt hình, ưu tiên phim hack não',
];

export default function TodayPreferencesBar({
  userId,
  user,
  activeConstraints,
  onUpdated,
}) {
  const [expanded, setExpanded] = useState(false);
  const [excludedGenres, setExcludedGenres] = useState(user?.excluded_genres || []);
  const [todayMoods, setTodayMoods] = useState(user?.today_moods || []);
  const [onlyToday, setOnlyToday] = useState(true);
  const [ruleInput, setRuleInput] = useState('');
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    setExcludedGenres(user?.excluded_genres || []);
    setTodayMoods(user?.today_moods || []);
  }, [user?.id, user?.excluded_genres, user?.today_moods]);

  const applyManual = async (nextExcluded, nextMoods, nextOnlyToday = onlyToday) => {
    setExcludedGenres(nextExcluded);
    setTodayMoods(nextMoods);
    setSaving(true);
    try {
      const res = await api.saveConstraints(userId, {
        excludedGenres: nextExcluded,
        todayMoods: nextMoods,
        onlyToday: nextOnlyToday,
        ruleText: '',
      });
      onUpdated(res.user, 'Đã cập nhật bộ lọc đề xuất hôm nay!');
    } catch {
      // lỗi đã hiện bằng thông báo đỏ
    } finally {
      setSaving(false);
    }
  };

  const toggleExcluded = (genre) => {
    const next = excludedGenres.includes(genre)
      ? excludedGenres.filter((g) => g !== genre)
      : [...excludedGenres, genre];
    applyManual(next, todayMoods);
  };

  const toggleMood = (mood) => {
    const next = todayMoods.includes(mood)
      ? todayMoods.filter((m) => m !== mood)
      : [...todayMoods, mood];
    applyManual(excludedGenres, next);
  };

  const handleNaturalRule = async (e, presetText = null) => {
    if (e) e.preventDefault();
    const text = (presetText || ruleInput).trim();
    if (!text) return;
    setRuleInput(text);
    setSaving(true);
    try {
      const res = await api.applyNaturalConstraint(userId, text);
      setExcludedGenres(res.user?.excluded_genres || []);
      setTodayMoods(res.user?.today_moods || []);
      onUpdated(res.user, res.message);
      setRuleInput('');
    } catch {
      // lỗi đã hiện bằng thông báo đỏ
    } finally {
      setSaving(false);
    }
  };

  const handleReset = async () => {
    setSaving(true);
    try {
      const res = await api.clearConstraints(userId);
      setExcludedGenres([]);
      setTodayMoods([]);
      setRuleInput('');
      onUpdated(res.user, res.message);
    } catch {
      // lỗi đã hiện bằng thông báo đỏ
    } finally {
      setSaving(false);
    }
  };

  const hasActive =
    excludedGenres.length > 0 ||
    todayMoods.length > 0 ||
    (activeConstraints?.dismissed_count || 0) > 0;

  return (
    <div className="glass-panel rounded-2xl p-4 sm:p-5 border border-white/10 space-y-3.5">
      {/* Compact Header Row */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 flex-wrap">
          <div className="w-8 h-8 rounded-xl bg-rose-500/15 border border-rose-500/30 flex items-center justify-center shrink-0">
            <SlidersHorizontal className="w-4 h-4 text-rose-400" />
          </div>
          <div>
            <div className="text-sm font-bold text-white flex items-center gap-2">
              Điều chỉnh Đề xuất Hôm nay
              {saving && <span className="text-[11px] text-amber-300 font-normal">Đang cập nhật AI...</span>}
            </div>
            <div className="text-[11px] text-slate-400">
              Dành cho người dùng thay đổi khẩu vị tức thời (VD: không đề xuất phim kinh dị hôm nay, chỉ muốn phim chữa lành...)
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2">
          {hasActive && (
            <button
              onClick={handleReset}
              disabled={saving}
              className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 text-xs font-semibold text-slate-300 transition"
            >
              <RotateCcw className="w-3.5 h-3.5" /> Đặt lại
            </button>
          )}
          <button
            onClick={() => setExpanded((e) => !e)}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-rose-600/20 hover:bg-rose-600/30 border border-rose-500/40 text-xs font-bold text-rose-200 transition"
          >
            {expanded ? 'Thu gọn' : 'Tùy chỉnh nhanh'}
            {expanded ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
          </button>
        </div>
      </div>

      {/* Active Constraint Pills Summary */}
      {hasActive && (
        <div className="flex flex-wrap items-center gap-2 text-xs pt-1">
          {excludedGenres.map((g) => (
            <button
              key={g}
              onClick={() => toggleExcluded(g)}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-rose-500/20 border border-rose-500/40 text-rose-200 font-semibold hover:bg-rose-500/30 transition"
              title="Bấm để bỏ chặn thể loại này"
            >
              <ShieldBan className="w-3 h-3" /> Chặn: {g} ✕
            </button>
          ))}
          {todayMoods.map((m) => (
            <button
              key={m}
              onClick={() => toggleMood(m)}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-emerald-500/20 border border-emerald-500/40 text-emerald-200 font-semibold hover:bg-emerald-500/30 transition"
              title="Bấm để bỏ ưu tiên tâm trạng này"
            >
              <Sparkles className="w-3 h-3" /> Ưu tiên: {m} ✕
            </button>
          ))}
          {user?.excluded_until && (
            <span className="inline-flex items-center gap-1 text-[11px] text-amber-300">
              <Clock className="w-3 h-3" /> Áp dụng hôm nay ({user.excluded_until})
            </span>
          )}
          {(activeConstraints?.filtered_out_movies || 0) > 0 && (
            <span className="text-[11px] text-slate-400 ml-auto">
              Đã lọc bỏ <strong className="text-rose-400">{activeConstraints.filtered_out_movies}</strong> phim không phù hợp
            </span>
          )}
        </div>
      )}

      {/* Natural Language Quick Rule Input (always visible for instant demo!) */}
      <form onSubmit={(e) => handleNaturalRule(e)} className="flex flex-col sm:flex-row gap-2">
        <input
          type="text"
          value={ruleInput}
          onChange={(e) => setRuleInput(e.target.value)}
          placeholder='Gõ yêu cầu tiếng Việt... VD: "Không được đề xuất phim kinh dị cho tôi hôm nay"'
          className="flex-1 px-4 py-2.5 rounded-xl bg-[#090a0f] border border-white/15 text-xs sm:text-sm text-white placeholder:text-slate-500 focus:outline-none focus:border-rose-500"
        />
        <button
          type="submit"
          disabled={saving || !ruleInput.trim()}
          className="px-4 py-2.5 rounded-xl bg-rose-600 hover:bg-rose-500 disabled:opacity-50 text-xs font-bold text-white inline-flex items-center justify-center gap-1.5 transition shrink-0"
        >
          <Send className="w-3.5 h-3.5" /> Áp dụng ngay
        </button>
      </form>

      {/* Quick sample rule buttons */}
      <div className="flex flex-wrap gap-1.5">
        {SAMPLE_RULES.map((r) => (
          <button
            key={r}
            type="button"
            disabled={saving}
            onClick={() => handleNaturalRule(null, r)}
            className="text-[11px] px-2.5 py-1 rounded-full bg-white/5 hover:bg-white/10 border border-white/10 text-slate-300 hover:text-white transition"
          >
            “{r}”
          </button>
        ))}
      </div>

      {/* Expanded Manual Toggle Chips */}
      {expanded && (
        <div className="pt-3 border-t border-white/10 space-y-4">
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-rose-300 flex items-center gap-1.5">
                <ShieldBan className="w-3.5 h-3.5" /> Không đề xuất các thể loại này:
              </span>
              <label className="inline-flex items-center gap-1.5 text-[11px] text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={onlyToday}
                  onChange={(e) => {
                    setOnlyToday(e.target.checked);
                    if (excludedGenres.length || todayMoods.length) {
                      applyManual(excludedGenres, todayMoods, e.target.checked);
                    }
                  }}
                  className="accent-rose-500"
                />
                Chỉ áp dụng hôm nay
              </label>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {QUICK_EXCLUDE_GENRES.map((g) => {
                const blocked = excludedGenres.includes(g);
                return (
                  <button
                    key={g}
                    type="button"
                    disabled={saving}
                    onClick={() => toggleExcluded(g)}
                    className={`px-3 py-1.5 rounded-full text-xs font-semibold border transition ${
                      blocked
                        ? 'bg-rose-600 border-rose-500 text-white'
                        : 'bg-white/5 border-white/10 text-slate-300 hover:bg-white/10'
                    }`}
                  >
                    {blocked ? `🚫 Không ${g}` : g}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="space-y-2">
            <div className="text-xs font-bold text-emerald-300 flex items-center gap-1.5">
              <Sparkles className="w-3.5 h-3.5" /> Ưu tiên tâm trạng hôm nay:
            </div>
            <div className="flex flex-wrap gap-1.5">
              {QUICK_MOODS.map((m) => {
                const active = todayMoods.includes(m.id);
                return (
                  <button
                    key={m.id}
                    type="button"
                    disabled={saving}
                    onClick={() => toggleMood(m.id)}
                    className={`px-3 py-1.5 rounded-full text-xs font-semibold border transition ${
                      active
                        ? 'bg-emerald-600 border-emerald-500 text-white'
                        : 'bg-white/5 border-white/10 text-slate-300 hover:bg-white/10'
                    }`}
                  >
                    {m.label}
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
