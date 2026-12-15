import React, { useEffect, useState } from 'react';
import { BrainCircuit, Clock, Compass, Activity, ChevronDown, ChevronUp, TrendingDown, TrendingUp } from 'lucide-react';
import { api } from '../api/client';

export default function LearningStatusBar({ userId, telemetry, refreshKey }) {
  const [expanded, setExpanded] = useState(false);
  const [profile, setProfile] = useState(null);

  useEffect(() => {
    if (!userId) return;
    api.getLearningProfile(userId).then(setProfile).catch(() => {});
  }, [userId, refreshKey]);

  const timeCtx = telemetry?.time_context || profile?.time_context;
  const maturity = telemetry?.profile_maturity_pct ?? profile?.maturity_pct ?? 0;
  const implicitCount = telemetry?.implicit_events_count ?? profile?.implicit_events_count ?? 0;
  const bounceCount = telemetry?.review_bounce_count ?? profile?.review_bounce_count ?? 0;
  const explorationSlots = telemetry?.exploration_slots ?? 2;
  const drift = telemetry?.concept_drift;
  const seq = telemetry?.sequential_transition;
  const nextSeqGenre = seq?.next_genre_probs ? Object.keys(seq.next_genre_probs)[0] : null;

  return (
    <div className="rounded-2xl bg-gradient-to-r from-violet-950/40 via-[#121524] to-emerald-950/30 border border-violet-500/25 p-3.5 sm:p-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2.5 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-violet-500/20 border border-violet-400/35 text-violet-200 font-bold">
            <BrainCircuit className="w-3.5 h-3.5" />
            AI Tự học Theo Thời gian
          </span>

          {timeCtx && (
            <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-white/5 border border-white/10 text-slate-200">
              <Clock className="w-3 h-3 text-amber-400" />
              {timeCtx.emoji} {timeCtx.label_vi}
            </span>
          )}

          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 font-semibold">
            Độ hiểu gu: {maturity}%
          </span>

          <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-sky-500/15 border border-sky-500/30 text-sky-300">
            <Activity className="w-3 h-3" /> {implicitCount} hành vi ngầm
          </span>

          {bounceCount > 0 && (
            <span
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-rose-500/15 border border-rose-500/30 text-rose-300 font-semibold"
              title="Số lần bạn mở xem review phim rồi bấm X bỏ qua không chọn -> AI tự giảm ưu tiên gu tương tự"
            >
              <TrendingDown className="w-3 h-3" /> {bounceCount} lần bỏ qua sau review
            </span>
          )}

          <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-fuchsia-500/15 border border-fuchsia-500/30 text-fuchsia-300">
            <Compass className="w-3 h-3" /> {explorationSlots} slot Bandit khám phá
          </span>

          {drift && (
            <span
              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full border font-semibold ${
                drift.drift_detected
                  ? 'bg-amber-500/20 border-amber-400/50 text-amber-200 animate-pulse'
                  : 'bg-white/5 border-white/10 text-slate-300'
              }`}
              title={drift.message}
            >
              {drift.drift_detected
                ? `⚡ Đổi gu → ${drift.shifted_to_genres?.join(', ')} (Drift ${drift.drift_score})`
                : `🌊 Gu ổn định (Drift ${drift.drift_score})`}
            </span>
          )}

          {nextSeqGenre && (
            <span
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-teal-500/15 border border-teal-500/30 text-teal-200"
              title={`Chuỗi hành vi: sau '${seq.last_movie_title}', xác suất cao chuyển sang ${nextSeqGenre}`}
            >
              🔁 Tiếp theo: {nextSeqGenre}
            </span>
          )}
        </div>

        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="inline-flex items-center gap-1 text-[11px] font-bold text-violet-300 hover:text-white transition"
        >
          {expanded ? 'Ẩn nhật ký tự học' : 'Xem AI đang học gì'}
          {expanded ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        </button>
      </div>

      {expanded && profile && (
        <div className="pt-3 border-t border-white/10 grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
          {/* Recent Implicit & Explicit Events */}
          <div className="space-y-2">
            <div className="font-bold text-slate-200 flex items-center justify-between">
              <span>Nhật ký hành vi gần nhất (Short-Term & Time-Decay)</span>
              <span className="text-[10px] text-slate-400">
                Retrain tự động: {profile.pending_for_retrain}/{profile.retrain_threshold}
              </span>
            </div>
            {profile.recent_events?.length > 0 ? (
              <div className="space-y-1.5 max-h-40 overflow-y-auto pr-1">
                {profile.recent_events.slice(0, 8).map((ev) => {
                  const isNeg = ev.weight < 0;
                  return (
                    <div
                      key={ev.id}
                      className="flex items-center justify-between gap-2 p-2 rounded-xl bg-black/30 border border-white/5"
                    >
                      <div className="min-w-0">
                        <div className="font-semibold text-white truncate">{ev.title_vi || `Phim #${ev.movie_id}`}</div>
                        <div className="text-[10px] text-slate-400">{ev.label_vi}</div>
                      </div>
                      <span
                        className={`px-2 py-0.5 rounded-md font-mono font-bold text-[11px] shrink-0 ${
                          isNeg ? 'bg-rose-500/20 text-rose-300' : 'bg-emerald-500/20 text-emerald-300'
                        }`}
                      >
                        {ev.weight > 0 ? `+${ev.weight.toFixed(2)}` : ev.weight.toFixed(2)}
                      </span>
                    </div>
                  );
                })}
              </div>
            ) : (
              <p className="text-slate-400 text-[11px]">
                Hãy bấm xem một bộ phim, xem AI Review rồi bấm X đóng ra (hoặc chấm sao) để thấy AI tự ghi nhận tín hiệu học ngầm tại đây!
              </p>
            )}
          </div>

          {/* Thompson Sampling Bandit Beta Arms */}
          <div className="space-y-2">
            <div className="font-bold text-slate-200 flex items-center gap-1.5">
              <TrendingUp className="w-3.5 h-3.5 text-emerald-400" />
              Thompson Sampling Bandit — Beta(α, β) theo Thể loại
            </div>
            {profile.bandit_arms?.length > 0 ? (
              <div className="space-y-1.5 max-h-40 overflow-y-auto pr-1">
                {profile.bandit_arms.slice(0, 6).map((arm) => (
                  <div key={arm.genre} className="space-y-0.5">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-slate-200 font-medium">{arm.genre}</span>
                      <span className="font-mono text-slate-400">
                        α={arm.alpha} · β={arm.beta} ({arm.win_rate_pct}%)
                      </span>
                    </div>
                    <div className="h-1.5 rounded-full bg-white/10 overflow-hidden">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-violet-500 to-emerald-400"
                        style={{ width: `${Math.max(8, arm.win_rate_pct)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-slate-400 text-[11px]">
                Mỗi thể loại khởi tạo đều ở Beta(1, 1). Sau vài lượt xem/bỏ qua, Bandit sẽ tự điều chỉnh tỷ lệ Khai thác & Khám phá!
              </p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
