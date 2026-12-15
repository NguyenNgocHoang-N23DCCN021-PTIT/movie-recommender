import React, { useEffect, useState } from 'react';
import {
  FlaskConical,
  RefreshCw,
  Cpu,
  BarChart3,
  MessageSquareHeart,
  Sparkles,
  CheckCircle2,
  ShieldAlert,
  GitBranch,
  Zap,
  Bot,
  Network,
} from 'lucide-react';
import { api } from '../api/client';

export default function AnalyticsDashboard({ userId = 1 }) {
  const [benchmark, setBenchmark] = useState(null);
  const [loading, setLoading] = useState(true);
  const [growth, setGrowth] = useState(null);

  const [mlops, setMlops] = useState({ versions: [], pending_new_interactions: 0, auto_retrain_threshold: 10 });
  const [retraining, setRetraining] = useState(false);
  const [retrainMsg, setRetrainMsg] = useState('');
  const [sentBenchmark, setSentBenchmark] = useState(null);

  // Sandbox kiểm thử Model 1 trực tiếp
  const [sentInput, setSentInput] = useState(
    'Phim quá xuất sắc, kịch bản hack não cực kỳ cuốn hút nhưng đoạn cuối hơi buồn!'
  );
  const [sentResult, setSentResult] = useState(null);
  const [sentLoading, setSentLoading] = useState(false);

  const [parseInput, setParseInput] = useState(
    'Tối nay mưa buồn muốn xem phim chữa lành, nhẹ nhàng của Nhật Bản, không kinh dị'
  );
  const [parseResult, setParseResult] = useState(null);

  const loadBenchmark = (refresh = false) => {
    setLoading(true);
    api
      .getBenchmark(refresh)
      .then(setBenchmark)
      .finally(() => setLoading(false));
  };

  const loadModelVersions = () => {
    api.getModelVersions().then(setMlops).catch(() => {});
  };

  const handleChampionChallenger = async () => {
    setRetraining(true);
    setRetrainMsg('');
    try {
      const res = await api.retrainChampionChallenger();
      setMlops((prev) => ({
        ...prev,
        versions: res.versions || prev.versions,
        pending_new_interactions: res.pending_new_interactions ?? 0,
      }));
      setRetrainMsg(
        res.promoted
          ? `✅ Đã promote ${res.version.version_tag} cho Model 2 (NDCG@10: ${(res.challenger_ndcg * 100).toFixed(2)}%)!`
          : `⚠️ Giữ nguyên Champion cũ (${res.version.notes})`
      );
      loadBenchmark(false);
    } finally {
      setRetraining(false);
    }
  };

  useEffect(() => {
    loadBenchmark(false);
    loadModelVersions();
    api.getSentimentBenchmark().then(setSentBenchmark).catch(() => {});
    api.getIntelligenceGrowth(userId).then(setGrowth).catch(() => {});
    api.testNlpParse(parseInput).then(setParseResult);
  }, [userId]);

  const handleRunSentiment = async (e) => {
    e.preventDefault();
    if (!sentInput.trim()) return;
    setSentLoading(true);
    try {
      const res = await api.testSentiment(sentInput);
      setSentResult(res);
    } finally {
      setSentLoading(false);
    }
  };

  const handleRunParse = async (e) => {
    e.preventDefault();
    if (!parseInput.trim()) return;
    const res = await api.testNlpParse(parseInput);
    setParseResult(res);
  };

  const models = benchmark?.models || [];
  const maxNdcg = Math.max(...models.map((m) => m.ndcg_at_k), 0.1);
  const maxPrec = Math.max(...models.map((m) => m.precision_at_k), 0.1);

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-violet-500/15 border border-violet-500/30 text-violet-300 text-xs font-bold mb-2">
            <FlaskConical className="w-3.5 h-3.5" /> Phòng Lab Đánh giá Kiến trúc 2 Mô hình
          </span>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-white">
            Đánh giá Model 1 (NLP &amp; Chatbot) &amp; Model 2 (Multi-Behavior RecSys)
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Toàn bộ hệ thống vận hành khép kín bằng đúng 2 mô hình chủ lực đồng bộ tức thời theo phiên.
          </p>
        </div>
        <button
          onClick={() => loadBenchmark(true)}
          disabled={loading}
          className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-violet-600 hover:bg-violet-500 disabled:opacity-50 text-sm font-bold text-white shadow-lg shadow-violet-600/25 transition shrink-0"
        >
          <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin' : ''}`} />
          Đánh giá lại Model 2
        </button>
      </div>

      {/* 2-Model Architecture Overview Cards */}
      {benchmark?.active_engines && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="glass-panel rounded-2xl p-5 border border-violet-500/30 space-y-2">
            <div className="text-xs uppercase tracking-wider text-violet-300 font-extrabold flex items-center gap-2">
              <Bot className="w-4 h-4" />
              MODEL 1 — NLP Tiếng Việt &amp; Chatbot (Multi-Task Qwen2.5-3B)
            </div>
            <div className="text-sm font-bold text-white">{benchmark.active_engines.model_1_nlp_chatbot}</div>
            <p className="text-xs text-slate-400 leading-relaxed">
              Giao tiếp tư vấn (chủ động hỏi khi user nói chung chung), phân loại cảm xúc bình luận (UIT-VSFC: NEG/NEU/POS), viết AI Review 2 góc nhìn và trích xuất gu phim đồng bộ tức thời sang Model 2.
            </p>
          </div>

          <div className="glass-panel rounded-2xl p-5 border border-rose-500/30 space-y-2">
            <div className="text-xs uppercase tracking-wider text-rose-300 font-extrabold flex items-center gap-2">
              <Network className="w-4 h-4" />
              MODEL 2 — Hệ Gợi Ý Đa Hành Vi (Multi-Behavior LightGCN)
            </div>
            <div className="text-sm font-bold text-white">{benchmark.active_engines.model_2_recsys}</div>
            <p className="text-xs text-slate-400 leading-relaxed">
              Học đồng thời từ 61.286 lượt đánh giá MovieLens + {benchmark.active_engines.behavior_events_loaded} hành vi Web/Chat/Review (`review_bounce`, `chat_like`, `review_pos`...) để gợi ý đồng nhất trên cả Trang chủ Web &amp; Hộp Chatbot.
            </p>
          </div>
        </div>
      )}

      {/* Model 2 Quantitative Evaluation (Ratings Only vs Ratings + Multi-Behavior) */}
      <div className="glass-panel rounded-3xl p-6 space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-lg font-bold text-white flex items-center gap-2">
            <BarChart3 className="w-5 h-5 text-rose-400" />
            Đánh giá Định lượng Model 2 — Multi-Behavior LightGCN (Top-{benchmark?.k || 10})
          </h2>
          {benchmark?.dataset_summary && (
            <div className="text-xs text-slate-400 flex flex-wrap gap-3">
              <span>Phim: <strong className="text-white">{benchmark.dataset_summary.num_movies}</strong></span>
              <span>Users: <strong className="text-white">{benchmark.dataset_summary.num_users}</strong></span>
              <span>Train: <strong className="text-white">{benchmark.dataset_summary.train_ratings?.toLocaleString()}</strong></span>
              <span>Test: <strong className="text-white">{benchmark.dataset_summary.test_ratings?.toLocaleString()}</strong></span>
              <span>Hành vi Web/Chat/Review: <strong className="text-emerald-300">{benchmark.dataset_summary.behavior_events_count}</strong></span>
            </div>
          )}
        </div>

        {loading ? (
          <div className="py-10 text-center text-slate-400">Đang đánh giá Model 2 (Multi-Behavior LightGCN)...</div>
        ) : (
          <>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs sm:text-sm">
                <thead>
                  <tr className="border-b border-white/10 text-slate-400 text-[11px] uppercase">
                    <th className="py-3 pr-4">Phiên bản Model 2</th>
                    <th className="py-3 px-3">Chế độ dữ liệu</th>
                    <th className="py-3 px-3 text-right">RMSE ↓</th>
                    <th className="py-3 px-3 text-right">MAE ↓</th>
                    <th className="py-3 px-3 text-right">Precision@10 ↑</th>
                    <th className="py-3 px-3 text-right">Recall@10 ↑</th>
                    <th className="py-3 px-3 text-right">NDCG@10 ↑</th>
                    <th className="py-3 pl-3 text-right">Coverage ↑</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/5">
                  {models.map((m) => {
                    const isFull = m.type === 'Model 2 (Full)';
                    return (
                      <tr
                        key={m.model}
                        className={isFull ? 'bg-rose-500/10 font-bold text-white' : 'text-slate-200 hover:bg-white/[0.03]'}
                      >
                        <td className="py-3.5 pr-4 flex items-center gap-2">
                          {isFull && <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />}
                          <span>{m.model}</span>
                        </td>
                        <td className="py-3.5 px-3">
                          <span
                            className={`text-[10px] px-2 py-0.5 rounded-full font-semibold ${
                              isFull ? 'bg-rose-500/25 text-rose-300' : 'bg-white/5 text-slate-400'
                            }`}
                          >
                            {m.type}
                          </span>
                        </td>
                        <td className="py-3.5 px-3 text-right font-mono">{m.rmse.toFixed(4)}</td>
                        <td className="py-3.5 px-3 text-right font-mono">{m.mae.toFixed(4)}</td>
                        <td className="py-3.5 px-3 text-right font-mono text-sky-300">{(m.precision_at_k * 100).toFixed(2)}%</td>
                        <td className="py-3.5 px-3 text-right font-mono text-violet-300">{(m.recall_at_k * 100).toFixed(2)}%</td>
                        <td className="py-3.5 px-3 text-right font-mono text-emerald-300">{(m.ndcg_at_k * 100).toFixed(2)}%</td>
                        <td className="py-3.5 pl-3 text-right font-mono text-amber-300">{m.coverage}%</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-6 pt-4 border-t border-white/10">
              <div className="space-y-3">
                <div className="text-xs font-bold text-slate-300 uppercase">So sánh NDCG@10 ↑</div>
                {models.map((m) => (
                  <div key={m.model} className="space-y-1">
                    <div className="flex justify-between text-xs">
                      <span className="text-slate-300">{m.model}</span>
                      <span className="font-mono font-bold text-emerald-300">{(m.ndcg_at_k * 100).toFixed(2)}%</span>
                    </div>
                    <div className="h-2.5 rounded-full bg-white/5 overflow-hidden">
                      <div
                        className={`h-full rounded-full ${
                          m.type === 'Model 2 (Full)'
                            ? 'bg-gradient-to-r from-rose-500 to-emerald-400'
                            : 'bg-violet-500/70'
                        }`}
                        style={{ width: `${Math.max(12, (m.ndcg_at_k / maxNdcg) * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>

              <div className="space-y-3">
                <div className="text-xs font-bold text-slate-300 uppercase">So sánh Precision@10 ↑</div>
                {models.map((m) => (
                  <div key={m.model} className="space-y-1">
                    <div className="flex justify-between text-xs">
                      <span className="text-slate-300">{m.model}</span>
                      <span className="font-mono font-bold text-sky-300">{(m.precision_at_k * 100).toFixed(2)}%</span>
                    </div>
                    <div className="h-2.5 rounded-full bg-white/5 overflow-hidden">
                      <div
                        className={`h-full rounded-full ${
                          m.type === 'Model 2 (Full)'
                            ? 'bg-gradient-to-r from-rose-500 to-sky-400'
                            : 'bg-sky-500/60'
                        }`}
                        style={{ width: `${Math.max(12, (m.precision_at_k / maxPrec) * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </>
        )}
      </div>

      {/* Model 1 Quantitative Evaluation (UIT-VSFC Sentiment + Confusion Matrix) */}
      {sentBenchmark?.available && (
        <div className="glass-panel rounded-3xl p-6 space-y-5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <h2 className="text-lg font-bold text-white flex items-center gap-2">
                <MessageSquareHeart className="w-5 h-5 text-emerald-400" />
                Đánh giá Định lượng Model 1 — Phân loại Cảm xúc Tiếng Việt (UIT-VSFC · 3 nhãn gốc)
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                {sentBenchmark.dataset.name} ({sentBenchmark.dataset.train_samples?.toLocaleString()} Train · {sentBenchmark.dataset.test_samples?.toLocaleString()} Test) — {sentBenchmark.dataset.label_conversion}
              </p>
            </div>
            <span className="px-3 py-1 rounded-full bg-emerald-500/15 border border-emerald-500/35 text-emerald-300 text-xs font-bold shrink-0">
              {sentBenchmark.selected_model}
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs sm:text-sm">
              <thead>
                <tr className="border-b border-white/10 text-slate-400 text-[11px] uppercase">
                  <th className="py-2.5 pr-4">Model 1 Evaluation</th>
                  <th className="py-2.5 px-3 text-right">Accuracy ↑</th>
                  <th className="py-2.5 px-3 text-right">Precision (W) ↑</th>
                  <th className="py-2.5 px-3 text-right">Recall (W) ↑</th>
                  <th className="py-2.5 px-3 text-right">F1-Score (W) ↑</th>
                  <th className="py-2.5 pl-3 text-right">F1 (Macro) ↑</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5">
                {sentBenchmark.models.map((m) => (
                  <tr key={m.model} className="bg-emerald-500/10 font-bold text-white">
                    <td className="py-3 pr-4 flex items-center gap-2">
                      <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                      <span>{m.model}</span>
                    </td>
                    <td className="py-3 px-3 text-right font-mono text-emerald-300">{(m.accuracy * 100).toFixed(2)}%</td>
                    <td className="py-3 px-3 text-right font-mono text-sky-300">{(m.precision_weighted * 100).toFixed(2)}%</td>
                    <td className="py-3 px-3 text-right font-mono text-violet-300">{(m.recall_weighted * 100).toFixed(2)}%</td>
                    <td className="py-3 px-3 text-right font-mono text-amber-300">{(m.f1_weighted * 100).toFixed(2)}%</td>
                    <td className="py-3 pl-3 text-right font-mono text-slate-300">{(m.f1_macro * 100).toFixed(2)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {sentBenchmark.models[sentBenchmark.models.length - 1]?.confusion_matrix && (
            <div className="pt-3 border-t border-white/10 space-y-2">
              <div className="text-xs font-bold text-slate-300">
                Ma trận nhầm lẫn (Confusion Matrix 3×3 — 3 nhãn gốc NEG / NEU / POS)
              </div>
              <div className="overflow-x-auto">
                <table className="w-full max-w-xl text-center border-collapse text-xs">
                  <thead>
                    <tr className="text-slate-400 text-[11px]">
                      <th className="p-2 text-left">Thực tế \ Dự đoán</th>
                      {['NEG (Tiêu cực)', 'NEU (Trung lập)', 'POS (Tích cực)'].map((l) => (
                        <th key={l} className="p-2">{l}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {sentBenchmark.models[sentBenchmark.models.length - 1].confusion_matrix.map((row, ri) => (
                      <tr key={ri} className="border-t border-white/5">
                        <td className="p-2 text-left font-bold text-slate-300">
                          {['NEG (Tiêu cực)', 'NEU (Trung lập)', 'POS (Tích cực)'][ri]}
                        </td>
                        {row.map((val, ci) => (
                          <td
                            key={ci}
                            className={`p-2 font-mono font-bold rounded ${
                              ri === ci
                                ? 'bg-emerald-500/20 text-emerald-300'
                                : val > 50
                                ? 'bg-rose-500/15 text-rose-300'
                                : 'text-slate-400'
                            }`}
                          >
                            {val}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Interactive Model 1 Live Sandboxes */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="glass-panel rounded-3xl p-6 space-y-4">
          <h3 className="font-bold text-white flex items-center gap-2">
            <MessageSquareHeart className="w-5 h-5 text-emerald-400" />
            Kiểm thử Trực tiếp Model 1 — Phân loại Cảm xúc Bình luận
          </h3>
          <form onSubmit={handleRunSentiment} className="space-y-3">
            <textarea
              rows={3}
              value={sentInput}
              onChange={(e) => setSentInput(e.target.value)}
              className="w-full p-3.5 rounded-2xl bg-[#090a0f] border border-white/15 text-sm text-white focus:outline-none focus:border-emerald-500"
              placeholder="Nhập một bình luận phim tiếng Việt..."
            />
            <button
              type="submit"
              disabled={sentLoading}
              className="px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-xs font-bold text-white transition"
            >
              {sentLoading ? 'Model 1 đang phân tích...' : 'Phân tích bằng Model 1'}
            </button>
          </form>

          {sentResult && (
            <div className="p-4 rounded-2xl bg-black/30 border border-white/10 space-y-2 text-xs">
              <div className="flex items-center justify-between">
                <span className="text-slate-400">Nhãn cảm xúc:</span>
                <span
                  className={`px-3 py-1 rounded-full font-bold ${
                    sentResult.label === 'POS'
                      ? 'bg-emerald-500/20 text-emerald-300'
                      : sentResult.label === 'NEG'
                      ? 'bg-rose-500/20 text-rose-300'
                      : 'bg-slate-500/20 text-slate-300'
                  }`}
                >
                  {sentResult.label_vi} ({Math.round(sentResult.confidence * 100)}%)
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-slate-400">Điểm cực tính / Quy đổi sao cho Model 2:</span>
                <span className="font-mono font-bold text-white">
                  {sentResult.score} → {sentResult.implied_rating}★
                </span>
              </div>
              {sentResult.reason && (
                <div className="text-slate-300 italic">Lý do (Model 1): {sentResult.reason}</div>
              )}
              <div className="text-[11px] text-slate-500 pt-1">Engine: {sentResult.engine}</div>
            </div>
          )}
        </div>

        <div className="glass-panel rounded-3xl p-6 space-y-4">
          <h3 className="font-bold text-white flex items-center gap-2">
            <Sparkles className="w-5 h-5 text-rose-400" />
            Kiểm thử Trực tiếp Model 1 — Trích xuất Gu &amp; Phủ định (Đồng bộ sang Model 2)
          </h3>
          <form onSubmit={handleRunParse} className="space-y-3">
            <textarea
              rows={3}
              value={parseInput}
              onChange={(e) => setParseInput(e.target.value)}
              className="w-full p-3.5 rounded-2xl bg-[#090a0f] border border-white/15 text-sm text-white focus:outline-none focus:border-rose-500"
              placeholder="Nhập câu truy vấn phim tiếng Việt có phủ định..."
            />
            <button
              type="submit"
              className="px-4 py-2 rounded-xl bg-rose-600 hover:bg-rose-500 text-xs font-bold text-white transition"
            >
              Trích xuất tín hiệu NLP
            </button>
          </form>

          {parseResult && (
            <div className="p-4 rounded-2xl bg-black/30 border border-white/10 space-y-2 text-xs">
              <div>
                <span className="text-slate-400">Tâm trạng (Moods): </span>
                <span className="text-emerald-300 font-semibold">
                  {parseResult.moods?.length ? parseResult.moods.join(', ') : 'Không có'}
                </span>
              </div>
              <div>
                <span className="text-slate-400">Thể loại mong muốn: </span>
                <span className="text-sky-300 font-semibold">
                  {parseResult.included_genres?.length ? parseResult.included_genres.join(', ') : 'Mở rộng'}
                </span>
              </div>
              <div className="flex items-center gap-1.5">
                <ShieldAlert className="w-3.5 h-3.5 text-rose-400 shrink-0" />
                <span className="text-slate-400">Thể loại bị phủ định (Loại trừ): </span>
                <span className="text-rose-300 font-bold">
                  {parseResult.excluded_genres?.length ? parseResult.excluded_genres.join(', ') : 'Không có'}
                </span>
              </div>
              <div>
                <span className="text-slate-400">Quốc gia: </span>
                <span className="text-white font-semibold">
                  {parseResult.countries?.length ? parseResult.countries.join(', ') : 'Tất cả'}
                </span>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* 5 Proposals: Intelligence Growth Timeline + Concept Drift + Adaptive Event Weights + Sequential Transitions + Episodic Memory */}
      {growth && (
        <div className="glass-panel rounded-3xl p-6 space-y-6 border border-emerald-500/25">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <h2 className="text-lg font-bold text-white flex items-center gap-2">
                <Sparkles className="w-5 h-5 text-emerald-400" />
                Đường cong Tiến hóa Trí thông minh Theo Thời gian (5 Cơ chế Tự học)
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Đo lường trực tiếp cách trí thông minh của Model 1 &amp; Model 2 cải thiện dần khi quan sát người dùng tương tác.
              </p>
            </div>
            <span
              className={`px-3 py-1 rounded-full text-xs font-bold border shrink-0 ${
                growth.concept_drift?.drift_detected
                  ? 'bg-amber-500/20 border-amber-400/50 text-amber-200'
                  : 'bg-emerald-500/15 border-emerald-500/35 text-emerald-300'
              }`}
            >
              {growth.concept_drift?.message}
            </span>
          </div>

          {/* 4 KPI Summary Cards */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            <div className="p-3.5 rounded-2xl bg-black/30 border border-white/10">
              <div className="text-[11px] text-slate-400">Online Hit-Rate ↑</div>
              <div className="text-xl font-extrabold text-emerald-300 mt-1">
                {growth.summary.current_hit_rate_pct}%
                <span className="text-xs font-semibold text-emerald-400 ml-1.5">
                  ({growth.summary.hit_rate_gain_pct >= 0 ? '+' : ''}{growth.summary.hit_rate_gain_pct}%)
                </span>
              </div>
              <div className="text-[10px] text-slate-500 mt-0.5">So với lúc Cold-Start</div>
            </div>

            <div className="p-3.5 rounded-2xl bg-black/30 border border-white/10">
              <div className="text-[11px] text-slate-400">Review-Bounce Rate ↓</div>
              <div className="text-xl font-extrabold text-sky-300 mt-1">
                {growth.summary.current_bounce_rate_pct}%
                <span className="text-xs font-semibold text-sky-400 ml-1.5">
                  (-{Math.max(0, growth.summary.bounce_rate_drop_pct)}%)
                </span>
              </div>
              <div className="text-[10px] text-slate-500 mt-0.5">Tỷ lệ xem review rồi bấm X giảm dần</div>
            </div>

            <div className="p-3.5 rounded-2xl bg-black/30 border border-white/10">
              <div className="text-[11px] text-slate-400">Model 1 Episodic Memory (👍/👎)</div>
              <div className="text-xl font-extrabold text-violet-300 mt-1">
                {growth.chat_feedback.episodic_memories} ký ức 👍
              </div>
              <div className="text-[10px] text-slate-500 mt-0.5">
                Hài lòng {growth.chat_feedback.satisfaction_pct}% • {growth.chat_feedback.dpo_pairs_ready} cặp DPO sẵn sàng
              </div>
            </div>

            <div className="p-3.5 rounded-2xl bg-black/30 border border-white/10">
              <div className="text-[11px] text-slate-400">Concept Drift (Trôi sở thích)</div>
              <div className="text-xl font-extrabold text-amber-300 mt-1">
                {growth.concept_drift?.drift_score?.toFixed(2) || '0.00'}
              </div>
              <div className="text-[10px] text-slate-500 mt-0.5">
                Trọng số ngắn hạn đang áp: {Math.round((growth.concept_drift?.short_term_weight || 0.28) * 100)}%
              </div>
            </div>
          </div>

          {/* SVG Multi-Line Evolution Chart */}
          {growth.timeline?.length >= 2 && (() => {
            const pts = growth.timeline;
            const W = 680, H = 190, padL = 36, padR = 20, padT = 16, padB = 30;
            const xAt = (i) => padL + (i / Math.max(1, pts.length - 1)) * (W - padL - padR);
            const yAt = (v) => padT + ((100 - Math.max(0, Math.min(100, v))) / 100) * (H - padT - padB);
            const pathFor = (key) => pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(p[key]).toFixed(1)}`).join(' ');
            return (
              <div className="p-4 rounded-2xl bg-black/30 border border-white/10 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="font-bold text-slate-200">Biểu đồ Tiến hóa qua các mốc tương tác</span>
                  <div className="flex flex-wrap gap-3 text-[11px]">
                    <span className="text-emerald-300">● Online Hit-Rate (%) ↑</span>
                    <span className="text-violet-300">● Độ trưởng thành Hồ sơ (%) ↑</span>
                    <span className="text-rose-300">● Review-Bounce Rate (%) ↓</span>
                  </div>
                </div>
                <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-48 overflow-visible">
                  {[0, 25, 50, 75, 100].map((v) => (
                    <g key={v}>
                      <line x1={padL} y1={yAt(v)} x2={W - padR} y2={yAt(v)} stroke="rgba(255,255,255,0.08)" strokeDasharray="3 3" />
                      <text x={padL - 6} y={yAt(v) + 3} textAnchor="end" fill="#94a3b8" fontSize="10">{v}%</text>
                    </g>
                  ))}
                  <path d={pathFor('hit_rate_pct')} fill="none" stroke="#34d399" strokeWidth="2.8" />
                  <path d={pathFor('maturity_pct')} fill="none" stroke="#a78bfa" strokeWidth="2.4" strokeDasharray="5 3" />
                  <path d={pathFor('bounce_rate_pct')} fill="none" stroke="#fb7185" strokeWidth="2.5" />
                  {pts.map((p, i) => (
                    <g key={p.step_label}>
                      <circle cx={xAt(i)} cy={yAt(p.hit_rate_pct)} r="4" fill="#34d399" />
                      <circle cx={xAt(i)} cy={yAt(p.maturity_pct)} r="3.5" fill="#a78bfa" />
                      <circle cx={xAt(i)} cy={yAt(p.bounce_rate_pct)} r="4" fill="#fb7185" />
                      <text x={xAt(i)} y={H - 8} textAnchor="middle" fill="#cbd5e1" fontSize="10">{p.step_label}</text>
                    </g>
                  ))}
                </svg>
              </div>
            );
          })()}

          {/* Adaptive Event Weights (Proposal 4) + Sequential Transitions (Proposal 5) */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs">
            <div className="p-4 rounded-2xl bg-black/30 border border-white/10 space-y-2.5">
              <div className="font-bold text-slate-200">
                Đề xuất 4 · Trọng số Hành vi Tự hiệu chuẩn theo User (Adaptive Weights)
              </div>
              <div className="space-y-1.5">
                {['review_bounce', 'view_detail', 'ai_review_viewed', 'chat_like', 'review_pos'].map((et) => {
                  const row = growth.adaptive_event_weights?.[et];
                  if (!row) return null;
                  return (
                    <div key={et} className="flex items-center justify-between gap-2 py-1 border-b border-white/5">
                      <div>
                        <span className="font-mono text-white font-semibold">{et}</span>
                        <span className="text-[10px] text-slate-400 ml-2">({row.observations} lần · {row.status})</span>
                      </div>
                      <span className="font-mono text-emerald-300 font-bold shrink-0">
                        {row.base_weight} → {row.personalized_weight}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="p-4 rounded-2xl bg-black/30 border border-white/10 space-y-2.5">
              <div className="font-bold text-slate-200">
                Đề xuất 5 · Chuỗi Chuyển tiếp Thể loại P(gₜ | gₜ₋₁) (Sequential Pattern)
              </div>
              {growth.sequential_transition?.last_movie_title && (
                <div className="text-[11px] text-teal-300">
                  Phim tương tác gần nhất: <strong>{growth.sequential_transition.last_movie_title}</strong>
                </div>
              )}
              {growth.sequential_transition?.top_transitions?.length > 0 ? (
                <div className="space-y-1.5">
                  {growth.sequential_transition.top_transitions.map((tr, i) => (
                    <div key={i} className="flex items-center justify-between p-2 rounded-xl bg-white/[0.04] border border-white/5">
                      <span className="text-slate-200">
                        <strong>{tr.from_genre}</strong> → <strong className="text-teal-300">{tr.to_genre}</strong>
                      </span>
                      <span className="font-mono text-amber-300 font-bold">
                        {tr.prob_pct}% ({tr.count} lần)
                      </span>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-slate-400 text-[11px]">
                  Hệ thống tự học xác suất chuyển tiếp thể loại ngay khi user xem / chấm từ 2 phim trở lên.
                </p>
              )}
            </div>
          </div>
        </div>
      )}

      {/* MLOps Champion–Challenger for Model 2 */}
      <div className="glass-panel rounded-3xl p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-bold text-white flex items-center gap-2">
              <GitBranch className="w-5 h-5 text-emerald-400" />
              Vòng lặp MLOps Champion–Challenger cho Model 2
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Tự động huấn luyện lại Model 2 khi đủ {mlops.auto_retrain_threshold} hành vi mới ({mlops.pending_new_interactions}/{mlops.auto_retrain_threshold} đang chờ).
            </p>
          </div>
          <button
            type="button"
            disabled={retraining}
            onClick={handleChampionChallenger}
            className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-xl bg-gradient-to-r from-emerald-600 to-teal-600 hover:from-emerald-500 hover:to-teal-500 disabled:opacity-50 text-xs font-bold text-white shadow-lg transition shrink-0"
          >
            <Zap className={`w-4 h-4 ${retraining ? 'animate-pulse' : ''}`} />
            {retraining ? 'Đang chạy Challenger...' : 'Chạy Champion–Challenger ngay'}
          </button>
        </div>

        {retrainMsg && (
          <div className="p-3 rounded-xl bg-emerald-500/15 border border-emerald-500/35 text-xs text-emerald-200 font-semibold">
            {retrainMsg}
          </div>
        )}

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-white/10 text-slate-400 text-[11px] uppercase">
                <th className="py-2.5 pr-3">Phiên bản</th>
                <th className="py-2.5 px-3">Trạng thái</th>
                <th className="py-2.5 px-3 text-right">NDCG@10 ↑</th>
                <th className="py-2.5 px-3 text-right">Precision@10 ↑</th>
                <th className="py-2.5 px-3 text-right">RMSE ↓</th>
                <th className="py-2.5 pl-3">Ghi chú</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/5">
              {(mlops.versions || []).map((v) => (
                <tr key={v.id} className="text-slate-200">
                  <td className="py-2.5 pr-3 font-mono font-bold text-white">{v.version_tag}</td>
                  <td className="py-2.5 px-3">
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10px] font-bold uppercase ${
                        v.status === 'champion'
                          ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                          : 'bg-white/5 text-slate-400'
                      }`}
                    >
                      {v.status}
                    </span>
                  </td>
                  <td className="py-2.5 px-3 text-right font-mono text-emerald-300">{(v.ndcg_at_10 * 100).toFixed(2)}%</td>
                  <td className="py-2.5 px-3 text-right font-mono text-sky-300">{(v.precision_at_10 * 100).toFixed(2)}%</td>
                  <td className="py-2.5 px-3 text-right font-mono">{v.rmse.toFixed(4)}</td>
                  <td className="py-2.5 pl-3 text-slate-400">{v.notes}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
