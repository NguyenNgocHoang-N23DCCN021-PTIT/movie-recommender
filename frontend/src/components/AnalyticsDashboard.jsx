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
} from 'lucide-react';
import { api } from '../api/client';

export default function AnalyticsDashboard() {
  const [benchmark, setBenchmark] = useState(null);
  const [loading, setLoading] = useState(true);

  // MLOps Champion–Challenger Model Versions
  const [mlops, setMlops] = useState({ versions: [], pending_new_interactions: 0, auto_retrain_threshold: 10 });
  const [retraining, setRetraining] = useState(false);
  const [retrainMsg, setRetrainMsg] = useState('');
  const [sentBenchmark, setSentBenchmark] = useState(null);

  // Interactive Vietnamese Sentiment & NLP Sandbox
  const [sentInput, setSentInput] = useState(
    'Phim quá xuất sắc, kịch bản hack não cực kỳ cuốn hút nhưng đoạn cuối hơi buồn!'
  );
  const [sentResult, setSentResult] = useState(null);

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
          ? `✅ Đã promote ${res.version.version_tag} thành Champion mới (NDCG@10: ${(res.challenger_ndcg * 100).toFixed(2)}%)!`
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
    api.testSentiment(sentInput).then(setSentResult);
    api.testNlpParse(parseInput).then(setParseResult);
  }, []);

  const handleRunSentiment = async (e) => {
    e.preventDefault();
    if (!sentInput.trim()) return;
    const res = await api.testSentiment(sentInput);
    setSentResult(res);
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
            <FlaskConical className="w-3.5 h-3.5" /> Báo cáo Thực nghiệm & Kiểm thử Trực tiếp
          </span>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-white">
            Phòng Lab Đánh giá Học máy & NLP Tiếng Việt
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            So sánh định lượng {models.length || 8} mô hình gợi ý (từ cổ điển đến SOTA LightGCN &amp; EASE^R) trên cùng tập Hold-out 80/20 (RMSE, MAE, Precision@10, Recall@10, NDCG@10, Coverage).
          </p>
        </div>
        <button
          onClick={() => loadBenchmark(true)}
          disabled={loading}
          className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-violet-600 hover:bg-violet-500 disabled:opacity-50 text-sm font-bold text-white shadow-lg shadow-violet-600/25 transition shrink-0"
        >
          <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin' : ''}`} />
          Chạy lại Benchmark
        </button>
      </div>

      {/* Active Engines Summary */}
      {benchmark?.active_engines && (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {[
            { label: 'Semantic Embeddings', value: benchmark.active_engines.semantic_embedding },
            { label: 'Vietnamese Sentiment NLP', value: benchmark.active_engines.sentiment_nlp },
            { label: 'Collaborative Engine', value: benchmark.active_engines.collaborative },
            { label: 'RAG LLM Chatbot', value: benchmark.active_engines.llm_chatbot },
          ].map((card) => (
            <div key={card.label} className="glass-panel rounded-2xl p-4 space-y-1.5">
              <div className="text-[11px] uppercase tracking-wider text-slate-400 font-bold flex items-center gap-1.5">
                <Cpu className="w-3.5 h-3.5 text-violet-400" />
                {card.label}
              </div>
              <div className="text-xs sm:text-sm font-semibold text-white leading-snug">{card.value}</div>
            </div>
          ))}
        </div>
      )}

      {/* Benchmark Table + Visual Bars */}
      <div className="glass-panel rounded-3xl p-6 space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-lg font-bold text-white flex items-center gap-2">
            <BarChart3 className="w-5 h-5 text-rose-400" />
            Bảng So sánh Hiệu năng {models.length || 8} Mô hình (Top-{benchmark?.k || 10})
          </h2>
          {benchmark?.dataset_summary && (
            <div className="text-xs text-slate-400 flex flex-wrap gap-3">
              <span>Phim: <strong className="text-white">{benchmark.dataset_summary.num_movies}</strong></span>
              <span>Users: <strong className="text-white">{benchmark.dataset_summary.num_users}</strong></span>
              <span>Train: <strong className="text-white">{benchmark.dataset_summary.train_ratings}</strong></span>
              <span>Test: <strong className="text-white">{benchmark.dataset_summary.test_ratings}</strong></span>
            </div>
          )}
        </div>

        {loading ? (
          <div className="py-12 text-center text-slate-400">Đang huấn luyện & đánh giá 8 mô hình (LightGCN, EASE^R, SVD, NeuMF, Hybrid v4)...</div>
        ) : (
          <>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs sm:text-sm">
                <thead>
                  <tr className="border-b border-white/10 text-slate-400 text-[11px] uppercase">
                    <th className="py-3 pr-4">Mô hình</th>
                    <th className="py-3 px-3">Nhóm</th>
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
                    const isProposed = m.type === 'Proposed Hybrid';
                    return (
                      <tr
                        key={m.model}
                        className={isProposed ? 'bg-rose-500/10 font-bold text-white' : 'text-slate-200 hover:bg-white/[0.03]'}
                      >
                        <td className="py-3.5 pr-4 flex items-center gap-2">
                          {isProposed && <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />}
                          <span>{m.model}</span>
                        </td>
                        <td className="py-3.5 px-3">
                          <span
                            className={`text-[10px] px-2 py-0.5 rounded-full font-semibold ${
                              isProposed
                                ? 'bg-rose-500/25 text-rose-300'
                                : 'bg-white/5 text-slate-400'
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

            {/* Visual Bar Chart Comparison */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6 pt-4 border-t border-white/10">
              <div className="space-y-3">
                <div className="text-xs font-bold text-slate-300 uppercase">So sánh NDCG@10 (Chất lượng xếp hạng ↑)</div>
                {models.map((m) => (
                  <div key={m.model} className="space-y-1">
                    <div className="flex justify-between text-xs">
                      <span className="text-slate-300">{m.model}</span>
                      <span className="font-mono font-bold text-emerald-300">{(m.ndcg_at_k * 100).toFixed(2)}%</span>
                    </div>
                    <div className="h-2.5 rounded-full bg-white/5 overflow-hidden">
                      <div
                        className={`h-full rounded-full ${
                          m.type === 'Proposed Hybrid'
                            ? 'bg-gradient-to-r from-rose-500 to-emerald-400'
                            : 'bg-violet-500/70'
                        }`}
                        style={{ width: `${Math.max(8, (m.ndcg_at_k / maxNdcg) * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>

              <div className="space-y-3">
                <div className="text-xs font-bold text-slate-300 uppercase">So sánh Precision@10 (Độ chính xác Top-10 ↑)</div>
                {models.map((m) => (
                  <div key={m.model} className="space-y-1">
                    <div className="flex justify-between text-xs">
                      <span className="text-slate-300">{m.model}</span>
                      <span className="font-mono font-bold text-sky-300">{(m.precision_at_k * 100).toFixed(2)}%</span>
                    </div>
                    <div className="h-2.5 rounded-full bg-white/5 overflow-hidden">
                      <div
                        className={`h-full rounded-full ${
                          m.type === 'Proposed Hybrid'
                            ? 'bg-gradient-to-r from-rose-500 to-sky-400'
                            : 'bg-sky-500/60'
                        }`}
                        style={{ width: `${Math.max(8, (m.precision_at_k / maxPrec) * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </>
        )}
      </div>

      {/* Experiment 2: Vietnamese Sentiment Classification Benchmark (UIT-VSFC) */}
      {sentBenchmark?.available && (
        <div className="glass-panel rounded-3xl p-6 space-y-5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <h2 className="text-lg font-bold text-white flex items-center gap-2">
                <MessageSquareHeart className="w-5 h-5 text-emerald-400" />
                Thực nghiệm 2: Phân loại Cảm xúc Tiếng Việt (UIT-VSFC — 3 nhãn gốc)
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                {sentBenchmark.dataset.name} ({sentBenchmark.dataset.train_samples.toLocaleString()} Train · {sentBenchmark.dataset.val_samples.toLocaleString()} Val · {sentBenchmark.dataset.test_samples.toLocaleString()} Test) — {sentBenchmark.dataset.label_conversion}
              </p>
            </div>
            <span className="px-3 py-1 rounded-full bg-emerald-500/15 border border-emerald-500/35 text-emerald-300 text-xs font-bold shrink-0">
              Model đang dùng: {sentBenchmark.selected_model}
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs sm:text-sm">
              <thead>
                <tr className="border-b border-white/10 text-slate-400 text-[11px] uppercase">
                  <th className="py-2.5 pr-4">Mô hình phân loại (Dual Vietnamese TF-IDF)</th>
                  <th className="py-2.5 px-3 text-right">Accuracy ↑</th>
                  <th className="py-2.5 px-3 text-right">Precision (W) ↑</th>
                  <th className="py-2.5 px-3 text-right">Recall (W) ↑</th>
                  <th className="py-2.5 px-3 text-right">F1-Score (W) ↑</th>
                  <th className="py-2.5 pl-3 text-right">F1 (Macro) ↑</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5">
                {sentBenchmark.models.map((m) => {
                  const isBest = m.model === sentBenchmark.selected_model;
                  return (
                    <tr
                      key={m.model}
                      className={isBest ? 'bg-emerald-500/10 font-bold text-white' : 'text-slate-200 hover:bg-white/[0.03]'}
                    >
                      <td className="py-3 pr-4 flex items-center gap-2">
                        {isBest && <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />}
                        <span>{m.model}</span>
                      </td>
                      <td className="py-3 px-3 text-right font-mono text-emerald-300">{(m.accuracy * 100).toFixed(2)}%</td>
                      <td className="py-3 px-3 text-right font-mono text-sky-300">{(m.precision_weighted * 100).toFixed(2)}%</td>
                      <td className="py-3 px-3 text-right font-mono text-violet-300">{(m.recall_weighted * 100).toFixed(2)}%</td>
                      <td className="py-3 px-3 text-right font-mono text-amber-300">{(m.f1_weighted * 100).toFixed(2)}%</td>
                      <td className="py-3 pl-3 text-right font-mono text-slate-300">{(m.f1_macro * 100).toFixed(2)}%</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* 3x3 Confusion Matrix of the selected winning model */}
          {(() => {
            const best = sentBenchmark.models.find((x) => x.model === sentBenchmark.selected_model);
            if (!best?.confusion_matrix) return null;
            const labels = ['NEG (Tiêu cực)', 'NEU (Trung lập)', 'POS (Tích cực)'];
            return (
              <div className="pt-3 border-t border-white/10 space-y-2">
                <div className="text-xs font-bold text-slate-300">
                  Ma trận nhầm lẫn (Confusion Matrix — Tập Test {sentBenchmark.dataset.test_samples.toLocaleString()} mẫu của {best.model})
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full max-w-xl text-center border-collapse text-xs">
                    <thead>
                      <tr className="text-slate-400 text-[11px]">
                        <th className="p-2 text-left">Thực tế \ Dự đoán</th>
                        {labels.map((l) => (
                          <th key={l} className="p-2">{l}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {best.confusion_matrix.map((row, ri) => (
                        <tr key={ri} className="border-t border-white/5">
                          <td className="p-2 text-left font-bold text-slate-300">{labels[ri]}</td>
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
            );
          })()}
        </div>
      )}

      {/* Interactive Vietnamese NLP Playgrounds */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Sentiment Analyzer Sandbox */}
        <div className="glass-panel rounded-3xl p-6 space-y-4">
          <h3 className="font-bold text-white flex items-center gap-2">
            <MessageSquareHeart className="w-5 h-5 text-emerald-400" />
            Kiểm thử Phân tích Cảm xúc Bình luận Tiếng Việt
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
              className="px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-xs font-bold text-white transition"
            >
              Phân tích cảm xúc
            </button>
          </form>

          {sentResult && (
            <div className="p-4 rounded-2xl bg-black/30 border border-white/10 space-y-2.5 text-xs">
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
                <span className="text-slate-400">Điểm cực tính [-1, +1] / Quy đổi sao:</span>
                <span className="font-mono font-bold text-white">
                  {sentResult.score} → {sentResult.implied_rating}★
                </span>
              </div>
              {sentResult.ml_probabilities && (
                <div className="pt-2 border-t border-white/10 space-y-1">
                  <div className="text-[11px] text-slate-400">
                    Xác suất 3 lớp từ mô hình ML tự huấn luyện ({sentResult.engine}):
                  </div>
                  <div className="grid grid-cols-3 gap-2 text-center">
                    <div className="p-1.5 rounded-lg bg-rose-500/15 border border-rose-500/30">
                      <div className="text-[10px] text-rose-300">Tiêu cực (NEG)</div>
                      <div className="font-mono font-bold text-white">{(sentResult.ml_probabilities.NEG * 100).toFixed(1)}%</div>
                    </div>
                    <div className="p-1.5 rounded-lg bg-slate-500/15 border border-slate-500/30">
                      <div className="text-[10px] text-slate-300">Trung lập (NEU)</div>
                      <div className="font-mono font-bold text-white">{(sentResult.ml_probabilities.NEU * 100).toFixed(1)}%</div>
                    </div>
                    <div className="p-1.5 rounded-lg bg-emerald-500/15 border border-emerald-500/30">
                      <div className="text-[10px] text-emerald-300">Tích cực (POS)</div>
                      <div className="font-mono font-bold text-white">{(sentResult.ml_probabilities.POS * 100).toFixed(1)}%</div>
                    </div>
                  </div>
                </div>
              )}
              {sentResult.matched_positive?.length > 0 && (
                <div>
                  <span className="text-emerald-400 font-semibold">Từ khóa tích cực: </span>
                  <span className="text-slate-200">{sentResult.matched_positive.join(', ')}</span>
                </div>
              )}
              {sentResult.matched_negative?.length > 0 && (
                <div>
                  <span className="text-rose-400 font-semibold">Từ khóa tiêu cực: </span>
                  <span className="text-slate-200">{sentResult.matched_negative.join(', ')}</span>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Query & Negation Parser Sandbox */}
        <div className="glass-panel rounded-3xl p-6 space-y-4">
          <h3 className="font-bold text-white flex items-center gap-2">
            <Sparkles className="w-5 h-5 text-rose-400" />
            Kiểm thử Trích xuất Ý định & Xử lý Phủ định Tiếng Việt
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
              Phân tích truy vấn NLP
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
                <span className="text-slate-400">Mệnh đề phủ định phát hiện: </span>
                <span className="text-amber-300 font-mono">
                  {parseResult.negation_clauses?.length ? parseResult.negation_clauses.join(' | ') : 'Không có'}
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

      {/* MLOps Champion–Challenger Continual Learning Panel */}
      <div className="glass-panel rounded-3xl p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-bold text-white flex items-center gap-2">
              <GitBranch className="w-5 h-5 text-emerald-400" />
              Vòng lặp MLOps: Tự động Huấn luyện lại (Champion – Challenger)
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Tự động huấn luyện lại khi đủ {mlops.auto_retrain_threshold} tương tác mới ({mlops.pending_new_interactions}/{mlops.auto_retrain_threshold} đang chờ) và chỉ thay thế Champion khi NDCG@10 không suy giảm.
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
                <th className="py-2.5 pl-3">Ghi chú đánh giá</th>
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
                          : v.status === 'rejected'
                          ? 'bg-rose-500/20 text-rose-300 border border-rose-500/40'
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
