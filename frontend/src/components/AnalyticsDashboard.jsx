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
} from 'lucide-react';
import { api } from '../api/client';

export default function AnalyticsDashboard() {
  const [benchmark, setBenchmark] = useState(null);
  const [loading, setLoading] = useState(true);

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

  useEffect(() => {
    loadBenchmark(false);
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
            So sánh định lượng 6 mô hình gợi ý trên cùng tập Hold-out 80/20 (RMSE, MAE, Precision@10, Recall@10, NDCG@10, Coverage).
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
            Bảng So sánh Hiệu năng 6 Mô hình (Top-{benchmark?.k || 10})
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
          <div className="py-12 text-center text-slate-400">Đang huấn luyện & đánh giá 6 mô hình...</div>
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
    </div>
  );
}
