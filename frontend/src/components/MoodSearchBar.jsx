import React, { useState } from 'react';
import { Search, Sparkles, X, ShieldAlert, Heart, Globe, Film } from 'lucide-react';

const SAMPLE_PROMPTS = [
  'Tối nay mưa buồn muốn xem phim chữa lành, nhẹ nhàng, không kinh dị',
  'Phim hack não kiểu du hành thời gian giống Inception',
  'Phim Việt Nam cảm động về gia đình, tránh bạo lực',
  'Phim Hàn Quốc giật gân có plot twist, không hoạt hình',
];

export default function MoodSearchBar({ onSearch, onClear, searchResult, loading }) {
  const [query, setQuery] = useState('');

  const handleSubmit = (e) => {
    e.preventDefault();
    if (query.trim()) onSearch(query.trim());
  };

  const handleSample = (sample) => {
    setQuery(sample);
    onSearch(sample);
  };

  const handleClear = () => {
    setQuery('');
    onClear();
  };

  const nlp = searchResult?.nlp_analysis;

  return (
    <section className="glass-panel rounded-3xl p-5 sm:p-6 space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
        <div>
          <h2 className="text-lg font-bold text-white flex items-center gap-2">
            <Sparkles className="w-5 h-5 text-rose-400" />
            Tìm kiếm Phim bằng Ngôn ngữ Tự nhiên & Tâm trạng Tiếng Việt
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Hỗ trợ hiểu ngữ nghĩa tiếng Việt, trích xuất tâm trạng và tự động lọc phủ định (VD: &quot;không kinh dị&quot;, &quot;tránh phim buồn&quot;).
          </p>
        </div>
      </div>

      <form onSubmit={handleSubmit} className="relative flex gap-2">
        <div className="relative flex-1">
          <Search className="w-5 h-5 text-slate-400 absolute left-4 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Nhập tâm trạng hoặc yêu cầu... VD: Muốn xem phim chữa lành nhẹ nhàng, không có yếu tố kinh dị"
            className="w-full pl-12 pr-10 py-3.5 rounded-2xl bg-[#0b0d14] border border-white/15 text-sm text-white placeholder:text-slate-500 focus:outline-none focus:border-rose-500/70 focus:ring-2 focus:ring-rose-500/20 transition"
          />
          {query && (
            <button
              type="button"
              onClick={handleClear}
              className="absolute right-3 top-1/2 -translate-y-1/2 p-1 text-slate-400 hover:text-white"
            >
              <X className="w-4 h-4" />
            </button>
          )}
        </div>
        <button
          type="submit"
          disabled={loading || !query.trim()}
          className="px-6 py-3.5 rounded-2xl bg-gradient-to-r from-rose-600 to-violet-600 hover:from-rose-500 hover:to-violet-500 disabled:opacity-50 font-bold text-sm text-white shadow-lg shadow-rose-600/20 transition shrink-0"
        >
          {loading ? 'Đang phân tích...' : 'Tìm với AI'}
        </button>
      </form>

      {/* Sample Query Chips */}
      <div className="flex flex-wrap gap-2">
        <span className="text-[11px] text-slate-400 py-1">Thử nhanh:</span>
        {SAMPLE_PROMPTS.map((sample) => (
          <button
            key={sample}
            onClick={() => handleSample(sample)}
            className="text-xs px-3 py-1.5 rounded-full bg-white/5 hover:bg-white/10 border border-white/10 text-slate-300 hover:text-white transition text-left"
          >
            “{sample}”
          </button>
        ))}
      </div>

      {/* Live NLP Parsing Breakdown */}
      {nlp && (
        <div className="pt-3 border-t border-white/10 flex flex-wrap items-center gap-2 text-xs">
          <span className="font-bold text-violet-300 mr-1">Phân tích NLP Tiếng Việt:</span>

          {nlp.moods?.map((m) => (
            <span
              key={m}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 font-medium"
            >
              <Heart className="w-3 h-3" /> Tâm trạng: {m}
            </span>
          ))}

          {nlp.included_genres?.map((g) => (
            <span
              key={g}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-sky-500/15 border border-sky-500/30 text-sky-300 font-medium"
            >
              <Film className="w-3 h-3" /> Thể loại: {g}
            </span>
          ))}

          {nlp.countries?.map((c) => (
            <span
              key={c}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-amber-500/15 border border-amber-500/30 text-amber-300 font-medium"
            >
              <Globe className="w-3 h-3" /> {c}
            </span>
          ))}

          {nlp.excluded_genres?.map((eg) => (
            <span
              key={eg}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-rose-500/20 border border-rose-500/40 text-rose-300 font-semibold"
            >
              <ShieldAlert className="w-3 h-3" /> Đã loại trừ (Phủ định): {eg}
            </span>
          ))}

          {searchResult.filtered_out_by_negation > 0 && (
            <span className="text-slate-400 ml-auto">
              Đã lọc bỏ <strong className="text-rose-400">{searchResult.filtered_out_by_negation}</strong> phim vi phạm phủ định
            </span>
          )}
        </div>
      )}
    </section>
  );
}
