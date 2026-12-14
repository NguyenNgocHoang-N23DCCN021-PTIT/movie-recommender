import React from 'react';
import { Sparkles, Star, Play, BrainCircuit, Info } from 'lucide-react';
import PosterImage from './PosterImage';

export default function HeroBanner({ featuredItem, profileStage, adaptiveWeights, onOpenDetail, onOpenChat }) {
  if (!featuredItem) return null;
  const { movie, match_percent, xai_reasons } = featuredItem;

  return (
    <section className="relative rounded-3xl overflow-hidden border border-white/10 bg-[#12141f] shadow-2xl">
      {/* Background Glow */}
      <div className="absolute inset-0 bg-gradient-to-r from-[#090a0f] via-[#090a0f]/92 to-rose-950/30 z-10" />
      <div className="absolute inset-0 opacity-30">
        <PosterImage movie={movie} className="w-full h-full object-cover blur-sm scale-105" />
      </div>

      <div className="relative z-20 p-6 sm:p-10 grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
        <div className="lg:col-span-8 space-y-5">
          {/* Adaptive AI Stage Pill */}
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-rose-500/20 border border-rose-500/40 text-rose-300 text-xs font-bold">
              <Sparkles className="w-3.5 h-3.5" />
              Đề xuất #1 dành cho bạn • Khớp {match_percent}%
            </span>
            <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-violet-500/15 border border-violet-500/30 text-violet-300 text-xs font-medium">
              <BrainCircuit className="w-3.5 h-3.5" />
              {profileStage}
            </span>
          </div>

          <div>
            <h1 className="text-3xl sm:text-4xl lg:text-5xl font-extrabold tracking-tight text-white leading-tight">
              {movie.title_vi}
            </h1>
            <div className="mt-3 flex flex-wrap items-center gap-2.5 text-sm text-slate-300">
              <span className="inline-flex items-center gap-1 text-amber-400 font-bold">
                <Star className="w-4 h-4 fill-amber-400" /> {movie.vote_average}
              </span>
              {movie.metascore != null && (
                <span className="px-2 py-0.5 rounded-md bg-emerald-500/20 border border-emerald-500/40 text-emerald-300 text-xs font-extrabold">
                  MC {movie.metascore}
                </span>
              )}
              {movie.rotten_tomatoes != null && (
                <span className="px-2 py-0.5 rounded-md bg-rose-500/20 border border-rose-500/40 text-rose-300 text-xs font-bold">
                  🍅 {movie.rotten_tomatoes}%
                </span>
              )}
              {movie.revenue > 0 && (
                <span className="px-2 py-0.5 rounded-md bg-amber-500/20 border border-amber-500/40 text-amber-300 text-xs font-extrabold">
                  💰 {movie.revenue >= 1_000_000_000 ? `$${(movie.revenue / 1_000_000_000).toFixed(2)}B` : `$${Math.round(movie.revenue / 1_000_000)}M`}
                </span>
              )}
              <span>•</span>
              <span>{movie.year}</span>
              <span>•</span>
              <span>{movie.runtime} phút</span>
              <span>•</span>
              <span className="text-slate-400">Đạo diễn: {movie.director}</span>
            </div>
          </div>

          <p className="text-slate-300 text-sm sm:text-base leading-relaxed max-w-2xl">
            {movie.overview_vi}
          </p>

          {/* XAI Explanation Box */}
          <div className="p-4 rounded-2xl bg-white/5 border border-white/10 space-y-2 max-w-2xl">
            <div className="text-xs font-bold uppercase tracking-wider text-rose-400 flex items-center gap-1.5">
              <Info className="w-3.5 h-3.5" />
              Giải thích AI (Explainable AI)
            </div>
            <ul className="space-y-1 text-xs sm:text-sm text-slate-200">
              {xai_reasons.map((reason, idx) => (
                <li key={idx} className="flex items-start gap-2">
                  <span className="text-rose-400 mt-0.5">✦</span>
                  <span>{reason}</span>
                </li>
              ))}
            </ul>
            {adaptiveWeights && (
              <div className="pt-2 mt-2 border-t border-white/10 flex flex-wrap gap-3 text-[11px] text-slate-400">
                <span>Trọng số thích nghi (Adaptive Hybrid):</span>
                <span className="text-violet-300 font-semibold">
                  NCF+SVD: {Math.round(adaptiveWeights.cf * 100)}%
                </span>
                <span className="text-emerald-300 font-semibold">
                  NLP Ngữ nghĩa Việt: {Math.round(adaptiveWeights.content * 100)}%
                </span>
                <span className="text-amber-300 font-semibold">
                  Quality Prior: {Math.round(adaptiveWeights.quality * 100)}%
                </span>
              </div>
            )}
          </div>

          <div className="flex flex-wrap gap-3 pt-1">
            <button
              onClick={() => onOpenDetail(movie.id, featuredItem)}
              className="inline-flex items-center gap-2 px-6 py-3 rounded-xl bg-rose-600 hover:bg-rose-500 text-white font-bold text-sm shadow-lg shadow-rose-600/30 transition"
            >
              <Play className="w-4 h-4 fill-white" />
              Xem chi tiết & Đánh giá
            </button>
            <button
              onClick={onOpenChat}
              className="inline-flex items-center gap-2 px-5 py-3 rounded-xl bg-white/10 hover:bg-white/15 border border-white/15 text-white font-semibold text-sm transition"
            >
              <Sparkles className="w-4 h-4 text-violet-300" />
              Hỏi Chatbot AI về phim này
            </button>
          </div>
        </div>

        {/* Featured Poster Card */}
        <div className="hidden lg:block lg:col-span-4">
          <div
            onClick={() => onOpenDetail(movie.id, featuredItem)}
            className="w-64 aspect-[2/3] ml-auto rounded-2xl overflow-hidden border border-white/20 shadow-2xl shadow-black/70 cursor-pointer hover:scale-[1.03] transition duration-300"
          >
            <PosterImage movie={movie} />
          </div>
        </div>
      </div>
    </section>
  );
}
