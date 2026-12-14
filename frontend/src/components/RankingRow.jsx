import React, { useRef } from 'react';
import { ChevronLeft, ChevronRight, Star, TrendingUp, DollarSign, Award, Trophy } from 'lucide-react';
import PosterImage from './PosterImage';

const VARIANT_STYLES = {
  trending: {
    icon: TrendingUp,
    iconColor: 'text-rose-400',
    badgeBg: 'bg-rose-600/90 text-white',
    showBigRank: true,
  },
  box_office: {
    icon: DollarSign,
    iconColor: 'text-amber-400',
    badgeBg: 'bg-amber-500/90 text-black font-extrabold',
    showBigRank: false,
  },
  critics_choice: {
    icon: Award,
    iconColor: 'text-emerald-400',
    badgeBg: 'bg-emerald-500/90 text-black font-extrabold',
    showBigRank: false,
  },
  top_rated: {
    icon: Star,
    iconColor: 'text-sky-400',
    badgeBg: 'bg-sky-500/90 text-black font-extrabold',
    showBigRank: false,
  },
  oscar_winners: {
    icon: Trophy,
    iconColor: 'text-yellow-400',
    badgeBg: 'bg-yellow-500/90 text-black font-extrabold',
    showBigRank: false,
  },
};

export default function RankingRow({ chart, variant = 'trending', onSelectMovie }) {
  const scrollRef = useRef(null);
  if (!chart?.items?.length) return null;

  const cfg = VARIANT_STYLES[variant] || VARIANT_STYLES.trending;
  const Icon = cfg.icon;

  const scroll = (dir) => {
    if (!scrollRef.current) return;
    scrollRef.current.scrollBy({ left: dir * 680, behavior: 'smooth' });
  };

  return (
    <section className="space-y-3.5">
      <div className="flex items-end justify-between gap-4">
        <div>
          <h2 className="text-lg sm:text-xl font-extrabold text-white flex items-center gap-2">
            <Icon className={`w-5 h-5 ${cfg.iconColor}`} />
            {chart.title}
          </h2>
          {chart.subtitle && <p className="text-xs text-slate-400 mt-0.5">{chart.subtitle}</p>}
        </div>

        <div className="hidden sm:flex items-center gap-1.5">
          <button
            onClick={() => scroll(-1)}
            className="p-2 rounded-full bg-white/5 hover:bg-white/15 border border-white/10 text-slate-200 transition"
            aria-label="Cuộn trái"
          >
            <ChevronLeft className="w-4 h-4" />
          </button>
          <button
            onClick={() => scroll(1)}
            className="p-2 rounded-full bg-white/5 hover:bg-white/15 border border-white/10 text-slate-200 transition"
            aria-label="Cuộn phải"
          >
            <ChevronRight className="w-4 h-4" />
          </button>
        </div>
      </div>

      <div
        ref={scrollRef}
        className="flex gap-4 overflow-x-auto pb-3 scroll-smooth snap-x snap-mandatory"
      >
        {chart.items.map((movie) => (
          <div
            key={movie.id}
            onClick={() => onSelectMovie(movie.id)}
            className="snap-start shrink-0 w-[168px] sm:w-[190px] group relative rounded-2xl overflow-hidden bg-[#141724] border border-white/10 hover:border-rose-500/50 transition-all duration-300 hover:-translate-y-1.5 hover:shadow-2xl cursor-pointer flex flex-col"
          >
            <div className="relative aspect-[2/3] overflow-hidden bg-[#0e101a]">
              <PosterImage
                movie={movie}
                className="w-full h-full object-cover group-hover:scale-105 transition duration-500"
              />
              <div className="absolute inset-0 bg-gradient-to-t from-[#141724] via-transparent to-black/40" />

              {/* Netflix-style Rank Pill */}
              <div className="absolute top-2 left-2 px-2 py-0.5 rounded-lg bg-black/80 backdrop-blur-md border border-white/15 text-white text-[11px] font-extrabold">
                #{movie.rank}
              </div>

              {/* Metric Badge (Revenue / Metascore / Rating) */}
              <div
                className={`absolute top-2 right-2 px-2 py-0.5 rounded-lg text-[10px] font-bold shadow ${cfg.badgeBg}`}
              >
                {movie.rank_badge}
              </div>

              {/* Big Netflix-style Ranking Watermark for Trending */}
              {cfg.showBigRank && (
                <div className="absolute -bottom-2 left-2 text-5xl font-black text-white/90 drop-shadow-[0_4px_12px_rgba(0,0,0,0.95)] select-none leading-none">
                  {movie.rank}
                </div>
              )}
            </div>

            <div className="p-3 space-y-1.5 flex-1 flex flex-col justify-between">
              <div>
                <h3 className="font-bold text-xs sm:text-sm text-white group-hover:text-rose-400 transition line-clamp-2 leading-snug">
                  {movie.title_vi}
                </h3>
                <div className="mt-1 flex items-center gap-1.5 text-[10px] text-slate-400">
                  <span>{movie.year}</span>
                  <span>•</span>
                  <span className="text-amber-400 font-bold">★ {movie.vote_average}</span>
                  {movie.metascore != null && (
                    <>
                      <span>•</span>
                      <span className="text-emerald-400 font-bold">MC {movie.metascore}</span>
                    </>
                  )}
                </div>
              </div>

              <div className="flex flex-wrap gap-1">
                {(movie.genres || []).slice(0, 2).map((g) => (
                  <span
                    key={g}
                    className="text-[10px] px-1.5 py-0.5 rounded bg-white/5 border border-white/10 text-slate-300"
                  >
                    {g}
                  </span>
                ))}
              </div>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
