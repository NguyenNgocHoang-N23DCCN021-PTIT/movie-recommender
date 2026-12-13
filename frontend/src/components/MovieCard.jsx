import React from 'react';
import { Star, Sparkles } from 'lucide-react';
import PosterImage from './PosterImage';

export default function MovieCard({ item, onSelect }) {
  const movie = item.movie || item;
  const matchPct = item.match_percent;
  const reason = item.xai_reasons?.[0];

  return (
    <div
      onClick={() => onSelect(movie.id, item)}
      className="group relative rounded-2xl overflow-hidden bg-[#141724] border border-white/10 hover:border-rose-500/50 transition-all duration-300 hover:-translate-y-1.5 hover:shadow-2xl hover:shadow-rose-900/20 cursor-pointer flex flex-col"
    >
      {/* Poster */}
      <div className="relative aspect-[2/3] overflow-hidden bg-[#0e101a]">
        <PosterImage
          movie={movie}
          className="w-full h-full object-cover group-hover:scale-105 transition duration-500"
        />
        <div className="absolute inset-0 bg-gradient-to-t from-[#141724] via-transparent to-black/30" />

        {/* Match % Badge */}
        {matchPct && (
          <div className="absolute top-2.5 left-2.5 px-2.5 py-1 rounded-lg bg-black/75 backdrop-blur-md border border-emerald-500/40 text-emerald-300 text-xs font-extrabold flex items-center gap-1">
            <Sparkles className="w-3 h-3" />
            {matchPct}% khớp
          </div>
        )}

        {/* Rating Badge */}
        <div className="absolute top-2.5 right-2.5 px-2 py-1 rounded-lg bg-black/75 backdrop-blur-md text-amber-400 text-xs font-bold flex items-center gap-1">
          <Star className="w-3 h-3 fill-amber-400" />
          {movie.vote_average}
        </div>
      </div>

      {/* Info */}
      <div className="p-3.5 flex-1 flex flex-col justify-between gap-2">
        <div>
          <h3 className="font-bold text-sm text-white group-hover:text-rose-400 transition line-clamp-2 leading-snug">
            {movie.title_vi}
          </h3>
          <div className="mt-1 flex items-center gap-1.5 text-[11px] text-slate-400">
            <span>{movie.year}</span>
            <span>•</span>
            <span>{movie.country}</span>
            {movie.metascore != null && (
              <>
                <span>•</span>
                <span className="text-emerald-400 font-bold">MC {movie.metascore}</span>
              </>
            )}
          </div>
        </div>

        <div className="flex flex-wrap gap-1">
          {movie.genres.slice(0, 2).map((g) => (
            <span
              key={g}
              className="text-[10px] px-2 py-0.5 rounded-md bg-white/5 border border-white/10 text-slate-300"
            >
              {g}
            </span>
          ))}
        </div>

        {reason && (
          <p className="text-[11px] text-slate-400 line-clamp-2 pt-1.5 border-t border-white/5 leading-relaxed">
            <span className="text-rose-400 font-semibold">AI: </span>
            {reason}
          </p>
        )}
      </div>
    </div>
  );
}
