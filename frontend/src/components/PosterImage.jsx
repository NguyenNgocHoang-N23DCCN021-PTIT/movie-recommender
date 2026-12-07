import React, { useState } from 'react';
import { Film } from 'lucide-react';

const GRADIENTS = [
  'from-rose-900/90 via-slate-900 to-indigo-950',
  'from-violet-900/90 via-slate-900 to-fuchsia-950',
  'from-amber-900/80 via-slate-900 to-rose-950',
  'from-cyan-900/80 via-slate-900 to-blue-950',
  'from-emerald-900/80 via-slate-900 to-teal-950',
];

export default function PosterImage({ movie, className = 'w-full h-full object-cover' }) {
  const [failed, setFailed] = useState(false);
  const grad = GRADIENTS[(movie?.id || 0) % GRADIENTS.length];

  if (!movie?.poster_url || failed) {
    return (
      <div
        className={`w-full h-full bg-gradient-to-br ${grad} flex flex-col justify-between p-4 select-none`}
      >
        <div className="flex items-center justify-between text-white/50 text-xs">
          <span className="px-2 py-0.5 rounded-full bg-white/10 font-medium">{movie?.country}</span>
          <span>{movie?.year}</span>
        </div>
        <div className="my-auto text-center space-y-2">
          <div className="w-11 h-11 mx-auto rounded-2xl bg-white/10 flex items-center justify-center border border-white/15">
            <Film className="w-5 h-5 text-rose-400" />
          </div>
          <p className="font-bold text-sm text-white leading-snug line-clamp-3">
            {movie?.title_vi}
          </p>
        </div>
        <div className="flex flex-wrap gap-1 justify-center">
          {(movie?.genres || []).slice(0, 2).map((g) => (
            <span key={g} className="text-[10px] px-2 py-0.5 rounded bg-black/30 text-slate-200">
              {g}
            </span>
          ))}
        </div>
      </div>
    );
  }

  return (
    <img
      src={movie.poster_url}
      alt={movie.title_vi}
      className={className}
      loading="lazy"
      onError={() => setFailed(true)}
    />
  );
}
