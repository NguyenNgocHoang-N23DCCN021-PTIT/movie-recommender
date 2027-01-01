import React, { useState } from 'react';
import { Film, Plus } from 'lucide-react';
import { adminApi } from './adminApi';
import MovieFormDialog from './MovieFormDialog';
import { Badge, Button, ConfirmDialog, FilterButtons, PagedList, PageHeader, SearchBox } from './ui';
import { usePagedList } from './usePagedList';

const FILTERS = [
  { value: 'all', label: 'Tất cả' },
  { value: 'visible', label: 'Đang hiện' },
  { value: 'hidden', label: 'Đang ẩn' },
];

const hideAction = (movie) => ({
  title: `Ẩn "${movie.title_vi}"?`,
  description: 'Phim biến mất khỏi trang chủ, tìm kiếm và gợi ý. Đánh giá cũ vẫn được giữ, bạn hiện lại lúc nào cũng được.',
  confirmLabel: 'Ẩn phim',
  doneText: `Đã ẩn "${movie.title_vi}".`,
  run: () => adminApi.hideMovie(movie.id),
});

const showAction = (movie) => ({
  title: `Hiện lại "${movie.title_vi}"?`,
  description: 'Phim xuất hiện lại trên trang chủ và tìm kiếm.',
  confirmLabel: 'Hiện lại',
  doneText: `Đã hiện lại "${movie.title_vi}".`,
  run: () => adminApi.showMovie(movie.id),
});

function Thumbnail({ url }) {
  const [failed, setFailed] = useState(false);
  return (
    <div className="w-12 h-[72px] rounded-md bg-white/5 shrink-0 overflow-hidden flex items-center justify-center">
      {url && !failed ? (
        <img src={url} alt="" loading="lazy" onError={() => setFailed(true)} className="w-full h-full object-cover" />
      ) : (
        <Film className="w-5 h-5 text-slate-500" />
      )}
    </div>
  );
}

function MovieRow({ movie, onEdit, onAct }) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-3">
      <div className="flex items-center gap-4 min-w-0 text-sm">
        <Thumbnail key={movie.poster_url} url={movie.poster_url} />
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-semibold text-white break-words">{movie.title_vi}</span>
            {movie.hidden_at && <Badge className="bg-amber-500/20 text-amber-200">Đang ẩn</Badge>}
          </div>
          <p className="text-slate-400 mt-1">
            {movie.year} · {movie.country} · {movie.director}
          </p>
          <p className="text-slate-500 mt-0.5">{movie.genres.join(', ')}</p>
        </div>
      </div>
      <div className="flex gap-2">
        <Button onClick={() => onEdit(movie)}>Sửa</Button>
        {movie.hidden_at ? (
          <Button onClick={() => onAct(showAction(movie))}>Hiện lại</Button>
        ) : (
          <Button variant="danger" onClick={() => onAct(hideAction(movie))}>
            Ẩn
          </Button>
        )}
      </div>
    </div>
  );
}

export default function MoviesPage({ onNotify }) {
  const [q, setQ] = useState('');
  const [show, setShow] = useState('all');
  const [action, setAction] = useState(null);
  const [form, setForm] = useState(null); // { movie } khi sửa, { movie: null } khi thêm
  const list = usePagedList(adminApi.getMovies, 'movies', { q, show });

  const handleDone = (text) => {
    setAction(null);
    setForm(null);
    onNotify(text);
    list.reload();
  };

  return (
    <div className="space-y-5">
      <PageHeader title="Phim" description="Thay đổi hiện trên web ngay. Trợ lý và phần gợi ý có thể cần vài phút để biết phim mới.">
        <Button variant="primary" onClick={() => setForm({ movie: null })}>
          <Plus className="w-4 h-4" /> Thêm phim
        </Button>
      </PageHeader>
      <div className="flex flex-wrap gap-3">
        <SearchBox label="Tìm theo tên phim hoặc đạo diễn" onSearch={setQ} />
        <FilterButtons options={FILTERS} value={show} onChange={setShow} />
      </div>
      <PagedList
        list={list}
        emptyText="Không có phim nào."
        renderItem={(movie) => <MovieRow movie={movie} onEdit={(m) => setForm({ movie: m })} onAct={setAction} />}
      />
      {action && <ConfirmDialog action={action} onClose={() => setAction(null)} onDone={handleDone} />}
      {form && <MovieFormDialog movie={form.movie} onClose={() => setForm(null)} onDone={handleDone} />}
    </div>
  );
}
