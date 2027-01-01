import React, { useState } from 'react';
import { adminApi } from './adminApi';
import { formatTime } from './format';
import { Badge, Button, ConfirmDialog, FilterButtons, PagedList, PageHeader, SearchBox } from './ui';
import { usePagedList } from './usePagedList';

const FILTERS = [
  { value: '', label: 'Tất cả' },
  { value: 'NEG', label: 'Chê' },
  { value: 'NEU', label: 'Trung lập' },
  { value: 'POS', label: 'Khen' },
];
const SENTIMENT_STYLES = { POS: 'bg-emerald-500/20 text-emerald-200', NEG: 'bg-rose-500/20 text-rose-200' };

const deleteAction = (review) => ({
  title: 'Xóa bình luận này?',
  description: `Bình luận của ${review.author_name} về "${review.movie_title}" sẽ bị xóa hẳn, không lấy lại được.`,
  confirmLabel: 'Xóa bình luận',
  doneText: 'Đã xóa bình luận.',
  needsReason: true,
  option: 'Xóa luôn điểm sao người này chấm cho phim',
  run: ({ reason, optionChecked }) => adminApi.deleteReview(review.id, reason, optionChecked),
});

function ReviewRow({ review, onAct }) {
  return (
    <div className="flex items-start justify-between gap-4">
      <div className="min-w-0 text-sm">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-semibold text-white">{review.author_name}</span>
          <span className="text-slate-400">về {review.movie_title}</span>
          <Badge className={SENTIMENT_STYLES[review.sentiment_label]}>{review.sentiment_label_vi}</Badge>
          {review.rating !== null && <Badge className="bg-amber-500/20 text-amber-200">{review.rating} sao</Badge>}
        </div>
        <p className="text-slate-200 mt-1.5 break-words whitespace-pre-wrap">{review.content}</p>
        <p className="text-slate-500 mt-1">{formatTime(review.created_at)}</p>
      </div>
      <Button variant="danger" onClick={() => onAct(deleteAction(review))}>
        Xóa
      </Button>
    </div>
  );
}

export default function ReviewsPage({ onNotify }) {
  const [q, setQ] = useState('');
  const [sentiment, setSentiment] = useState('');
  const [action, setAction] = useState(null);
  const list = usePagedList(adminApi.getReviews, 'reviews', { q, sentiment });

  const handleDone = (text) => {
    setAction(null);
    onNotify(text);
    list.reload();
  };

  return (
    <div className="space-y-5">
      <PageHeader title="Bình luận" />
      <div className="flex flex-wrap gap-3">
        <SearchBox label="Tìm theo nội dung hoặc người viết" onSearch={setQ} />
        <FilterButtons options={FILTERS} value={sentiment} onChange={setSentiment} />
      </div>
      <PagedList list={list} emptyText="Không có bình luận nào." renderItem={(review) => <ReviewRow review={review} onAct={setAction} />} />
      {action && <ConfirmDialog action={action} onClose={() => setAction(null)} onDone={handleDone} />}
    </div>
  );
}
