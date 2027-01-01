import React from 'react';
import { adminApi } from './adminApi';
import { ACTION_LABELS, RESULT_LABELS, formatTime } from './format';
import { PagedList, PageHeader } from './ui';
import { usePagedList } from './usePagedList';

const NO_FILTERS = {};

export function LogEntry({ entry }) {
  const result = RESULT_LABELS[entry.result] || RESULT_LABELS.pending;
  return (
    <div className="flex flex-wrap items-start justify-between gap-x-6 gap-y-1 text-sm">
      <div className="min-w-0 break-words">
        <span className="font-semibold text-white">{ACTION_LABELS[entry.action] || entry.action}</span>
        <span className="text-slate-300">: {entry.target_name}</span>
        {entry.reason && <p className="text-slate-400 mt-0.5">{entry.reason}</p>}
      </div>
      <div className="text-slate-400 sm:text-right">
        <span className={result.className}>{result.text}</span> · {entry.admin_name}
        <div>
          {formatTime(entry.created_at)}
          {entry.ip && ` · ${entry.ip}`}
        </div>
      </div>
    </div>
  );
}

export default function LogPage() {
  const list = usePagedList(adminApi.getLog, 'entries', NO_FILTERS);
  return (
    <div className="space-y-5">
      <PageHeader title="Nhật ký" description="Mọi thao tác quản trị, kể cả thao tác bị từ chối. Không sửa hay xóa được từ trang này." />
      <PagedList list={list} emptyText="Chưa có thao tác nào." renderItem={(entry) => <LogEntry entry={entry} />} />
    </div>
  );
}
