import React, { useState } from 'react';
import { adminApi } from './adminApi';
import { formatNumber, formatTime } from './format';
import { Badge, Button, ConfirmDialog, FilterButtons, PagedList, PageHeader, SearchBox } from './ui';
import { usePagedList } from './usePagedList';

const FILTERS = [
  { value: 'registered', label: 'Đã đăng ký' },
  { value: 'locked', label: 'Đang bị khóa' },
  { value: 'admin', label: 'Quản trị viên' },
  { value: 'all', label: 'Tất cả' },
];

const lockAction = (user) => ({
  title: `Khóa tài khoản ${user.username}?`,
  description: 'Người này bị đăng xuất ngay và không đăng nhập lại được cho tới khi bạn mở khóa. Đánh giá và bình luận vẫn giữ nguyên.',
  confirmLabel: 'Khóa tài khoản',
  doneText: `Đã khóa ${user.username}.`,
  needsReason: true,
  run: ({ reason }) => adminApi.lockUser(user.id, reason),
});

const unlockAction = (user) => ({
  title: `Mở khóa ${user.username}?`,
  description: 'Người này đăng nhập lại được bằng mật khẩu cũ.',
  confirmLabel: 'Mở khóa',
  doneText: `Đã mở khóa ${user.username}.`,
  run: () => adminApi.unlockUser(user.id),
});

const deleteAction = (user) => ({
  title: `Xóa hẳn tài khoản ${user.username}?`,
  description: 'Xóa cả điểm sao, bình luận và lịch sử xem của người này. Không lấy lại được. Nếu chỉ muốn chặn, hãy khóa tài khoản.',
  confirmLabel: 'Xóa hẳn',
  doneText: `Đã xóa ${user.username}.`,
  needsReason: true,
  needsPassword: true,
  run: ({ reason, password }) => adminApi.deleteUser(user.id, reason, password),
});

function UserRow({ user, onAct }) {
  const isManageable = user.role !== 'admin' && !user.is_demo;
  return (
    <div className="flex flex-wrap items-center justify-between gap-3">
      <div className="min-w-0 text-sm">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-semibold text-white break-words">{user.display_name}</span>
          <span className="text-slate-400">{user.username}</span>
          {user.role === 'admin' && <Badge className="bg-violet-500/20 text-violet-200">Quản trị viên</Badge>}
          {Boolean(user.is_demo) && <Badge>Dùng thử</Badge>}
          {user.is_sample && <Badge>Dữ liệu mẫu</Badge>}
          {user.locked_at && <Badge className="bg-rose-500/20 text-rose-200">Đang bị khóa</Badge>}
        </div>
        <p className="text-slate-400 mt-1">
          {formatNumber(user.rating_count)} lượt chấm sao · Tạo lúc {formatTime(user.created_at)}
        </p>
        {user.locked_at && (
          <p className="text-slate-400 mt-0.5 break-words">
            Khóa lúc {formatTime(user.locked_at)}: {user.lock_reason}
          </p>
        )}
      </div>
      {isManageable && (
        <div className="flex gap-2">
          {user.locked_at ? (
            <Button onClick={() => onAct(unlockAction(user))}>Mở khóa</Button>
          ) : (
            <Button onClick={() => onAct(lockAction(user))}>Khóa</Button>
          )}
          <Button variant="danger" onClick={() => onAct(deleteAction(user))}>
            Xóa
          </Button>
        </div>
      )}
    </div>
  );
}

export default function UsersPage({ onNotify }) {
  const [q, setQ] = useState('');
  const [show, setShow] = useState('registered');
  const [action, setAction] = useState(null);
  const list = usePagedList(adminApi.getUsers, 'users', { q, show });

  const handleDone = (text) => {
    setAction(null);
    onNotify(text);
    list.reload();
  };

  return (
    <div className="space-y-5">
      <PageHeader title="Người dùng" description="Tài khoản dùng thử và quản trị viên được bảo vệ, không khóa hay xóa được ở đây." />
      <div className="flex flex-wrap gap-3">
        <SearchBox label="Tìm theo tên" onSearch={setQ} />
        <FilterButtons options={FILTERS} value={show} onChange={setShow} />
      </div>
      <PagedList list={list} emptyText="Không có tài khoản nào." renderItem={(user) => <UserRow user={user} onAct={setAction} />} />
      {action && <ConfirmDialog action={action} onClose={() => setAction(null)} onDone={handleDone} />}
    </div>
  );
}
