/** Máy chủ lưu giờ quốc tế dạng "2026-12-25 10:30:00", ở đây đổi sang giờ của người xem. */
export function formatTime(value) {
  if (!value) return '';
  const time = new Date(`${value.replace(' ', 'T')}Z`);
  return Number.isNaN(time.getTime()) ? value : time.toLocaleString('vi-VN', { dateStyle: 'short', timeStyle: 'short' });
}

export const formatNumber = (value) => (value ?? 0).toLocaleString('vi-VN');

export const ACTION_LABELS = {
  create_movie: 'Thêm phim',
  update_movie: 'Sửa phim',
  hide_movie: 'Ẩn phim',
  show_movie: 'Hiện lại phim',
  lock_user: 'Khóa tài khoản',
  unlock_user: 'Mở khóa tài khoản',
  delete_user: 'Xóa tài khoản',
  delete_review: 'Xóa bình luận',
  delete_review_and_rating: 'Xóa bình luận và điểm sao',
  grant_admin: 'Cấp quyền quản trị',
  revoke_admin: 'Thu quyền quản trị',
  change_ai1_model: 'Đổi mô hình AI 1',
  reset_ai1_models: 'Đưa AI 1 về mặc định',
};

export const RESULT_LABELS = {
  done: { text: 'Đã xong', className: 'text-emerald-300' },
  failed: { text: 'Bị từ chối', className: 'text-rose-300' },
  pending: { text: 'Chưa rõ kết quả', className: 'text-amber-300' },
};

export const formatScore = (value) => value.toLocaleString('vi-VN', { minimumFractionDigits: 1, maximumFractionDigits: 1 });

/** 0,4 ms · 85 ms · 2,3 giây */
export function formatDuration(ms) {
  if (ms >= 1000) return `${formatScore(ms / 1000)} giây`;
  return `${ms >= 10 ? Math.round(ms) : ms.toLocaleString('vi-VN', { maximumFractionDigits: 1 })} ms`;
}
